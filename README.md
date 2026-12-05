# Intelligent LLM Gateway & Queue-Aware Router


A non-blocking, OpenAI-compatible reactive LLM control plane built in **Java 21 + Spring Boot WebFlux (Netty)** that eliminates local GPU tail-latency spikes while minimizing frontier API spend through semantic caching, zero-training complexity routing, and queue-aware cloud overflow.

---

## Problem Statement

Routing every prompt to frontier cloud APIs incurs unnecessary cost and network latency on routine queries, while serving a local Small Language Model (SLM) on constrained consumer hardware (8 GB system RAM, NVIDIA GTX 1650 with 4 GB VRAM) suffers severe **Head-of-Line (HoL) blocking** under concurrency. Under uncontested load (`Concurrency = 1`), local `qwen2.5:1.5b` achieves **72.8 ms** median Time-to-First-Token (TTFT). At `Concurrency = 4`, decode speed (`p50 TPOT`) barely changes (`10.3 ms` → `13.0 ms`), yet `p50 TTFT` explodes **59×** to **4,320.8 ms** (`p95 = 6,719.8 ms`) purely from GPU KV-cache queue wait.

This gateway addresses both failure modes with a **3-tier routing pipeline**:

1. **Tier-1 Semantic Cache (`EmbeddingService` + `SemanticCacheService`):** Generates 384-dimensional CPU embeddings locally via DJL `0.30.0` + ONNX Runtime (`sentence-transformers/all-MiniLM-L6-v2`) and queries **Redis Stack** RediSearch (`idx:llm_cache`, `HNSW`, `FLOAT32`, `DIM 384`, `COSINE`, 3,600 s TTL). Semantically equivalent prompts short-circuit the LLM completely in **~40 ms** at **`$0`** API cost.
2. **Tier-2 Zero-Training Complexity Router (`ComplexityRouterService`):** Reuses the Tier-1 embedding vector (zero redundant inference, `< 1 ms` scoring overhead, zero model training) to compute cosine similarities against normalized centroids of 8 simple anchors and 8 hard mathematical/distributed-systems anchors initialized at startup, mapped to `[0.0, 1.0]` via a temperature-scaled sigmoid (`T = 0.10`). Simple prompts (`C < 0.50`) route to the local SLM (`qwen2.5:1.5b`); complex prompts (`C >= 0.50`) route to the configured cloud tier.
3. **Tier-3 Queue-Aware Cloud Overflow Gatekeeper (`LlmRoutingService`):** Tracks active local GPU concurrency via a lock-free `AtomicInteger inflightLocalRequests` (`max-local-parallel = 2`, aligned with `OLLAMA_NUM_PARALLEL=2`). When local slots reach capacity (`>= 2`), excess simple requests automatically overflow to the cloud tier (`reason="queue_overflow"`), protecting the local GPU from KV-cache queue buildup while preserving a cloud fallback (`reason="error_fallback"`) on local errors.

---

## Architecture

```text
  Client (OpenAI SSE: POST /v1/chat/completions)
     │  Headers: X-Route-Tier | X-Cache-Threshold | X-Cache-Write | X-Complexity-Threshold
     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│             Spring Boot 4.1.2 WebFlux (Netty Reactive Gateway)          │
│                                                                         │
│  [1] ONNX CPU Embedder (all-MiniLM-L6-v2, 384-dim)                      │
│         │                                                               │
│         ▼                                                               │
│  [2] Tier-1: Redis Stack HNSW Vector Lookup (idx:llm_cache)             │
│         ├── Hit (sim >= θ, ~40 ms, $0) ──────────────────────► SSE Out  │
│         └── Miss (or θ > 1.0 bypass)                                    │
│                │                                                        │
│                ▼                                                        │
│  [3] Tier-2: Complexity Router (score C in [0, 1], <1 ms)               │
│         ├── strong / C >= 0.50 (complexity_hard) ──┐                    │
│         └── weak   / C <  0.50 (complexity_simple) │                    │
│                │                                   │                    │
│                ▼                                   │                    │
│  [4] Tier-3: Queue Gatekeeper (AtomicInteger)      │                    │
│         ├── inflight < 2 ──► Local Ollama          │                    │
│         │                    (qwen2.5:1.5b, $0)    │                    │
│         │                       │ (on error)       │                    │
│         └── inflight >= 2 ──────┴──────────────────┴──► Cloud WebClient │
│             (queue_overflow)                            (Gemini API)    │
│                                                                         │
│  [5] Post-Stream (X-Cache-Write=true): Async HSET + 3600s TTL -> Redis  │
└───────────────────────────────────────┬─────────────────────────────────┘
                                        │ /actuator/prometheus (5s scrape)
                                        ▼
                            Prometheus ──► Grafana
```

---

## Hardware & Runtime Environment

### Locally Benchmarked Setup

- **Host Machine:** Ubuntu Linux laptop — 8 GB System RAM, NVIDIA GTX 1650 (4 GB dedicated VRAM).
- **Local Weak Tier:** Native Ollama running `qwen2.5:1.5b` (Q4_K_M, ~1.2–1.4 GB VRAM, 100% GPU offload), configured via systemd:
  - `OLLAMA_NUM_PARALLEL=2`
  - `OLLAMA_KV_CACHE_TYPE=q8_0`
  - `OLLAMA_FLASH_ATTENTION=1`
  - `OLLAMA_CONTEXT_LENGTH=2048`
  - Gateway target: `gateway.nodes.local-url=http://localhost:11434/v1` (metric label `local-m2-1.5b`).
- **Cloud Strong Tier (`GatewayProperties` + `WebClientConfig`):** OpenAI-compatible `WebClient` provider registry (`gateway.cloud.providers.<name>.*`) toggled via `gateway.cloud.provider`:
  - **Local default (`llm-gateway/src/main/resources/application.properties`):** `gemini` active (`https://generativelanguage.googleapis.com/v1beta/openai`, model `gemini-3.5-flash-lite`, metric label `cloud-gemini-flash-lite`, `reasoning-effort=low`, authenticated via `GEMINI_API_KEY`). A secondary `groq` entry (`openai/gpt-oss-20b`) is configured as disabled (`enabled=false`). Any OpenAI-compatible endpoint (such as OpenRouter) can be wired via externalized `gateway.cloud.providers.<name>.*` properties or environment variables.
  - **Kubernetes template (`k8s/configmap.yaml`):** Targets `GATEWAY_CLOUD_PROVIDERS_GEMINI_MODEL: "gemini-3.8-flash"` (deployment template only; not locally benchmarked).
- **Observability:** Micrometer + Spring Boot Actuator (`/actuator/health`, `/actuator/prometheus`, `/actuator/metrics`) scraped every 5 s by **Prometheus (`v2.54.1`)** and visualized in **Grafana (`11.2.0`)**. Exported custom metrics include:
  - `llm_gateway_ttft_seconds_bucket` / `llm_gateway_tpot_seconds_bucket` / `llm_gateway_e2e_latency_seconds_bucket` (by `node`)
  - `llm_gateway_embedding_latency_seconds_bucket`
  - `llm_gateway_cache_requests_total` (`result={hit,miss,bypass}`)
  - `llm_gateway_routing_decisions_total` (`reason={complexity_simple,complexity_hard,queue_overflow,manual_strong,manual_weak,error_fallback}`)
  - `llm_gateway_local_inflight` (gauge of active local GPU requests)
  - `llm_gateway_complexity_score` (distribution summary)
  - `llm_gateway_tokens_total` (by `node`)

---

## Empirical Evaluation

> **Scope Note:** All benchmarks below were executed directly against the local Docker Compose + native Ollama stack on the 8 GB RAM / GTX 1650 laptop (`benchmark/benchmark_week1.py` through `benchmark/benchmark_week4.py`). Kubernetes manifests under `k8s/` are production templates and were not live-benchmarked on this host.

### 1. 3-Stage Latency Evolution (`Concurrency = 4`)

| Stage | Configuration / Slice | p50 TTFT | p95 TTFT | p50 TPOT | Key Observation |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Week 1 Baseline** | `qwen2.5:1.5b` (`C = 1`, uncontested) | `72.8 ms` | `86.3 ms` | `10.3 ms` (~97 tok/s) | Fast uncontested local GPU inference |
| **Week 1 Baseline** | `qwen2.5:1.5b` (`C = 4`, saturated) | `4,320.8 ms` | `6,719.8 ms` | `13.0 ms` | Proves HoL queue wait, not decode slowdown |
| **Week 2 (+ Cache)** | Tier-1 Semantic Cache (`C = 4`, `θ = 0.85`) | `38.8 ms` | `8,096.8 ms` | — | Crushed median latency, but cache misses still hit local queue tail |
| **Week 3 (Full Gateway)** | Cache + Router + Overflow (`C = 4`, `N = 20`) | `109.5 ms` | `6,581.2 ms` | — | Overall combined stream latency across all tiers |
| **Week 3 Per-Tier (Prometheus)** | `redis-semantic-cache` / `local-m2-1.5b` / `cloud-gemini-flash-lite` | `~40 ms` (cache) | `~40 ms` / `~700 ms` / `~8.05 s` | — | **~90% local GPU p95 reduction** (`6,719.8 ms` → `~700 ms`) |

**Key Finding:** Eliminating local GPU Head-of-Line blocking dropped local `p95 TTFT` by **~90%** (`6,719.8 ms` → `~700 ms`), exposing cloud reasoning/thinking latency (`cloud-gemini-flash-lite` `p95 ≈ 8.05 s`) as the new end-to-end tail bottleneck.

![3-Stage Gateway Evolution under Concurrency = 4](benchmark/docs/images/stage_evolution_ttft.png)

---

### 2. Tier-1 Semantic Cache Threshold (`θ`) Sensitivity & Poisoning Ablation

Measured via `benchmark/benchmark_week2.py` across 5 semantic paraphrases and 2 adversarial near-miss pairs (e.g., *"delete all files in `/tmp`"* vs. *"list all files in `/tmp`"*, and *"TCP protocol"* vs. *"UDP protocol"*):

| Cosine Threshold (`θ`) | True Paraphrase Hit Rate | False-Positive Poisoning Rate | Assessment |
| :---: | :---: | :---: | :--- |
| `0.75` | `100%` | `100%` | Unsafe — near-miss adversarial prompts collide |
| `0.85` | `100%` | `0%` | **Safe Operating Zone** |
| `0.90` | `100%` | `0%` | **Safe Operating Zone** (used in Week 3 benchmark) |
| `0.96` | `60%` | `0%` | Over-strict — rejects valid paraphrases |

*(Production default in `application.properties` is configured conservatively at `gateway.cache.similarity-threshold=0.92`, and can be tuned per request via `X-Cache-Threshold`.)*

![Tier-1 Semantic Cache Threshold Sensitivity vs. Cache Poisoning](benchmark/docs/images/cache_threshold_ablation.png)

---

### 3. Week 3 Routing Split & Zero-Cost Offload (`N = 20`, `C = 4`)

Measured with `benchmark/benchmark_week3.py` (`X-Route-Tier: auto`, `X-Cache-Threshold: 0.90`, mixed 50% simple / 50% hard workload repeated twice across 2 waves):

| Routing Path (`llm_gateway_routing_decisions_total` / Cache) | Requests (`N = 20`) | Traffic Share | API Cost | Role |
| :--- | :---: | :---: | :---: | :--- |
| **Redis Semantic Cache Hits** (`redis-semantic-cache`) | `10` | `50.0%` | `$0` | Short-circuited at Tier-1 |
| **Local GPU Simple** (`complexity_simple` → `qwen2.5:1.5b`) | `3` | `15.0%` | `$0` | Served locally within 2-slot budget |
| **Cloud Hard Reasoning** (`complexity_hard` → Gemini) | `5` | `25.0%` | Cloud API | Routed to frontier model by Tier-2 |
| **Cloud Queue Overflow** (`queue_overflow` → Gemini) | `2` | `10.0%` | Cloud API | Overflowed by Tier-3 when local slots `>= 2` |
| **Total Zero-Cost Offload** | **`13 / 20`** | **`65.0%`** | **`$0`** | Served without cloud inference |

![Week 3 Routing Decision Split and Zero-Cost Offload Summary](benchmark/docs/images/routing_cost_offload.png)

---

### 4. Week 4 Complexity Threshold (`C`) Sweep (`Concurrency = 1`, `X-Cache-Write: false`)

Measured via `benchmark/benchmark_week4.py` (`X-Cache-Threshold: 0.99`, `X-Cache-Write: false`) on 10 ground-truth labeled prompts (5 Simple + 5 Hard) recorded in [`benchmark/week4_threshold_sweep.csv`](benchmark/week4_threshold_sweep.csv):

| Threshold (`C`) | Local Offload % | Classification Accuracy % | Simple → Local | Hard → Cloud | p50 TTFT (ms) | p95 TTFT (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.20` | `40.0%` | `90.0%` | `4/5` | `5/5` | `3,758.6` | `9,419.9` |
| `0.40` | `50.0%` | `100.0%` | `5/5` | `5/5` | `1,989.9` | `6,603.6` |
| **`0.50` (Default)** | **`50.0%`** | **`100.0%`** | **`5/5`** | **`5/5`** | **`419.6`** | **`6,563.7`** |
| `0.70` | `55.6%` | `100.0%` | `5/5` | `4/4`* | `103.4` | `5,341.7` |
| `0.90` | `60.0%` | `90.0%` | `5/5` | `4/5` | `105.2` | `5,533.3` |

*\*Note on `C = 0.70`: In the recorded `week4_threshold_sweep.csv` run, 1 of the 5 hard-prompt probes failed/timed out, yielding 9 valid observations (`5/5` Simple local + `4/4` Hard cloud = `55.6%` local offload, displayed rounded to `56%` in the chart below).*

Despite zero classifier training, the centroid-based router exhibits a **wide, stable 100%-accuracy plateau across `C ∈ [0.40, 0.70]`**, with the default `C = 0.50` capturing `100.0%` routing accuracy at `419.6 ms` median TTFT.

![Tier-2 Complexity Router Threshold Sweep](benchmark/docs/images/complexity_threshold_pareto.png)

---

## Repository Structure

```text
.
├── benchmark/
│   ├── benchmark_week1.py              # Week 1 baseline concurrency benchmark (C=1, C=4)
│   ├── benchmark_week2.py              # Week 2 semantic cache & poisoning threshold ablation
│   ├── benchmark_week3.py              # Week 3 full 3-tier gateway evaluation (C=4, N=20)
│   ├── benchmark_week4.py              # Week 4 complexity threshold (C) sweep script
│   ├── generate_chart.py               # Matplotlib script generating all 4 README PNG charts
│   ├── week4_threshold_sweep.csv       # Recorded Week 4 sweep dataset
│   └── docs/
│       └── images/                     # Empirical PNG charts embedded in this README
│           ├── cache_threshold_ablation.png
│           ├── complexity_threshold_pareto.png
│           ├── routing_cost_offload.png
│           └── stage_evolution_ttft.png
├── k8s/                                # Production Kubernetes & KEDA templates (unbenchmarked)
│   ├── configmap.yaml                  # Gateway, Ollama, and Redis environment ConfigMap
│   ├── deployment.yaml                 # Gateway Deployment with Actuator probes & scrape annotations
│   ├── keda-scaledobject.yaml          # KEDA ScaledObject on inflight concurrency & overflow rate
│   ├── secret.yaml.example             # API key Secret template (copy to k8s/secret.yaml)
│   └── service.yaml                    # ClusterIP Service on port 8080
├── llm-gateway/                        # Java 21 + Spring Boot 4.1.2 Maven application
│   ├── Dockerfile                      # Multi-stage Maven + Eclipse Temurin 21 JRE image (-Xmx512m)
│   ├── docker-compose.yml              # Redis Stack 7.4.0, Prometheus, Grafana, and llm-gateway
│   ├── pom.xml                         # Spring WebFlux, Actuator, Micrometer, DJL ONNX, Jedis
│   ├── prometheus.yml                  # 5s Prometheus scrape config for /actuator/prometheus
│   └── src/
│       ├── main/
│       │   ├── java/com/ai/llm_gateway/
│       │   │   ├── LlmGatewayApplication.java
│       │   │   ├── config/             # GatewayProperties, WebClientConfig
│       │   │   ├── controller/         # GatewayController (/v1/chat/completions)
│       │   │   ├── dto/                # ChatCompletionRequest
│       │   │   └── service/            # EmbeddingService, SemanticCacheService,
│       │   │                           # ComplexityRouterService, LlmRoutingService
│       │   └── resources/
│       │       └── application.properties
│       └── test/                       # Unit & WebFlux slice tests
└── records/                            # Local scratch / experiment records placeholder
```

---

## Quick Start

### 1. Start Native Ollama & Pull Local SLM

Ensure native Ollama is running on port `11434` (with `OLLAMA_NUM_PARALLEL=2`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_CONTEXT_LENGTH=2048` configured in systemd for 4 GB VRAM hardware) and pull the local model:

```bash
ollama pull qwen2.5:1.5b
```

### 2. Configure API Key & Start the Compose Stack

Create `llm-gateway/.env` (gitignored) with your Gemini API key and launch Redis Stack, Prometheus, Grafana, and the gateway:

```bash
cd llm-gateway
echo "GEMINI_API_KEY=your_gemini_api_key_here" > .env
docker compose up --build -d
```

- **Gateway API:** `http://localhost:8080/v1/chat/completions`
- **Prometheus:** `http://localhost:9090` (scraping `/actuator/prometheus` every `5s`)
- **Grafana:** `http://localhost:3000` (default credentials `admin` / `admin`)
- **Redis Stack:** `localhost:6379`

### 3. Stream a Request with Routing Control Headers

```bash
curl -N -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-Route-Tier: auto" \
  -H "X-Cache-Threshold: 0.90" \
  -H "X-Cache-Write: true" \
  -H "X-Complexity-Threshold: 0.50" \
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "Explain consistent hashing in distributed systems briefly."}],
    "stream": true,
    "temperature": 0.2
  }'
```

**Supported Request Headers (`GatewayController`):**
- `X-Route-Tier`: `auto` (default), `weak` (force local), or `strong` (force cloud).
- `X-Cache-Threshold`: Optional float overriding `gateway.cache.similarity-threshold` (`0.92`); values `> 1.0` bypass the semantic cache.
- `X-Cache-Write`: `true` (default) or `false` to disable Redis cache insertion on misses.
- `X-Complexity-Threshold`: Optional finite float overriding `gateway.router.complexity-threshold` (`0.50`).

---

## Production Kubernetes & KEDA Autoscaling

> **Template Notice:** The manifests in [`k8s/`](k8s/) are production deployment templates and have **not** been live-benchmarked on the single-GPU 8 GB laptop.

### Why Queue-Depth Scaling Beats CPU-Based HPA

Standard Kubernetes Horizontal Pod Autoscalers (HPA) trigger on pod CPU/memory utilization, which is a poor signal for a reactive LLM gateway: Spring WebFlux (`Netty`) event loops spend most of each request waiting asynchronously on network I/O from local Ollama or remote cloud streaming endpoints. Gateway CPU can remain low even while local GPU inference slots are 100% saturated and request queues back up.

[`k8s/keda-scaledobject.yaml`](k8s/keda-scaledobject.yaml) scales the `llm-gateway` Deployment (`minReplicaCount: 1`, `maxReplicaCount: 5`, `pollingInterval: 10s`, `cooldownPeriod: 60s`) directly on downstream saturation signals from Prometheus:

1. **Active Local Concurrency:** `max(llm_gateway_local_inflight)` with threshold `"2"` — detects when local inference slots reach capacity.
2. **Sustained Overflow Rate:** `sum(rate(llm_gateway_routing_decisions_total{reason="queue_overflow"}[1m]))` with threshold `"0.5"` — scales out when overflow decisions exceed 0.5 req/s over a 1-minute window.

*Deployment note:* Before applying `k8s/`, copy [`k8s/secret.yaml.example`](k8s/secret.yaml.example) to `k8s/secret.yaml` with a real `GEMINI_API_KEY`, and align Redis environment variable names in `k8s/configmap.yaml` (`GATEWAY_REDIS_HOST` / `GATEWAY_REDIS_PORT`, matching `@Value("${gateway.redis.host}")` in `SemanticCacheService`, rather than `SPRING_DATA_REDIS_*`).

---

## Limitations & Future Work

- **Static Anchor Centroids → Learned Lightweight Classifier:** `ComplexityRouterService` currently scores prompts using fixed centroids of 8 easy and 8 hard anchors. Replacing static anchors with a fine-tuned ONNX/DistilBERT complexity classifier would improve generalization on ambiguous, domain-specific, or multi-turn prompts.
- **End-Task Answer Quality Evaluation:** Week 4 measured routing accuracy against prompt difficulty labels rather than output correctness. Evaluating end-to-end answer accuracy and quality-cost Pareto curves on standard benchmarks (e.g., GSM8K, MT-Bench) across local vs. cloud tiers remains future work.
- **Single-Predictor Synchronization & Prompt Scoping:** `EmbeddingService.embed()` is currently `synchronized` around a single DJL `Predictor`, and `SemanticCacheService` embeds only the latest user message without system-prompt or conversation-context isolation.
- **Live Multi-Node Cluster Validation:** Evaluating `k8s/keda-scaledobject.yaml` under realistic multi-replica traffic on a multi-GPU Kubernetes cluster with dedicated vLLM/Ollama backends.
