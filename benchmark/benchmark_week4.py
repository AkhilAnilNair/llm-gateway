import asyncio
import csv
import json
import time
import aiohttp
import numpy as np

GATEWAY_URL = "http://localhost:8080/v1/chat/completions"
CSV_OUTPUT = "week4_threshold_sweep.csv"

THRESHOLDS = [0.20, 0.40, 0.50, 0.70, 0.90]

# Ground-truth labeled evaluation set (5 Simple -> Local, 5 Hard -> Cloud)
LABELED_PROMPTS = [
    ("simple", "What is the capital of Japan?"),
    ("simple", "Explain what an IP address is in one sentence."),
    ("simple", "Summarize the difference between RAM and ROM briefly."),
    ("simple", "Translate 'Thank you very much' to French."),
    ("simple", "What does DNS stand for in networking?"),
    ("hard", "Prove by induction that 2^n > n for all positive integers n."),
    ("hard", "Design a fault-tolerant distributed lock service using Raft and explain lease expiration."),
    ("hard", "Write a lock-free stack in Java using Compare-And-Swap and explain how to prevent the ABA problem."),
    ("hard", "Explain how to solve the 0/1 Knapsack problem with dynamic programming and derive its space-optimized recurrence."),
    ("hard", "Compare MVCC in PostgreSQL vs. InnoDB and explain how phantom reads are prevented under Serializable isolation."),
]


async def send_probe(session, prompt, complexity_threshold):
    headers = {
        "Content-Type": "application/json",
        "X-Route-Tier": "auto",
        "X-Cache-Threshold": "0.99",   # Prevent accidental cache hits during router ablation
        "X-Cache-Write": "false",      # Keep Redis clean across threshold sweeps
        "X-Complexity-Threshold": f"{complexity_threshold:.2f}",
    }
    payload = {
        "model": "auto",
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "temperature": 0.2,
        "max_tokens": 256,
    }

    start = time.perf_counter()
    first_token = None
    served_model = "unknown"

    try:
        async with session.post(GATEWAY_URL, json=payload, headers=headers) as resp:
            if resp.status != 200:
                body = await resp.text()
                print(f"  [HTTP {resp.status}] C={complexity_threshold:.2f} | {prompt[:40]} -> {body[:120]}")
                return None

            async for line in resp.content:
                decoded = line.decode("utf-8").strip()
                if not decoded.startswith("data:") or "[DONE]" in decoded:
                    continue

                if first_token is None:
                    first_token = time.perf_counter()

                # Extract downstream model name from the first valid JSON chunk
                if served_model == "unknown":
                    raw_json = decoded[5:].strip()
                    try:
                        chunk = json.loads(raw_json)
                        if "model" in chunk and chunk["model"]:
                            served_model = str(chunk["model"])
                    except json.JSONDecodeError:
                        pass

        end = time.perf_counter()
        ttft_ms = (first_token - start) * 1000 if first_token else 0.0
        e2e_ms = (end - start) * 1000
        return {
            "model": served_model,
            "is_local": "qwen" in served_model.lower(),
            "is_cache": "cache" in served_model.lower(),
            "ttft_ms": ttft_ms,
            "e2e_ms": e2e_ms,
        }
    except asyncio.TimeoutError:
        print(f"  [TIMEOUT] C={complexity_threshold:.2f} | {prompt[:45]}")
        return None


async def run_threshold_sweep():
    timeout = aiohttp.ClientTimeout(total=120, sock_read=45)
    rows = []

    print("=== WEEK 4: Complexity Threshold (C) Sweep (Concurrency=1, Cache-Write=False) ===\n")
    header = (
        f"{'Threshold (C)':<14} | {'Local Offload %':<15} | {'Accuracy %':<10} | "
        f"{'Simple->Local':<13} | {'Hard->Cloud':<11} | {'p50 TTFT (ms)':<13} | {'p95 TTFT (ms)':<13}"
    )
    print(header)
    print("-" * len(header))

    async with aiohttp.ClientSession(timeout=timeout) as session:
        for c in THRESHOLDS:
            total = 0
            local_count = 0
            correct = 0
            simple_total = 0
            simple_local = 0
            hard_total = 0
            hard_cloud = 0
            ttfts = []

            for expected_label, prompt in LABELED_PROMPTS:
                res = await send_probe(session, prompt, c)
                # Pace requests slightly to avoid cloud free-tier RPM throttling
                await asyncio.sleep(3.0)

                if res is None:
                    continue
                if res["is_cache"]:
                    print(f"  [WARN] Cache hit on '{prompt[:35]}...' — flush Redis before running sweep!")
                    continue

                total += 1
                ttfts.append(res["ttft_ms"])

                routed_local = res["is_local"]
                if routed_local:
                    local_count += 1

                if expected_label == "simple":
                    simple_total += 1
                    if routed_local:
                        simple_local += 1
                        correct += 1
                else:
                    hard_total += 1
                    if not routed_local:
                        hard_cloud += 1
                        correct += 1

            if total == 0:
                continue

            local_offload_pct = (local_count / total) * 100.0
            accuracy_pct = (correct / total) * 100.0
            p50_ttft = float(np.percentile(ttfts, 50))
            p95_ttft = float(np.percentile(ttfts, 95))

            print(
                f"{c:<14.2f} | {local_offload_pct:<14.1f}% | {accuracy_pct:<9.1f}% | "
                f"{f'{simple_local}/{simple_total}':<13} | {f'{hard_cloud}/{hard_total}':<11} | "
                f"{p50_ttft:<13.1f} | {p95_ttft:<13.1f}"
            )

            rows.append({
                "threshold": c,
                "local_offload_pct": round(local_offload_pct, 1),
                "cloud_route_pct": round(100.0 - local_offload_pct, 1),
                "accuracy_pct": round(accuracy_pct, 1),
                "simple_to_local": f"{simple_local}/{simple_total}",
                "hard_to_cloud": f"{hard_cloud}/{hard_total}",
                "p50_ttft_ms": round(p50_ttft, 1),
                "p95_ttft_ms": round(p95_ttft, 1),
            })

    with open(CSV_OUTPUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved sweep results to {CSV_OUTPUT}")


if __name__ == "__main__":
    asyncio.run(run_threshold_sweep())