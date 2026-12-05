import asyncio
import csv
import time
from pathlib import Path
import aiohttp
import numpy as np

GATEWAY_URL = "http://localhost:8080/v1/chat/completions"

SIMPLE_PROMPTS = [
    "What is the capital of Japan?",
    "Explain what an IP address is in one sentence.",
    "Summarize the difference between RAM and ROM briefly.",
    "Translate 'Thank you very much' to French.",
    "What does DNS stand for in networking?"
]

HARD_PROMPTS = [
    "Prove by induction that 2^n > n for all positive integers n.",
    "Design a fault-tolerant distributed lock service using Raft and explain lease expiration.",
    "Write a lock-free stack in Java using Compare-And-Swap and explain how to prevent the ABA problem.",
    "Explain how to solve the 0/1 Knapsack problem with dynamic programming and derive its space-optimized recurrence.",
    "Compare MVCC in PostgreSQL vs. InnoDB and explain how phantom reads are prevented under Serializable isolation."
]

async def send_req(session, prompt, tier="auto", allow_write=True, sem=None):
    headers = {
        "Content-Type": "application/json",
        "X-Route-Tier": tier,
        "X-Cache-Threshold": "0.90",
        "X-Cache-Write": "true" if allow_write else "false"
    }
    payload = {
        "model": "auto",
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "temperature": 0.2,
        "max_tokens": 150
    }
    async with sem:
        start = time.perf_counter()
        first_token = None
        async with session.post(GATEWAY_URL, json=payload, headers=headers) as resp:
            if resp.status != 200:
                print(f"[HTTP {resp.status}] {await resp.text()}")
                return 0, 0
            async for line in resp.content:
                decoded = line.decode("utf-8").strip()
                if decoded.startswith("data:") and "[DONE]" not in decoded:
                    if first_token is None:
                        first_token = time.perf_counter()
        end = time.perf_counter()
        return (first_token - start) * 1000 if first_token else 0, (end - start) * 1000

def write_csv(filepath, rows, fieldnames):
    """Write a list of row dicts to a CSV file."""
    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

async def main(output_dir=None):
    timeout = aiohttp.ClientTimeout(total=300, sock_read=120)
    workload_entries = ([("simple", p) for p in SIMPLE_PROMPTS] + [("hard", p) for p in HARD_PROMPTS]) * 2
    async with aiohttp.ClientSession(timeout=timeout) as session:
        # Exp 1: Concurrency=4 Mixed Workload (Tests Cache + Complexity Router + Queue Overflow)
        print("=== EXP 1: Concurrency=4 Full Intelligent Gateway (Cache + Router + Overflow) ===")
        sem = asyncio.Semaphore(4)
        wave1 = await asyncio.gather(*[send_req(session, p, "auto", True, sem) for _, p in workload_entries[:10]])
        await asyncio.sleep(5)  # Brief cooldown between waves for cloud API rate limits
        wave2 = await asyncio.gather(*[send_req(session, p, "auto", True, sem) for _, p in workload_entries[10:]])
        results = wave1 + wave2

    ttfts = [r[0] for r in results if r[0] > 0]
    e2es = [r[1] for r in results if r[1] > 0]

    ttft_p50 = round(float(np.percentile(ttfts, 50)), 1) if ttfts else ""
    ttft_p95 = round(float(np.percentile(ttfts, 95)), 1) if ttfts else ""
    e2e_p50 = round(float(np.percentile(e2es, 50)), 1) if e2es else ""
    e2e_p95 = round(float(np.percentile(e2es, 95)), 1) if e2es else ""

    print(f"TTFT (ms) -> p50: {ttft_p50} | p95: {ttft_p95}")
    print(f"E2E  (ms) -> p50: {e2e_p50} | p95: {e2e_p95}")

    request_rows = [
        {
            "request_index": i,
            "wave": 1 if i < 10 else 2,
            "tier": "auto",
            "concurrency": 4,
            "cache_threshold": 0.9,
            "prompt_category": category,
            "prompt": prompt,
            "ttft_ms": round(ttft_ms, 2),
            "e2e_ms": round(e2e_ms, 2),
            "success": ttft_ms > 0 and e2e_ms > 0,
        }
        for i, ((category, prompt), (ttft_ms, e2e_ms)) in enumerate(zip(workload_entries, results))
    ]

    summary_row = {
        "tier": "auto",
        "total_requests": len(workload_entries),
        "successful_requests": len(ttfts),
        "concurrency": 4,
        "cache_threshold": 0.9,
        "ttft_p50_ms": ttft_p50,
        "ttft_p95_ms": ttft_p95,
        "e2e_p50_ms": e2e_p50,
        "e2e_p95_ms": e2e_p95,
    }

    out_dir = Path(output_dir) if output_dir else Path(__file__).resolve().parent
    results_csv = out_dir / "benchmark_week3_results.csv"
    summary_csv = out_dir / "benchmark_week3_summary.csv"

    write_csv(
        results_csv,
        request_rows,
        [
            "request_index",
            "wave",
            "tier",
            "concurrency",
            "cache_threshold",
            "prompt_category",
            "prompt",
            "ttft_ms",
            "e2e_ms",
            "success",
        ],
    )
    write_csv(
        summary_csv,
        [summary_row],
        [
            "tier",
            "total_requests",
            "successful_requests",
            "concurrency",
            "cache_threshold",
            "ttft_p50_ms",
            "ttft_p95_ms",
            "e2e_p50_ms",
            "e2e_p95_ms",
        ],
    )

    print(f"\nSaved per-request results to:   {results_csv}")
    print(f"Saved EXP 1 summary results to: {summary_csv}")

if __name__ == "__main__":
    asyncio.run(main())