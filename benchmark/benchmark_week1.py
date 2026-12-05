import asyncio
import csv
import time
from pathlib import Path
import aiohttp
import numpy as np

GATEWAY_URL = "http://localhost:8080/v1/chat/completions"

PROMPTS = [
    "Explain how a TCP 3-way handshake works in two sentences.",
    "Write a Python function to check if a string is a palindrome.",
    "Summarize the difference between a process and a thread.",
    "What is the time complexity of binary search and why?",
    "Explain consistent hashing in distributed systems briefly."
]

async def send_request(session, prompt, tier, semaphore):
    headers = {
        "Content-Type": "application/json",
        "X-Route-Tier": tier
    }
    payload = {
        "model": "auto",
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "temperature": 0.2
    }

    async with semaphore:
        start_time = time.perf_counter()
        first_token_time = None
        chunk_count = 0

        async with session.post(GATEWAY_URL, json=payload, headers=headers) as resp:
            async for line in resp.content:
                decoded = line.decode("utf-8").strip()
                if decoded.startswith("data:") and "[DONE]" not in decoded:
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                    chunk_count += 1

        end_time = time.perf_counter()
        ttft_ms = (first_token_time - start_time) * 1000 if first_token_time else 0
        total_ms = (end_time - start_time) * 1000
        tpot_ms = ((end_time - first_token_time) * 1000 / max(chunk_count - 1, 1)) if first_token_time else 0
        return ttft_ms, tpot_ms, total_ms, chunk_count

async def run_suite(tier="weak", total_requests=20, concurrency=2, is_warmup=False):
    semaphore = asyncio.Semaphore(concurrency)
    prompts = [PROMPTS[i % len(PROMPTS)] for i in range(total_requests)]
    async with aiohttp.ClientSession() as session:
        tasks = [
            send_request(session, prompt, tier, semaphore)
            for prompt in prompts
        ]
        results = await asyncio.gather(*tasks)

    ttfts = [r[0] for r in results]
    tpots = [r[1] for r in results]
    e2es  = [r[2] for r in results]

    ttft_p50, ttft_p95 = np.percentile(ttfts, 50), np.percentile(ttfts, 95)
    tpot_p50, tpot_p95 = np.percentile(tpots, 50), np.percentile(tpots, 95)
    e2e_p50, e2e_p95 = np.percentile(e2es, 50), np.percentile(e2es, 95)

    print(f"\n=== Tier: {tier.upper()} | Requests: {total_requests} | Concurrency: {concurrency} ===")
    print(f"TTFT (ms) -> p50: {ttft_p50:.1f} | p95: {ttft_p95:.1f}")
    print(f"TPOT (ms) -> p50: {tpot_p50:.1f} | p95: {tpot_p95:.1f}")
    print(f"E2E  (ms) -> p50: {e2e_p50:.1f} | p95: {e2e_p95:.1f}")

    request_rows = [
        {
            "tier": tier,
            "concurrency": concurrency,
            "total_requests": total_requests,
            "is_warmup": is_warmup,
            "request_index": i,
            "prompt": prompts[i],
            "ttft_ms": round(ttft_ms, 2),
            "tpot_ms": round(tpot_ms, 2),
            "e2e_ms": round(total_ms, 2),
            "chunk_count": chunk_count,
        }
        for i, (ttft_ms, tpot_ms, total_ms, chunk_count) in enumerate(results)
    ]

    summary_row = {
        "tier": tier,
        "total_requests": total_requests,
        "concurrency": concurrency,
        "is_warmup": is_warmup,
        "ttft_p50_ms": round(float(ttft_p50), 2),
        "ttft_p95_ms": round(float(ttft_p95), 2),
        "tpot_p50_ms": round(float(tpot_p50), 2),
        "tpot_p95_ms": round(float(tpot_p95), 2),
        "e2e_p50_ms": round(float(e2e_p50), 2),
        "e2e_p95_ms": round(float(e2e_p95), 2),
    }

    return request_rows, summary_row

def write_csv(filepath, rows, fieldnames):
    """Write a list of row dicts to a CSV file."""
    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

async def main():
    suites = [
        # Warm-up request
        ("weak", 2, 1, True),
        # Actual Week 1 Baseline Tests
        ("weak", 20, 1, False),
        ("weak", 20, 4, False),
        ("strong", 20, 2, False),
    ]

    all_request_rows = []
    summary_rows = []

    for tier, total_requests, concurrency, is_warmup in suites:
        req_rows, sum_row = await run_suite(
            tier=tier,
            total_requests=total_requests,
            concurrency=concurrency,
            is_warmup=is_warmup,
        )
        all_request_rows.extend(req_rows)
        summary_rows.append(sum_row)

    output_dir = Path(__file__).resolve().parent
    results_csv = output_dir / "benchmark_week1_results.csv"
    summary_csv = output_dir / "benchmark_week1_summary.csv"

    write_csv(
        results_csv,
        all_request_rows,
        [
            "tier",
            "concurrency",
            "total_requests",
            "is_warmup",
            "request_index",
            "prompt",
            "ttft_ms",
            "tpot_ms",
            "e2e_ms",
            "chunk_count",
        ],
    )
    write_csv(
        summary_csv,
        summary_rows,
        [
            "tier",
            "total_requests",
            "concurrency",
            "is_warmup",
            "ttft_p50_ms",
            "ttft_p95_ms",
            "tpot_p50_ms",
            "tpot_p95_ms",
            "e2e_p50_ms",
            "e2e_p95_ms",
        ],
    )

    print(f"\nSaved per-request results to: {results_csv}")
    print(f"Saved summary results to:     {summary_csv}")

if __name__ == "__main__":
    asyncio.run(main())
