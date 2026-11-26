"""
Measure end-to-end latency of POST /api/ai-search/test on a running server.

Start the server first, in another terminal:
    python -m uvicorn api:app --host 127.0.0.1 --port 8000

Then:
    python bench_api.py
    python bench_api.py --n 200 --warmup 10 --url http://127.0.0.1:8000

Client-side round-trip time per request (send -> full response body
received), measured with time.perf_counter_ns() around a keep-alive
requests.Session().post(). Queries are the "text" field of
data/job_queries.jsonl, cycled in file order. Any non-200 response
is counted and reported.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import requests

HERE = os.path.dirname(os.path.abspath(__file__))


def load_queries(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line)["text"] for line in file if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--queries", default=os.path.join(HERE, "data", "job_queries.jsonl"))
    args = parser.parse_args()

    queries = load_queries(args.queries)
    endpoint = args.url.rstrip("/") + "/api/ai-search/test"
    session = requests.Session()

    health = session.get(args.url.rstrip("/") + "/", timeout=10)
    print("Health check:", health.status_code, health.text)
    print("Endpoint:    ", endpoint)
    print("Python:      ", sys.version.split()[0], "| requests", requests.__version__)
    print("Queries:     ", f"{len(queries)} from {os.path.relpath(args.queries, HERE)}, cycled in order")
    print("Timed:       ", f"{args.n} requests after {args.warmup} untimed warm-up requests (keep-alive session)")
    print()

    for query in queries[: args.warmup]:
        session.post(endpoint, json={"query": query}, timeout=30).raise_for_status()

    samples = []
    errors = 0
    for i in range(args.n):
        query = queries[i % len(queries)]
        start = time.perf_counter_ns()
        response = session.post(endpoint, json={"query": query}, timeout=30)
        samples.append((time.perf_counter_ns() - start) / 1e6)
        if response.status_code != 200:
            errors += 1

    values = np.asarray(samples, dtype=float)
    print("POST /api/ai-search/test, client-side round trip")
    print(f"  n        = {values.size}")
    print(f"  non-200  = {errors}")
    print(f"  mean     = {values.mean():.3f} ms")
    print(f"  median   = {np.median(values):.3f} ms")
    print(f"  p95      = {np.percentile(values, 95):.3f} ms   (numpy linear interpolation)")
    print(f"  min      = {values.min():.3f} ms")
    print(f"  max      = {values.max():.3f} ms")
    print(f"  throughput (sequential) = {values.size / (values.sum() / 1000):.1f} req/s")


if __name__ == "__main__":
    main()
