"""
Measure in-process inference latency of the saved Search Model.

Loads model/ ONCE, runs a few untimed warm-up predictions, then times
N predictions with time.perf_counter_ns(). Queries are the "text" field
of data/job_queries.jsonl, cycled in file order. Nothing is written;
the model is not modified.

Also (unless --skip-reload) times inference.predict(), which is what
api.py calls: it reloads model/ from disk on every call.

Run from the project folder:
    python bench_model.py
    python bench_model.py --n 200 --warmup 10
"""

import argparse
import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)  # inference.py uses the relative path "model"
sys.path.insert(0, HERE)

import inference  # noqa: E402
from model_io import load_model  # noqa: E402


def cpu_name():
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as file:
            for line in file:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def load_queries(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line)["text"] for line in file if line.strip()]


def report(label, samples_ms):
    values = np.asarray(samples_ms, dtype=float)
    print(label)
    print(f"  n      = {values.size}")
    print(f"  mean   = {values.mean():.3f} ms")
    print(f"  median = {np.median(values):.3f} ms")
    print(f"  p95    = {np.percentile(values, 95):.3f} ms   (numpy linear interpolation)")
    print(f"  min    = {values.min():.3f} ms")
    print(f"  max    = {values.max():.3f} ms")


def time_calls(function, queries, n):
    samples = []
    for i in range(n):
        query = queries[i % len(queries)]
        start = time.perf_counter_ns()
        function(query)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--queries", default=os.path.join("data", "job_queries.jsonl"))
    parser.add_argument("--skip-reload", action="store_true")
    args = parser.parse_args()

    queries = load_queries(args.queries)

    print("CPU:     ", cpu_name(), f"({os.cpu_count()} logical CPUs)")
    print("OS:      ", platform.platform())
    print("Python:  ", sys.version.split()[0], platform.python_implementation())
    print("NumPy:   ", np.__version__)
    print("Queries: ", f"{len(queries)} from {args.queries}, cycled in order")
    print("Timed:   ", f"{args.n} predictions after {args.warmup} untimed warm-up predictions")
    print()

    start = time.perf_counter_ns()
    model = load_model(inference.MODEL_DIRECTORY)
    load_ms = (time.perf_counter_ns() - start) / 1e6
    print(f"Model load (once, single measurement): {load_ms:.3f} ms")
    print()

    for query in queries[: args.warmup]:
        model.predict(query)

    report("[A] model.predict(), model loaded once", time_calls(model.predict, queries, args.n))

    if not args.skip_reload:
        print()
        for query in queries[: args.warmup]:
            inference.predict(query)
        report(
            "[B] inference.predict() as used by api.py (reloads model/ every call)",
            time_calls(inference.predict, queries, args.n),
        )


if __name__ == "__main__":
    main()
