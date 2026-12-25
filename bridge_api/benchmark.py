"""Measure warmed-up HTTP latency for one bridge per request."""
import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import httpx


def measure(url, warmup, count):
    sample = json.loads(Path(__file__).with_name("example_request.json").read_text())
    times = []
    with httpx.Client(base_url=url, timeout=10, trust_env=False) as client:
        for index in range(warmup + count):
            start = time.perf_counter_ns()
            response = client.post("/predict", json=sample)
            response.raise_for_status()
            result = response.json()
            elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
            if result["structure_id"] != sample["STRUCTURE_NUMBER_008"]:
                raise ValueError("Unexpected bridge identifier in response")
            if index >= warmup:
                times.append(elapsed_ms)
    p95 = statistics.quantiles(times, n=100, method="inclusive")[94]
    return {
        "requests": count,
        "warmup_requests": warmup,
        "concurrency": 1,
        "records_per_request": 1,
        "p50_ms": round(statistics.median(times), 3),
        "p95_ms": round(p95, 3),
        "platform": platform.system(),
        "python": platform.python_version(),
        "scope": "HTTP request through JSON response, including validation, features, and model inference",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--requests", type=int, default=200)
    args = parser.parse_args()
    if args.warmup < 0 or args.requests < 2:
        parser.error("warmup must be nonnegative and requests must be at least 2")
    print(json.dumps(measure(args.url, args.warmup, args.requests), indent=2))


if __name__ == "__main__":
    main()
