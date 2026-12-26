"""Exercise previous → candidate → previous in separate local Uvicorn processes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import httpx

from bridge_api.smoke import check

ROOT = Path(__file__).resolve().parents[1]


def verify_release(folder, port, release=None):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    if release:
        env["BRIDGE_RELEASE"] = release
    start = perf_counter()
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "bridge_api.app:app",
         "--host", "127.0.0.1", "--port", str(port), "--no-access-log"],
        cwd=folder, env=env,
    )
    try:
        url = f"http://127.0.0.1:{port}"
        result = check(url, release)
        if process.poll() is not None:
            raise RuntimeError("The drill process stopped during verification")
        result["start_to_verified_http_seconds"] = round(perf_counter() - start, 3)
        if release:
            with httpx.Client(base_url=url, timeout=10, trust_env=False) as client:
                counters = client.get("/metrics").raise_for_status().json()
            if (counters["prediction_requests"], counters["client_errors"], counters["server_errors"]) != (2, 1, 0):
                raise ValueError(f"Unexpected metrics: {counters}")
            result["monitoring"] = counters
        return result
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path, required=True,
                   help="Project checkout before deployment additions, including its saved model")
    p.add_argument("--port", type=int, default=8317, help="Choose an unused local port")
    args = p.parse_args()
    previous = args.previous.resolve()
    if previous == ROOT or not (previous / "bridge_api/app.py").is_file():
        p.error("--previous must be a separate checkout containing bridge_api/app.py")
    before = verify_release(previous, args.port)
    candidate = verify_release(ROOT, args.port, "candidate-local")
    after = verify_release(previous, args.port)
    if before["release"] != "previous" or after["release"] != "previous":
        raise ValueError("Expected the prior uninstrumented API before and after the candidate")
    print(json.dumps({"scope": "local process restart; no hosted deployment",
                      "previous": before, "candidate": candidate, "rollback": after}, indent=2))


if __name__ == "__main__":
    main()
