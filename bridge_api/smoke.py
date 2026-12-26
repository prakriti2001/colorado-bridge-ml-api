"""Check service health, release identity, one prediction and request validation."""
import argparse
import json
import math
import time
from pathlib import Path

import httpx

EXAMPLE = Path(__file__).with_name("example_request.json")


def check(url, expected_release=None):
    with httpx.Client(base_url=url, timeout=10, trust_env=False) as client:
        for _ in range(30):
            try:
                response = client.get("/health")
                if response.status_code == 200:
                    break
            except httpx.TransportError:
                pass
            time.sleep(1)
        else:
            raise RuntimeError("API did not become healthy")
        if response.json() != {"status": "ok", "model": "logistic"}:
            raise ValueError("Unexpected health response")
        version = client.get("/version")
        release = version.raise_for_status().json()["release"] if expected_release else (
            version.json()["release"] if version.status_code == 200 else "previous")
        if expected_release and release != expected_release:
            raise ValueError(f"Expected {expected_release}, found {release}")
        prediction = client.post("/predict", json=json.loads(EXAMPLE.read_text())).raise_for_status().json()
        if prediction["structure_id"] != "0400-4" or not math.isclose(
            prediction["calibrated_probability_unvalidated"], 0.14722022682836086, abs_tol=1e-10
        ):
            raise ValueError("Score deviates from the saved holdout result")
        invalid = client.post("/predict", json={})
        if invalid.status_code != 422:
            raise ValueError(f"Expected invalid request to return 422, got {invalid.status_code}")
        return {"release": release, "health": 200, "prediction": 200, "invalid_request": 422,
                "score": prediction["calibrated_probability_unvalidated"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--expected-release")
    args = parser.parse_args()
    print(json.dumps(check(args.url, args.expected_release), indent=2))


if __name__ == "__main__":
    main()
