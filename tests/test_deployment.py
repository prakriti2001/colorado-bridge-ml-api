import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from bridge_api.app import app


EXAMPLE = Path(__file__).resolve().parents[1] / "bridge_api/example_request.json"


class DeploymentChecks(TestCase):
    def test_release_identity_and_metrics(self):
        with patch.dict("os.environ", {"BRIDGE_RELEASE": "test-release"}), TestClient(app) as client:
            self.assertEqual(client.get("/version").json(), {"release": "test-release"})
            self.assertEqual(client.get("/metrics").json()["prediction_requests"], 0)
            self.assertEqual(client.post("/predict", json=json.loads(EXAMPLE.read_text())).status_code, 200)
            self.assertEqual(client.post("/predict", json={}).status_code, 422)
            snapshot = client.get("/metrics").json()
            self.assertEqual(snapshot["prediction_requests"], 2)
            self.assertEqual(snapshot["client_errors"], 1)
            self.assertEqual(snapshot["server_errors"], 0)
            self.assertGreater(snapshot["mean_handler_ms"], 0)

    def test_health_probes_are_excluded(self):
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.get("/metrics").json()["prediction_requests"], 0)
