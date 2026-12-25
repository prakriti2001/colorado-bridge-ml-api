import csv
import json
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from bridge_api.app import app

ROOT = Path(__file__).resolve().parents[1]


class BridgeApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        client = TestClient(app)
        cls.client = client.__enter__()
        cls.addClassCleanup(client.__exit__, None, None, None)
        cls.example = json.loads((ROOT / "bridge_api/example_request.json").read_text())

    def test_health(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok", "model": "logistic"})

    def test_matches_saved_holdout_score(self):
        response = self.client.post("/predict", json=self.example)
        self.assertEqual(response.status_code, 200, response.text)
        prediction = response.json()
        with (ROOT / "results/final_record_scores.csv").open(newline="") as stream:
            expected = next(row for row in csv.DictReader(stream)
                            if row["STRUCTURE_NUMBER_008"] == prediction["structure_id"])
        self.assertEqual(prediction["structure_id"], "0400-4")
        self.assertEqual(prediction["inventory_year"], 2024)
        self.assertAlmostEqual(prediction["calibrated_probability_unvalidated"], float(expected["score"]), places=12)
        self.assertLessEqual(0, prediction["ranking_score"])
        self.assertLessEqual(prediction["ranking_score"], 1)

    def test_rejects_missing_field(self):
        payload = dict(self.example)
        del payload["ADT_029"]
        self.assertEqual(self.client.post("/predict", json=payload).status_code, 422)

    def test_rejects_invalid_fields(self):
        for field, invalid in {"STRUCTURE_NUMBER_008": "", "LOWEST_RATING": 10,
                               "ADT_029": -1, "PERCENT_ADT_TRUCK_109": 101,
                               "YEAR_BUILT_027": 2025, "BRIDGE_CONDITION": "P",
                               "inventory_year": "2024", "target": 0}.items():
            with self.subTest(field=field):
                payload = dict(self.example, **{field: invalid})
                self.assertEqual(self.client.post("/predict", json=payload).status_code, 422)

    def test_rejects_malformed_json(self):
        response = self.client.post("/predict", content="{", headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
