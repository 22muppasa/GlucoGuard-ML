from unittest import TestCase
from fastapi.testclient import TestClient
from app import app

sample = dict(gender="Other", age=45, hypertension=0, heart_disease=0,
              smoking_history="No Info", bmi=25, HbA1c_level=5, blood_glucose_level=100)


class Contract(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app).__enter__()
        cls.addClassCleanup(cls.client.__exit__, None, None, None)

    def test_threshold(self):
        r = self.client.post("/predict", json=sample).json()
        self.assertEqual(r["threshold"], 0.42)
        self.assertTrue(0 <= r["score"] <= 1)
        self.assertEqual(r["prediction"], int(r["score"] >= r["threshold"]))

    def test_order(self):
        reverse = dict(reversed(list(sample.items())))
        self.assertEqual(self.client.post("/predict", json=sample).json(),
                         self.client.post("/predict", json=reverse).json())

    def test_validation(self):
        for change in [dict(age=-1), dict(bmi=0), dict(extra=True), dict(smoking_history="invalid")]:
            self.assertEqual(self.client.post("/predict", json=sample | change).status_code, 422)

    def test_health(self):
        self.assertEqual(self.client.get("/health").json()["model"], "original-csv-mlp")

    def test_uci_dataset(self):
        from train import load, UCI
        x, y, info = load(UCI, "uci")
        self.assertEqual(info["raw_counts_0_1"], [200, 320])
        self.assertEqual(len(x), 251)

    def test_export(self):
        import json
        from pathlib import Path
        report = json.loads(Path(__file__).with_name("original-results.json").read_text())
        self.assertEqual(report["verified_inference_rows"], 19193)
        self.assertEqual(report["confusion_matrix"], [[17444, 71], [524, 1154]])
