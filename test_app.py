from unittest import TestCase
from fastapi.testclient import TestClient
from app import app

sample = dict(gender="Other", age=45, hypertension=0, heart_disease=0,
              smoking_history="unknown", bmi=25, HbA1c_level=5, blood_glucose_level=100)


class Contract(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app).__enter__()
        cls.addClassCleanup(cls.client.__exit__, None, None, None)

    def test_threshold(self):
        r = self.client.post("/predict", json=sample).json()
        self.assertTrue(r["synthetic"])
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
        self.assertEqual(self.client.get("/health").json()["mode"], "synthetic")
