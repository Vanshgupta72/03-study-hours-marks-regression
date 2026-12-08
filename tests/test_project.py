import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DEFAULT_DATA_PATH
from src.data import load_dataset
from src.modeling import train_model, load_model, predict_marks

class StudyHoursRegressionTests(unittest.TestCase):
    def test_sample_dataset_is_valid(self):
        df = load_dataset()
        self.assertEqual(list(df.columns), ["HOURS", "MARKS"])
        self.assertGreaterEqual(len(df), 5)
        self.assertFalse(df.isna().any().any())

    def test_train_save_reload_and_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.joblib"
            metrics_path = Path(tmp) / "metrics.json"
            plot_path = Path(tmp) / "plot.png"
            model, metrics = train_model(
                model_path=model_path, metrics_path=metrics_path, plot_path=plot_path
            )
            self.assertTrue(model_path.exists())
            self.assertTrue(metrics_path.exists())
            self.assertTrue(plot_path.exists())
            reloaded = load_model(model_path)
            prediction = predict_marks(reloaded, 5)
            self.assertTrue(np.isfinite(prediction))
            self.assertGreaterEqual(prediction, 0)
            self.assertLessEqual(prediction, 100)
            self.assertEqual(metrics["dataset_rows"], 20)
            self.assertEqual(metrics["train_rows"] + metrics["test_rows"], 20)
            self.assertIn("mae", metrics)
            self.assertIn("mse", metrics)
            self.assertIn("rmse", metrics)

    def test_invalid_hours_rejected(self):
        model, _ = train_model()
        for value in (-1, 25, float("nan"), float("inf"), "abc"):
            with self.assertRaises(ValueError):
                predict_marks(model, value)

    def test_missing_model_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "Run"):
                load_model(Path(tmp) / "missing.joblib")

    def test_non_finite_model_output_is_rejected(self):
        class InvalidModel:
            def predict(self, frame):
                return np.array([float("inf")])

        with self.assertRaisesRegex(ValueError, "non-finite"):
            predict_marks(InvalidModel(), 5)

    def test_dataset_validation_rejects_invalid_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            pd.DataFrame({"HOURS": [1, 2, -3, 4, 5], "MARKS": [20, 30, 40, 50, 60]}).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_dataset(path)

if __name__ == "__main__":
    unittest.main()
