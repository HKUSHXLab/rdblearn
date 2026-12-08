"""Tests for the RelBench v1 estimator."""
from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import pandas as pd


class TestRelBenchV1Estimator(unittest.TestCase):
    def test_dfs_config_keeps_every_label_row(self):
        from rdblearn.relbench_v1 import RelBenchV1Estimator

        est = RelBenchV1Estimator(
            "classification",
            text_encoder=None,
            context_strategy=None,
            hurdle=None,
        )
        cfg = est._config_for_dfs(123_456)
        self.assertEqual(cfg.max_train_samples, 123_456)
        self.assertEqual(est.feature_source, "collector")
        self.assertTrue(est.raw_dtypes)
        rdb_cfg = est._rdb_config()
        self.assertTrue(rdb_cfg.raw_dtypes)
        self.assertFalse(rdb_cfg.temporal_diff.enabled)
        self.assertIsNone(rdb_cfg.predict_batch_size)

    def test_rejects_unknown_feature_source(self):
        from rdblearn.relbench_v1 import RelBenchV1Estimator

        with self.assertRaises(ValueError):
            RelBenchV1Estimator(
                "classification",
                text_encoder=None,
                context_strategy=None,
                hurdle=None,
                feature_source="boost",
            )

    def test_rejects_bad_knobs(self):
        from rdblearn.relbench_v1 import RelBenchV1Estimator

        with self.assertRaises(ValueError):
            RelBenchV1Estimator("classification", text_encoder="hash")
        with self.assertRaises(ValueError):
            RelBenchV1Estimator("classification", model="nope")

    def test_hard_pool_fit_keeps_transform_text(self):
        from rdblearn import relbench_v1 as mod

        recorded: dict = {}

        class RecordingEst:
            def fit(self, X, y):
                recorded["n_fit"] = len(X)
                return self

        def fake_make(**kwargs):
            recorded["kwargs"] = kwargs
            return RecordingEst()

        est = mod.RelBenchV1Estimator(
            "classification",
            text_encoder="tfidf",
            context_strategy="hard_pool",
            recency_window=20,
            hurdle=None,
            seed=0,
        )
        n = 40
        X = pd.DataFrame(
            {
                "f": np.arange(n, dtype=float),
                "bio__raw_text": [f"row {i}" for i in range(n)],
            }
        )
        y = pd.Series(np.arange(n) % 2)
        t = np.arange(n)
        with mock.patch.dict(
            mod.TFM_FACTORIES,
            {"tabpfn-v3.5": (fake_make, fake_make)},
        ):
            est._fit_tfm(X, y, context_time=t)
        ic = recorded["kwargs"]["inference_config"]
        self.assertTrue(ic["TRANSFORM_TEXT"])
        self.assertIn("SUBSAMPLE_SAMPLES", ic)
        self.assertEqual(recorded["kwargs"]["n_estimators"], 8)
        self.assertLessEqual(recorded["n_fit"], 20)


if __name__ == "__main__":
    unittest.main()
