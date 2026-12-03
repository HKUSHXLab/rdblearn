"""Tests for the RelArena RelBench v1 model plugin (hop-only space)."""
from __future__ import annotations

import unittest
from types import SimpleNamespace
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


class TestRelArenaModelRegistration(unittest.TestCase):
    def test_space_is_hop_only_default_first(self):
        from rdblearn.relarena_model import RELBENCH_V1_SPACE, RDBLearnRelBenchV1Model
        from relarena_core.registry import registry

        self.assertEqual(
            RELBENCH_V1_SPACE.default_overrides,
            {"max_depth": 4, "feature_source": "collector"},
        )
        self.assertEqual(
            RELBENCH_V1_SPACE.fixed_grid,
            [
                {"max_depth": 4, "feature_source": "collector"},
                {"max_depth": 2, "feature_source": "collector"},
                {"max_depth": 3, "feature_source": "collector"},
            ],
        )
        self.assertIs(registry.get("rdblearn-relbench-v1-2026-11-26"), RDBLearnRelBenchV1Model)
        self.assertIs(registry.get("rdblearn-relbench-v1-latest"), RDBLearnRelBenchV1Model)
        self.assertEqual(registry.kind("rdblearn-relbench-v1-latest"), "model")
        self.assertIs(registry.search_space("rdblearn-relbench-v1-2026-11-26"), RELBENCH_V1_SPACE)

    def test_fit_uses_config_depth_once(self):
        from relbench.base import TaskType
        from relarena_core import RunIdentity

        from rdblearn.relarena_model import RDBLearnRelBenchV1Model

        calls = []

        class FakeEst:
            classes_ = np.array([0, 1])

            def __init__(self, task_type, **kwargs):
                kwargs = {"task_type": task_type, **kwargs}
                calls.append(kwargs)

            def fit(self, *args, **kwargs):
                return self

            def predict_proba(self, X):
                return np.column_stack([np.full(len(X), 0.4), np.full(len(X), 0.6)])

        train = SimpleNamespace(
            df=pd.DataFrame(
                {
                    "driver_id": ["0", "1"],
                    "date": pd.to_datetime(["2020-01-01", "2020-01-02"]),
                    "y": [0, 1],
                }
            )
        )
        drivers = SimpleNamespace(
            df=pd.DataFrame({"driver_id": ["0", "1"]}),
            pkey_col="driver_id",
            fkey_col_to_pkey_table={},
            time_col=None,
        )
        db = SimpleNamespace(table_dict={"drivers": drivers})
        task = SimpleNamespace(
            task_type=TaskType.BINARY_CLASSIFICATION,
            target_col="y",
            entity_col="driver_id",
            entity_table="drivers",
            time_col="date",
        )

        with mock.patch("rdblearn.relarena_model.RelBenchV1Estimator", FakeEst), mock.patch(
            "rdblearn.relarena_model.database_to_rdb", return_value="rdb"
        ), mock.patch(
            "rdblearn.relarena_model.key_mappings_for_task",
            return_value={"driver_id": "drivers.driver_id"},
        ):
            model = RDBLearnRelBenchV1Model(
                {"max_depth": 3},
                run_identity=RunIdentity("rel-f1", "fp", "driver-dnf", "tfp"),
            )
            model.fit(task, db, train, None, seed=0)
            pred = model.predict(
                task,
                db,
                SimpleNamespace(
                    df=pd.DataFrame(
                        {
                            "driver_id": ["0"],
                            "date": pd.to_datetime(["2020-03-01"]),
                        }
                    )
                ),
            )

        self.assertEqual(calls[0]["max_depth"], 3)
        self.assertEqual(calls[0]["model"], "tabpfn-v3.5")
        self.assertFalse(calls[0]["hub"])
        self.assertFalse(calls[0]["period"])
        self.assertEqual(calls[0]["feature_source"], "collector")
        self.assertTrue(calls[0]["raw_dtypes"])
        self.assertEqual(calls[0]["task_id"], "relbench::rel-f1::driver-dnf")
        with mock.patch("rdblearn.relarena_model.RelBenchV1Estimator", FakeEst), mock.patch(
            "rdblearn.relarena_model.database_to_rdb", return_value="rdb"
        ), mock.patch(
            "rdblearn.relarena_model.key_mappings_for_task",
            return_value={"driver_id": "drivers.driver_id"},
        ):
            RDBLearnRelBenchV1Model(
                {"max_depth": 4, "feature_source": "collector"},
                run_identity=RunIdentity("rel-f1", "fp", "driver-dnf", "tfp"),
            ).fit(task, db, train, None, seed=0)
        self.assertEqual(calls[1]["feature_source"], "collector")
        self.assertEqual(pred.shape, (1,))
        np.testing.assert_allclose(pred, [0.6])


if __name__ == "__main__":
    unittest.main()
