"""One-to-one text is dropped, encoded as an integer, or kept as a string."""
import unittest

import numpy as np
import pandas as pd
from fastdfs import DFSConfig
from fastdfs.api import create_rdb

from rdblearn.config import RDBLearnConfig
from rdblearn.featurizer import RDBFeaturizer
from rdblearn.pipeline import StandardPipeline


def _shop():
    users = pd.DataFrame({
        "uid": ["u1", "u2", "u3", "u4"],
        "bio": ["alpha bio", "beta bio", "gamma bio", "delta bio"],
        "age": [20.0, 30.0, 40.0, 50.0],
    })
    orders = pd.DataFrame({
        "oid": ["o1", "o2", "o3"],
        "uid": ["u1", "u1", "u2"],
        "note": ["hello note", "other note", "third note"],
        "amount": [1.0, 2.0, 3.0],
    })
    rdb = create_rdb(
        name="shop",
        tables={"users": users, "orders": orders},
        primary_keys={"users": "uid", "orders": "oid"},
        foreign_keys=[("orders", "uid", "users", "uid")],
        type_hints={"users": {"bio": "text"}, "orders": {"note": "text"}},
    )
    return rdb


def _fit(
    mode,
    feature_planner="hopkeeper",
    engine="rf2sql",
    task_ids=("u1", "u2"),
    embedding="tfidf_svd",
):
    rdb = _shop()
    config = RDBLearnConfig(
        one_to_one_text=mode,
        flattened_text_embedding=embedding,
        dfs=DFSConfig(feature_planner=feature_planner, engine=engine, max_depth=2, max_nest=1),
    )
    featurizer = RDBFeaturizer(config, "classification")
    X = pd.DataFrame({"uid": list(task_ids)})
    y = pd.Series(np.zeros(len(X), dtype=int), name="label")
    X, y = featurizer.fit_rdb(X, y, rdb, {"uid": "users.uid"}, None)
    return featurizer, featurizer.compute(X), X


def _bio_columns(frame):
    return [col for col in frame.columns if "bio" in col]


def _bio_name(planner):
    if planner == "featuretools":
        return "d1__users.bio"
    return "d1__users[uid].bio"


class TestOneToOneText(unittest.TestCase):
    def test_drop_removes_entity_text_and_child_text(self):
        _, features, _ = _fit("drop")
        self.assertEqual(_bio_columns(features), [])
        self.assertFalse(any("note" in col for col in features.columns))

    def test_integer_code_is_a_direct_feature_for_both_planners(self):
        planners = [("hopkeeper", "rf2sql")]
        try:
            import featuretools  # noqa: F401
        except ImportError:
            featuretools = None
        else:
            planners.append(("featuretools", "featuretools"))

        codes = {"alpha bio": 0.0, "beta bio": 1.0, "gamma bio": 2.0}
        for planner, engine in planners:
            with self.subTest(planner=planner):
                featurizer, features, X = _fit("integer", planner, engine)
                bio = _bio_columns(features)
                self.assertEqual(bio, [_bio_name(planner)], features.columns.tolist())
                expected = X["uid"].map({"u1": codes["alpha bio"], "u2": codes["beta bio"]})
                pd.testing.assert_series_equal(
                    features[bio[0]].reset_index(drop=True),
                    expected.reset_index(drop=True),
                    check_names=False,
                    check_dtype=False,
                )
                self.assertFalse(any("note" in col for col in features.columns))
                held = featurizer.features_for_prediction(
                    pd.DataFrame({"uid": ["u3"]}), None, featurizer.compute
                )
                self.assertEqual(float(held[bio[0]].iloc[0]), codes["gamma bio"])

    def test_raw_string_stays_on_the_flattened_table_and_out_of_the_model_matrix(self):
        for planner, engine in (("hopkeeper", "rf2sql"), ("featuretools", "featuretools")):
            try:
                if planner == "featuretools":
                    import featuretools  # noqa: F401
            except ImportError:
                continue
            with self.subTest(planner=planner):
                featurizer, features, _ = _fit("raw", planner, engine, embedding="none")
                name = _bio_name(planner)
                self.assertEqual(features[name].tolist(), ["alpha bio", "beta bio"])
                self.assertFalse(any("note" in col for col in features.columns))
                model_frame = featurizer.fit_preprocessor(features)
                self.assertNotIn(name, model_frame.columns)
                self.assertFalse(any(dtype == object for dtype in model_frame.dtypes))
                held = featurizer.features_for_prediction(
                    pd.DataFrame({"uid": ["u3"]}), None, featurizer.compute
                )
                self.assertEqual(held[name].iloc[0], "gamma bio")

    def test_default_embedding_replaces_each_string_with_thirty_floats(self):
        featurizer, features, _ = _fit("raw")
        names = featurizer.text_embedding_columns_
        self.assertEqual(names, [f"d1__users[uid].bio__tfidf_{i:02d}" for i in range(30)])
        self.assertNotIn("d1__users[uid].bio", features.columns)
        block = features[names]
        self.assertTrue(all(np.issubdtype(dtype, np.floating) for dtype in block.dtypes))
        self.assertFalse(np.allclose(block.iloc[0].to_numpy(), block.iloc[1].to_numpy()))
        self.assertFalse(any("note" in col for col in features.columns))
        model_frame = featurizer.fit_preprocessor(features)
        self.assertTrue(all(name in model_frame.columns for name in names))
        held = featurizer.features_for_prediction(
            pd.DataFrame({"uid": ["u3"]}), None, featurizer.compute
        )
        self.assertEqual(list(held[names].shape), [1, 30])
        self.assertTrue(np.isfinite(held[names].to_numpy()).all())

    def test_a_repeated_task_key_does_not_forward_text(self):
        _, features, _ = _fit("raw", task_ids=("u1", "u1"))
        self.assertEqual(_bio_columns(features), [])

    def test_pipeline_model_sees_integer_codes_and_not_raw_strings(self):
        rdb = _shop()

        class RecordingClassifier:
            def __init__(self):
                self.columns_ = None
                self.classes_ = None

            def fit(self, X, y):
                self.columns_ = list(X.columns)
                self.classes_ = np.unique(np.asarray(y))
                return self

            def predict_proba(self, X):
                return np.tile([0.4, 0.6], (len(X), 1))

        train = pd.DataFrame({"uid": ["u1", "u2"], "label": [0, 1]})
        val = pd.DataFrame({"uid": ["u3", "u4"], "label": [0, 1]})
        seen = {}

        def factory(mode):
            def make():
                model = RecordingClassifier()
                seen[mode] = model
                return model
            return make

        for mode in ("integer", "raw"):
            pipe = StandardPipeline(
                "classification",
                hops=(2,),
                context_sizes=(10,),
                models={mode: factory(mode)},
                config=RDBLearnConfig(one_to_one_text=mode),
            )
            pipe.fit(train, val, "label", rdb, {"uid": "users.uid"}, None)
            columns = seen[mode].columns_
            if mode == "integer":
                self.assertTrue(any(col.endswith(".bio") or col.endswith("].bio") for col in columns), columns)
            else:
                self.assertTrue(any("__tfidf_" in col and "bio" in col for col in columns), columns)
                self.assertNotIn("d1__users[uid].bio", columns)
            self.assertFalse(any("note" in col for col in columns), columns)
            self.assertTrue(any("__tfidf_" in col and "bio" in col for col in pipe.hop_columns_[2]) == (mode == "raw"))


if __name__ == "__main__":
    unittest.main()
