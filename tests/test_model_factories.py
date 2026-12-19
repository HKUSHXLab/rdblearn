import pytest

from rdblearn.constants import TABICL_DEFAULT_CONFIG, TABPFN_DEFAULT_CONFIG
from rdblearn.estimator import RDBLearnClassifier
import numpy as np
import pandas as pd
from sklearn.base import clone

from rdblearn.utils import (
    KUMO_TABULAR_SIZES,
    KumoTabularWrapperClassifier,
    KumoTabularWrapperRegressor,
    kumo_large_max_columns,
    select_kumo_large_columns,
    TABPFN_VERSIONS,
    TFM_FACTORIES,
    make_tabicl_classifier,
    make_tabicl_regressor,
    make_tabpfn_classifier,
    make_tabpfn_regressor,
)


@pytest.mark.parametrize("version", TABPFN_VERSIONS)
def test_make_tabpfn_versions(version):
    pytest.importorskip("tabpfn")
    for est in (make_tabpfn_classifier(version, device="cpu"), make_tabpfn_regressor(version, device="cpu")):
        assert est.fit_mode == "fit_with_cache"
        assert est.kv_cache_precision == "auto"
        assert est.device == "cpu"
        assert est.n_estimators == TABPFN_DEFAULT_CONFIG["n_estimators"]
    expected = {
        "v3.5": "tabpfn-v3.5-20260909.safetensors",
        "v3.5-fast": "tabpfn-v3.5-fast-20260909.safetensors",
    }.get(version)
    if expected is not None:
        assert str(make_tabpfn_classifier(version).model_path).endswith(expected)


def test_make_tabpfn_overrides_and_unknown_version():
    pytest.importorskip("tabpfn")
    clf = make_tabpfn_classifier("v3.5-fast", fit_mode="fit_preprocessors", n_estimators=4)
    assert (clf.fit_mode, clf.n_estimators) == ("fit_preprocessors", 4)
    with pytest.raises(ValueError):
        make_tabpfn_classifier("v4")


def test_make_tabicl_uses_v2_with_kv_cache():
    pytest.importorskip("tabicl")
    clf, reg = make_tabicl_classifier(device="cpu"), make_tabicl_regressor(device="cpu")
    assert clf.checkpoint_version.startswith("tabicl-classifier-v2")
    assert reg.checkpoint_version.startswith("tabicl-regressor-v2")
    for est in (clf, reg):
        assert est.kv_cache is True
        assert est.n_estimators == TABICL_DEFAULT_CONFIG["n_estimators"]
        assert est.device == "cpu"


def test_tfm_factories_cover_both_tasks():
    pytest.importorskip("tabpfn")
    pytest.importorskip("tabicl")
    for size in KUMO_TABULAR_SIZES:
        clf, reg = (make(device="cpu") for make in TFM_FACTORIES[f"kumo-tabular-{size}"])
        assert isinstance(clf, KumoTabularWrapperClassifier) and clf.size == size
        assert isinstance(reg, KumoTabularWrapperRegressor) and reg.size == size
    for name, (make_clf, make_reg) in TFM_FACTORIES.items():
        assert make_clf(device="cpu") is not None, name
        assert make_reg(device="cpu") is not None, name


def test_class_cap_per_base_estimator():
    pytest.importorskip("tabpfn")
    pytest.importorskip("tabicl")
    cap = lambda est: RDBLearnClassifier(base_estimator=est)._base_estimator_max_classes()
    assert cap(make_tabpfn_classifier("v3.5", device="cpu")) == 160
    assert cap(make_tabpfn_classifier("v2.5", device="cpu")) == 10
    assert cap(make_tabicl_classifier(device="cpu")) is None
    assert cap(KumoTabularWrapperClassifier(device="cpu")) is None
    assert cap(object()) == 10


def _toy_frame(n=120, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.integers(0, 3, size=n)})
    return X, rng


def test_kumo_query_batches_are_5000_rows():
    clf = KumoTabularWrapperClassifier()
    clf.classes_ = np.array(["neg", "pos"])

    class _Values:
        def __init__(self, n):
            self._n = n

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.zeros((self._n, 2))

    widths = []

    class _Model:
        def predict(self, table):
            widths.append(len(table))
            return type("Out", (), {"numerical": _Values(len(table)), "columns": {"numerical": [0, 1]}})()

    clf.model_ = _Model()
    clf._table = lambda frame: frame
    clf._release_predict_cache = lambda: None
    proba = clf.predict_proba(pd.DataFrame({"a": np.arange(12000)}))
    assert widths == [5000, 5000, 2000]
    assert proba.shape == (12000, 2)

    large = KumoTabularWrapperClassifier(size="large")
    large.classes_ = np.array(["neg", "pos"])
    large.model_ = _Model()
    large._table = lambda frame: frame
    large._release_predict_cache = lambda: None
    widths.clear()
    large.predict_proba(pd.DataFrame({"a": np.arange(3000)}))
    assert widths == [1024, 1024, 952]


def test_kumo_large_column_budget_follows_context_size():
    assert kumo_large_max_columns(1) == 1330
    assert kumo_large_max_columns(100_000) == 1330
    assert kumo_large_max_columns(100_001) == 470
    assert kumo_large_max_columns(200_000) == 470
    assert kumo_large_max_columns(200_001) == 440
    assert kumo_large_max_columns(300_000) == 440
    assert kumo_large_max_columns(500_000) == 440


def test_kumo_large_keeps_shallow_hops_and_subsamples_the_overflow_hop():
    columns = [
        "id",
        "d0__age",
        "d1__posts.COUNT(id)",
        "d1__posts.MEAN(score)",
        "d1_posts_epochtime_diff",
        "d2__a",
        "d2__b",
        "d2__c",
        "d2__d",
        "d3__later",
    ]
    # Hop 0 has 2, hop 1 has 3, so a budget of 6 keeps both and 1 of the 4 hop-2 columns.
    kept = select_kumo_large_columns(columns, cap=6, random_state=0)
    assert kept[:5] == columns[:5]
    assert len(kept) == 6
    assert kept[5] in columns[5:9]
    assert "d3__later" not in kept
    assert select_kumo_large_columns(columns, cap=6, random_state=0) == kept
    assert select_kumo_large_columns(columns, cap=6, random_state=1) != kept
    # A budget that lands inside hop 0 does not take any later hop.
    only_hop0 = select_kumo_large_columns(columns, cap=1, random_state=0)
    assert len(only_hop0) == 1
    assert only_hop0[0] in ("id", "d0__age")


def test_kumo_large_keeps_a_seeded_column_subset():
    frame = pd.DataFrame({f"c{i}": np.arange(20) for i in range(1400)})
    first = KumoTabularWrapperClassifier(size="large", random_state=0)
    second = KumoTabularWrapperClassifier(size="large", random_state=0)
    other = KumoTabularWrapperClassifier(size="large", random_state=1)
    medium = KumoTabularWrapperClassifier(size="medium", random_state=0)
    kept = first._limit_large_columns(frame)
    assert kept.shape == (20, 1330)
    assert list(kept.columns) == list(second._limit_large_columns(frame).columns)
    assert list(kept.columns) != list(other._limit_large_columns(frame).columns)
    assert medium._limit_large_columns(frame).shape == (20, 1400)

    seen = []

    class _Values:
        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.zeros((20, 1))

    class _Model:
        def predict(self, table):
            seen.append(list(table.columns))
            return type("Out", (), {"numerical": _Values(), "columns": {"numerical": [0]}})()

    first.feature_columns_ = list(kept.columns)
    first.model_ = _Model()
    first.classes_ = np.array(["neg"])
    first._table = lambda incoming: incoming
    first._release_predict_cache = lambda: None
    proba = first.predict_proba(frame)
    assert seen == [list(kept.columns)]
    assert proba.shape == (20, 1)


def test_kumo_classifier_small_cpu():
    pytest.importorskip("sdm")
    X, rng = _toy_frame()
    y = np.where(X["a"] + 0.1 * rng.normal(size=len(X)) > 0, "pos", "neg")
    clf = KumoTabularWrapperClassifier(size="small", device="cpu", n_estimators=2)
    clf.fit(X.iloc[:80], y[:80])
    proba = clf.predict_proba(X.iloc[80:])
    assert proba.shape == (40, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-4)
    assert list(clf.classes_) == ["neg", "pos"]
    assert (clf.predict(X.iloc[80:]) == y[80:]).mean() > 0.8
    # The fitted context is reused: a second call must give the same result.
    np.testing.assert_allclose(clf.predict_proba(X.iloc[80:]), proba, rtol=1e-5)
    assert clone(clf).get_params() == clf.get_params()


def test_kumo_classifier_many_classes_single_head():
    pytest.importorskip("sdm")
    X, rng = _toy_frame(n=300)
    y = rng.integers(0, 13, size=len(X))
    clf = KumoTabularWrapperClassifier(size="small", device="cpu", n_estimators=1)
    clf.fit(X.iloc[:250], y[:250])
    assert clf.predict_proba(X.iloc[250:]).shape == (50, len(np.unique(y[:250])))


def test_kumo_regressor_small_cpu():
    pytest.importorskip("sdm")
    X, rng = _toy_frame()
    y = 3.0 * X["a"].to_numpy() + 0.1 * rng.normal(size=len(X))
    reg = KumoTabularWrapperRegressor(size="small", device="cpu", n_estimators=2)
    reg.fit(X.iloc[:80], y[:80])
    quantiles = reg.predict_quantiles(X.iloc[80:])
    assert quantiles.shape == (40, 999)
    np.testing.assert_allclose(reg.predict(X.iloc[80:]), quantiles[:, 499])
    assert np.corrcoef(reg.predict(X.iloc[80:]), y[80:])[0, 1] > 0.9
    reg.set_params(output_type="mean")
    np.testing.assert_allclose(reg.predict(X.iloc[80:]), quantiles.mean(axis=1))
