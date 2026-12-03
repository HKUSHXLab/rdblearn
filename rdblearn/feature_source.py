"""Choose the relational feature matrix: fastdfs DFS or HopKeeper.

``dfs`` is the RelBench v1 path already in this package. ``collector`` calls
:func:`hopkeeper.compute_features` from the HopKeeper package
(https://github.com/HKUSHXLab/HopKeeper).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

FEATURE_SOURCES = ("dfs", "collector")

#: Nest cap used by the HopKeeper runs. The hop knob is still ``max_depth``.
COLLECTOR_MAX_NEST = 2

# (id(db), train_key) -> label frame object reused so hop trials share one matrix.
_FIT_FRAMES: dict[tuple[Any, Any], pd.DataFrame] = {}


def normalize_feature_source(value: str) -> str:
    name = str(value).strip().lower()
    if name not in FEATURE_SOURCES:
        raise ValueError(
            f"feature_source must be one of {FEATURE_SOURCES}, got {value!r}"
        )
    return name


class _Table:
    """RelBench-shaped table: the collector only reads ``.df``."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df


def _import_collector():
    try:
        from hopkeeper import compute_features
    except ImportError as exc:
        raise ImportError(
            "HopKeeper is not installed. Install "
            "https://github.com/HKUSHXLab/HopKeeper."
        ) from exc
    return compute_features


def _fit_frame(db: Any, train_key: Any, df: pd.DataFrame) -> pd.DataFrame:
    """Reuse one frame object per ``(db, train_key)`` across hop trials."""
    if train_key is None:
        return df
    key = (id(db), train_key)
    cached = _FIT_FRAMES.get(key)
    if cached is None:
        _FIT_FRAMES[key] = df
        return df
    return cached


def collector_features(
    task: Any,
    db: Any,
    frame: pd.DataFrame,
    *,
    depth: int,
    max_hop: int,
    history: pd.DataFrame,
    aggregators: tuple[str, ...],
    train_key: Any = None,
) -> pd.DataFrame:
    """Collector matrix for ``frame``, sliced to hops ``<= depth``.

    ``history`` is the fit table (train, or train+val on refit) and supplies
    past labels. ``train_key`` keeps hop trials on the same frame object so the
    collector computes the deep matrix once.
    """
    compute = _import_collector()
    stable = _fit_frame(db, train_key, frame)
    hist = _fit_frame(db, ("history", train_key), history) if train_key is not None else history
    return compute(
        task,
        db,
        _Table(stable if train_key is not None else frame),
        depth=int(depth),
        max_hop=int(max_hop),
        max_nest=COLLECTOR_MAX_NEST,
        aggregators=tuple(aggregators),
        keep_anchor_columns=True,
        history_table=_Table(hist),
        periodic=False,
    )
