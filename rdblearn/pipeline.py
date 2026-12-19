"""Standard RDBLearn pipeline.

1. Plan once with HopKeeper at the deepest hop (``max(hops)``) and execute with
   ``rf2sql`` on the training table plus the full validation set. A training
   table larger than ``max_train_rows`` is cut to its most recent rows before
   those rows are featurized. The target-history table keeps every training row.
   Then keep a context sample of the feature rows, ``max(context_sizes)`` of them.
   ``recency`` keeps the latest rows, newest first, so each smaller context is a
   prefix of that window. ``uniform`` draws the rows at random. Target-history
   augmentation and temporal-difference features are on. The fastdfs session
   belongs to that featurizer, not to a model.
2. Sweep every (hop, context size, foundation model) triple on validation. A
   hop-``h`` candidate uses the columns HopKeeper would emit at that hop. A context
   size uses the first that many rows of the downsampled feature table (fewer when
   the training table is smaller). A higher hop whose feature columns repeat a
   lower hop is skipped, and a larger context that would train on the same rows
   as a smaller context is skipped. Models are fit on the preprocessed frame directly.
3. Refit the best triple on the capped train rows plus validation: a new featurizer
   (its own session, because the target history now includes validation) computes
   features for those rows. Its history table is the whole training table plus
   validation. One model is then fit on a sample capped at the winning context size.
"""
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Union

import numpy as np
import pandas as pd
from fastdfs import RDB, DFSConfig
from fastdfs.dfs import dfs_feature_column_name, get_dfs_engine
from loguru import logger
from sklearn import metrics as skm

from .config import RDBLearnConfig, TemporalDiffConfig
from .constants import RDBLEARN_DEFAULT_CONFIG
from .featurizer import RDBFeaturizer
from .modeling import FittedModel
from .preprocessing import TabularPreprocessor
from .utils import TFM_FACTORIES

# name -> (score function taking (y_true, prediction, classes), greater is better)
# Regression metrics score the point prediction chosen by ``regression_output_type``
# (median by default). The median minimises absolute error (``mae``); the mean minimises
# squared error, so prefer ``regression_output_type="mean"`` when selecting on ``rmse``
# or ``r2``.
METRICS: Dict[str, Any] = {
    "roc_auc": (lambda y, p, classes: _roc_auc(y, p, classes), True),
    "accuracy": (lambda y, p, classes: skm.accuracy_score(y, classes[np.argmax(p, axis=1)]), True),
    "log_loss": (lambda y, p, classes: skm.log_loss(y, p, labels=classes), False),
    "mae": (lambda y, p, classes: skm.mean_absolute_error(y, p), False),
    "rmse": (lambda y, p, classes: float(np.sqrt(skm.mean_squared_error(y, p))), False),
    "r2": (lambda y, p, classes: skm.r2_score(y, p), True),
}


def _frontload_classes(features: pd.DataFrame, y: pd.Series) -> tuple:
    """Move one row of each class to the front so every context prefix keeps all classes."""
    labels = pd.Series(np.asarray(y), name=y.name).reset_index(drop=True)
    first = labels.drop_duplicates().index.tolist()
    rest = [i for i in range(len(labels)) if i not in set(first)]
    order = first + rest
    return features.iloc[order].reset_index(drop=True), labels.iloc[order].reset_index(drop=True)


def _roc_auc(y, proba, classes) -> float:
    if len(classes) == 2:
        return skm.roc_auc_score(np.asarray(y) == classes[1], proba[:, 1])
    return skm.roc_auc_score(y, proba, multi_class="ovr", labels=classes)


def planned_dfs_columns(
    rdb: RDB,
    X: pd.DataFrame,
    key_mappings: Dict[str, str],
    cutoff_time_column: Optional[str],
    config: DFSConfig,
) -> List[str]:
    """Names of the features DFS plans for ``config`` (no feature values are computed).

    fastdfs may still drop planned features while computing, so intersect with the
    computed columns.
    """
    engine = get_dfs_engine(config.engine, config)
    _, target = engine._prepare_target_for_engine(X, key_mappings, cutoff_time_column)
    features = engine.prepare_features(
        rdb.canonicalize_key_types(), target, key_mappings, cutoff_time_column, config
    )
    return [dfs_feature_column_name(f) for f in features]


def _hops_with_new_features(hops, hop_columns):
    """Lowest hop for each distinct feature-column list. Later copies are redundant."""
    kept, skipped = [], []
    seen = {}
    for hop in hops:
        columns = tuple(hop_columns[hop])
        if columns in seen:
            skipped.append((hop, seen[columns]))
        else:
            seen[columns] = hop
            kept.append(hop)
    return kept, skipped


def _contexts_with_new_samples(context_sizes, n_rows):
    """Smallest context for each distinct training-row count. Larger copies are redundant."""
    kept, skipped = [], []
    seen = {}
    for context in context_sizes:
        n_train = min(int(context), int(n_rows))
        if n_train in seen:
            skipped.append((int(context), seen[n_train]))
        else:
            seen[n_train] = int(context)
            kept.append((int(context), n_train))
    return kept, skipped


def most_recent_train_rows(
    frame: pd.DataFrame,
    time_column: Optional[str],
    limit: Optional[int],
) -> pd.DataFrame:
    """The latest ``limit`` rows of the training table.

    Rows are ordered by ``time_column`` and the tail is kept. Missing times are
    older than every recorded time, so they are dropped first. Without a time
    column the tail of ``frame`` is kept. A table already at or under ``limit``,
    and a ``limit`` of ``None``, is returned unchanged.
    """
    if limit is None or len(frame) <= int(limit):
        return frame
    limit = int(limit)
    if time_column is None or time_column not in frame.columns:
        return frame.iloc[-limit:].reset_index(drop=True)
    present = frame.loc[~frame[time_column].isna()].sort_values(time_column, kind="mergesort")
    if len(present) >= limit:
        return present.iloc[-limit:].reset_index(drop=True)
    missing = frame.loc[frame[time_column].isna()]
    return pd.concat([missing.iloc[-(limit - len(present)):], present], ignore_index=True)


def recent_context_positions(
    frame: pd.DataFrame,
    time_column: Optional[str],
    n_keep: int,
) -> np.ndarray:
    """Positions of the latest ``n_keep`` rows, newest first.

    The kept set matches :func:`most_recent_train_rows`: a stable ascending sort
    on ``time_column``, then the tail. Missing times are older than every
    recorded time and fill a shortfall only. The tail is reversed so a prefix
    is the latest rows, and a shared cutoff keeps the same tie break as the
    ascending tail. Without a time column the tail of ``frame`` is reversed.
    """
    n = len(frame)
    n_keep = min(int(n_keep), n)
    positions = np.arange(n)
    if n_keep <= 0:
        return positions[:0]
    if time_column is None or time_column not in frame.columns:
        return positions[-n_keep:][::-1]
    missing = frame[time_column].isna().to_numpy()
    present_pos = positions[~missing]
    if len(present_pos) == 0:
        return positions[-n_keep:][::-1]
    present = pd.DataFrame({"pos": present_pos, "time": frame[time_column].to_numpy()[~missing]})
    present_sorted = present.sort_values("time", kind="mergesort")["pos"].to_numpy()
    if len(present_sorted) >= n_keep:
        kept = present_sorted[-n_keep:]
    else:
        need = n_keep - len(present_sorted)
        kept = np.concatenate([positions[missing][-need:], present_sorted])
    return kept[::-1]


class StandardPipeline:
    """Hop x foundation-model sweep on validation, then refit of the best pair on train + val.

    Args:
        task_type: ``"classification"`` or ``"regression"``.
        hops: HopKeeper hops to sweep. Planning runs once at ``max(hops)``.
        context_sizes: Training-context sizes to sweep, in rows. Features are
            computed once on the training table, then the feature rows are
            downsampled to the largest size. ``context_sampling_method="recency"``
            orders that sample newest first, so each smaller size is the latest
            prefix. ``"uniform"`` draws the rows at random, and classification
            keeps one row of each class before drawing the rest. A size larger
            than the training table uses every row.
            The training rows that are featurized are first cut to the
            ``max_train_rows`` most recent rows; validation rows are left whole.
            Target history keeps every training row.
            A larger size that would train on the same rows as a smaller size is
            skipped. A higher hop whose feature columns repeat a lower hop is
            skipped; a later hop that adds columns still runs.
        models: Names from ``rdblearn.utils.TFM_FACTORIES`` (e.g. ``"tabpfn-v3.5"``,
            ``"kumo-tabular-medium"``, ``"tabicl-v2"``), or a dict of name ->
            zero-argument estimator factory.
        progress_path: Optional JSON file rewritten after each candidate so a
            long sweep can be read before ``fit`` returns.
        metric: Key of :data:`METRICS`; defaults to ``roc_auc`` / ``mae``.
        config: Base ``RDBLearnConfig``. Target augmentation and temporal differences
            are switched on and ``dfs.max_depth`` is set by the pipeline.
        model_params: Keyword overrides passed to every named model factory (e.g. ``device``).
        regression_output_type: Point prediction of regressors, ``"median"`` or ``"mean"``.
            ``None`` keeps ``config.regression_output_type`` (``"median"`` by default).
        max_train_rows: Most recent training rows to featurize. Rows older than
            that stay in the target-history table and are not flattened. ``None``
            featurizes every training row.
        context_sampling_method: ``"recency"`` keeps the latest context rows.
            ``"uniform"`` draws them at random.

    A candidate that runs out of memory is recorded with a NaN score and an ``error``
    in ``results_``; if the best candidate runs out of memory during the refit, the
    next best is refit instead.

    After ``fit``, ``featurizer_`` holds the refit relational database and its fastdfs
    session, and ``model_`` is the refit foundation model. ``predict`` runs new rows
    through that featurizer and then the model.
    """

    def __init__(
        self,
        task_type: str,
        hops: Sequence[int] = (2, 3, 4),
        context_sizes: Sequence[int] = (100_000, 200_000, 300_000),
        models: Union[Sequence[str], Dict[str, Callable[[], Any]]] = ("tabpfn-v3.5", "kumo-tabular-medium"),
        metric: Optional[str] = None,
        config: Optional[RDBLearnConfig] = None,
        model_params: Optional[Dict[str, Any]] = None,
        regression_output_type: Optional[str] = None,
        progress_path: Optional[str] = None,
        max_train_rows: Optional[int] = 1_000_000,
        context_sampling_method: Literal["recency", "uniform"] = "recency",
    ):
        if task_type not in ("classification", "regression"):
            raise ValueError(f"task_type must be 'classification' or 'regression', got {task_type!r}")
        if regression_output_type not in (None, "median", "mean"):
            raise ValueError(
                f"regression_output_type must be 'median', 'mean' or None, got {regression_output_type!r}"
            )
        self.regression_output_type = regression_output_type
        self.task_type = task_type
        self.hops = sorted(set(int(h) for h in hops))
        self.context_sizes = tuple(sorted(set(int(s) for s in context_sizes)))
        if not self.context_sizes or any(s <= 0 for s in self.context_sizes):
            raise ValueError(f"context_sizes must be positive, got {context_sizes!r}")
        self.models = models
        self.progress_path = progress_path
        self.metric = metric or ("roc_auc" if task_type == "classification" else "mae")
        if self.metric not in METRICS:
            raise ValueError(f"Unknown metric {self.metric!r}; expected one of {sorted(METRICS)}")
        self.config = config
        self.model_params = model_params or {}
        if max_train_rows is not None:
            max_train_rows = int(max_train_rows)
            if max_train_rows <= 0:
                raise ValueError(f"max_train_rows must be positive, got {max_train_rows}")
        self.max_train_rows = max_train_rows
        if context_sampling_method not in ("recency", "uniform"):
            raise ValueError(
                f"context_sampling_method must be 'recency' or 'uniform', got {context_sampling_method!r}"
            )
        self.context_sampling_method = context_sampling_method

    # ------------------------------------------------------------------ helpers

    def _model_factories(self) -> Dict[str, Callable[[], Any]]:
        if isinstance(self.models, dict):
            return dict(self.models)
        factories = {}
        for name in self.models:
            if name not in TFM_FACTORIES:
                raise ValueError(f"Unknown model {name!r}; expected one of {sorted(TFM_FACTORIES)}")
            make = TFM_FACTORIES[name][0 if self.task_type == "classification" else 1]
            factories[name] = lambda make=make: make(**self.model_params)
        return factories

    def _config_for_depth(self, depth: int, max_train_samples: Optional[int] = None) -> RDBLearnConfig:
        base = self.config or RDBLearnConfig(**RDBLEARN_DEFAULT_CONFIG)
        dfs = (base.dfs or DFSConfig()).model_copy(update={"max_depth": depth})
        temporal = (base.temporal_diff or TemporalDiffConfig()).model_copy(update={"enabled": True})
        update = {"dfs": dfs, "enable_target_augmentation": True, "temporal_diff": temporal}
        if max_train_samples is not None:
            update["max_train_samples"] = int(max_train_samples)
        if self.regression_output_type is not None:
            update["regression_output_type"] = self.regression_output_type
        return base.model_copy(update=update)

    def _write_progress(self, rows: List[dict]) -> None:
        if not self.progress_path:
            return
        pd.DataFrame(rows).to_json(self.progress_path, orient="records", indent=2)

    def _score(self, model, y, predictions) -> float:
        fn, _ = METRICS[self.metric]
        return float(fn(np.asarray(y), predictions, getattr(model, "classes_", None)))

    def _transformed(self, X: pd.DataFrame) -> pd.DataFrame:
        X_dfs = self.featurizer_.features_for_prediction(X, None, self.featurizer_.compute)
        return self.featurizer_.transform(X_dfs)

    @staticmethod
    def _free_gpu_memory():
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover
            pass

    @staticmethod
    def _is_out_of_memory(error: BaseException) -> bool:
        if isinstance(error, MemoryError):
            return True
        try:
            import torch

            if isinstance(error, torch.cuda.OutOfMemoryError):
                return True
        except ImportError:  # pragma: no cover
            pass
        return isinstance(error, RuntimeError) and "out of memory" in str(error).lower()

    def _fit_model(self, make, config, X, y) -> FittedModel:
        model = FittedModel(make(), self.task_type, config)
        model.fit(X, y)
        return model

    def _features_then_downsample(
        self,
        featurizer: RDBFeaturizer,
        frame: pd.DataFrame,
        target_col: str,
        rdb: RDB,
        key_mappings: Dict[str, str],
        cutoff_time_column: Optional[str],
        n_keep: int,
        history: Optional[pd.DataFrame] = None,
    ):
        """DFS features for every row of ``frame``, then keep ``n_keep`` training rows.

        ``history`` is the target-history table. It can contain training rows that
        ``frame`` no longer has. ``None`` stores history from ``frame``.

        ``featurizer.config.max_train_samples`` stays at the model context cap. It is
        raised only for this call so :meth:`RDBFeaturizer.fit_rdb` does not drop
        task rows before fastdfs runs.
        """
        capped = featurizer.config.max_train_samples
        featurizer.config = featurizer.config.model_copy(update={"max_train_samples": max(len(frame), 1)})
        try:
            X, y = featurizer.fit_rdb(
                frame.drop(columns=[target_col]), frame[target_col],
                rdb, key_mappings, cutoff_time_column, history=history,
            )
            features = featurizer.compute(X)
        finally:
            featurizer.config = featurizer.config.model_copy(update={"max_train_samples": capped})

        features = features.reset_index(drop=True)
        y = pd.Series(np.asarray(y), name=getattr(y, "name", target_col)).reset_index(drop=True)
        if self.context_sampling_method == "recency":
            if len(features) != len(frame) or len(y) != len(features):
                raise RuntimeError(
                    f"Recent context expected one feature row per target row, "
                    f"got frame={len(frame)} features={len(features)} labels={len(y)}"
                )
            positions = recent_context_positions(frame, cutoff_time_column, n_keep)
            features = features.iloc[positions].reset_index(drop=True)
            y = y.iloc[positions].reset_index(drop=True)
            by = (
                cutoff_time_column
                if cutoff_time_column is not None and cutoff_time_column in frame.columns
                else "row order"
            )
            logger.info(
                f"Recent context: kept {len(positions)} of {len(frame)} rows by {by}, newest first."
            )
        elif len(features) > n_keep:
            label_col = target_col if target_col not in features.columns else "__rdbl_sample_target"
            sampled = RDBFeaturizer._downsample(
                features.assign(**{label_col: np.asarray(y)}),
                label_col,
                self.task_type,
                int(n_keep),
                featurizer.config.stratified_sampling,
            )
            y = pd.Series(np.asarray(sampled[label_col]), name=target_col).reset_index(drop=True)
            features = sampled.drop(columns=[label_col]).reset_index(drop=True)
        return features, y, X

    # ------------------------------------------------------------------ API

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        target_col: str,
        rdb: RDB,
        key_mappings: Dict[str, str],
        cutoff_time_column: Optional[str] = None,
    ):
        """Run the sweep and the refit. One call is the supported use.

        The refit session stays open on ``featurizer_`` for later ``predict`` and
        ``score``. A second ``fit`` on the same object opens a new sweep session
        before that session is closed. With the default temporary DuckDB file the
        two sessions do not meet. With a shared ``dfs.engine_path`` the second open
        fails (``Table already exists``). Close ``featurizer_`` at the start of
        ``fit`` before treating a repeated ``fit`` as supported.
        """
        factories = self._model_factories()
        max_hop = max(self.hops)
        max_context = max(self.context_sizes)
        self.target_col_ = target_col
        full_train = train_df
        n_train_rows = len(train_df)
        train_df = most_recent_train_rows(train_df, cutoff_time_column, self.max_train_rows)
        if len(train_df) < n_train_rows:
            by = f" by {cutoff_time_column}" if cutoff_time_column else ""
            logger.info(
                f"Capped the train target table to the {len(train_df)} most recent rows "
                f"(from {n_train_rows}{by}). Target history keeps all {n_train_rows} training rows."
            )

        # 1. One HopKeeper plan at the deepest hop, on every remaining training row.
        #    Downsample the feature rows to the largest context afterwards.
        t0 = time.perf_counter()
        featurizer = RDBFeaturizer(
            self._config_for_depth(max_hop, max_train_samples=max_context), self.task_type
        )
        D_train, y_train, X_train = self._features_then_downsample(
            featurizer, train_df, target_col, rdb, key_mappings, cutoff_time_column, max_context,
            history=full_train,
        )
        D_val = featurizer.features_for_prediction(
            val_df.drop(columns=[target_col]), None, featurizer.compute
        )
        y_val = val_df[target_col]
        featurizer.close()
        self.dfs_seconds_ = time.perf_counter() - t0

        if self.task_type == "classification":
            D_train, y_train = _frontload_classes(D_train, y_train)
        base_columns = [c for c in D_train.columns if c in X_train.columns]
        computed = set(D_train.columns) - set(base_columns)
        self.hop_columns_ = {}
        for hop in self.hops:
            planned = set(planned_dfs_columns(
                featurizer.rdb_, X_train, key_mappings, cutoff_time_column,
                self._config_for_depth(hop).dfs,
            ))
            columns = base_columns + [c for c in D_train.columns if c in planned & computed]
            # TF-IDF components are attached after planning, so they are not in
            # the planned name set. They are a depth-1 direct encoding and belong
            # on every hop the model trains.
            for name in featurizer.text_embedding_columns_:
                if name in computed and name not in columns:
                    columns.append(name)
            self.hop_columns_[hop] = columns
        logger.info(
            f"HopKeeper hop {max_hop}, context {len(D_train)}: {len(computed)} features "
            f"in {self.dfs_seconds_:.1f}s; "
            + ", ".join(f"hop {h}: {len(c) - len(base_columns)}" for h, c in self.hop_columns_.items())
        )

        # 2. Sweep (hop x context size x model) on validation. Preprocessing depends
        #    on the hop's columns and the context's rows, so it is fit once per pair.
        #    A higher hop with the same feature columns, or a larger context with the
        #    same training-row count, would fit the same frame and is skipped.
        hops, skipped_hops = _hops_with_new_features(self.hops, self.hop_columns_)
        contexts, skipped_contexts = _contexts_with_new_samples(self.context_sizes, len(D_train))
        for hop, lower in skipped_hops:
            n_features = len(self.hop_columns_[hop]) - len(base_columns)
            logger.info(f"skip hop={hop}: {n_features} features, same as hop {lower}")
        for context, smaller in skipped_contexts:
            n_train = min(context, len(D_train))
            logger.info(f"skip context={context}: n_train={n_train}, same as context {smaller}")
        rows = []
        prepared: Dict[tuple, tuple] = {}
        fitted: Dict[tuple, tuple] = {}
        for hop in hops:
            cols = self.hop_columns_[hop]
            config = self._config_for_depth(hop)
            for context, n_train in contexts:
                if (hop, n_train) not in prepared:
                    preprocessor = TabularPreprocessor(
                        ag_config=config.ag_config,
                        temporal_diff_config=config.temporal_diff,
                        cutoff_time=cutoff_time_column,
                    )
                    train_slice = D_train.iloc[:n_train][cols]
                    Xt_train = preprocessor.fit(train_slice).transform(train_slice)
                    Xt_val = preprocessor.transform(D_val[cols])
                    prepared[(hop, n_train)] = (Xt_train, Xt_val, y_train.iloc[:n_train])
                Xt_train, Xt_val, y_fit = prepared[(hop, n_train)]
                for name, make in factories.items():
                    key = (hop, n_train, name)
                    if key not in fitted:
                        t0 = time.perf_counter()
                        score, error = float("nan"), None
                        try:
                            model = self._fit_model(make, config, Xt_train, y_fit)
                            predictions = (
                                model.predict_proba(Xt_val)
                                if self.task_type == "classification"
                                else model.predict(Xt_val)
                            )
                            score = self._score(model, y_val, np.asarray(predictions))
                            logger.info(
                                f"hop={hop} context={context} n_train={n_train} model={name}: "
                                f"val {self.metric}={score:.4f}"
                            )
                            del model
                        except Exception as e:
                            if not self._is_out_of_memory(e):
                                raise
                            error = f"{type(e).__name__}: {e}"
                            logger.warning(
                                f"hop={hop} context={context} n_train={n_train} model={name}: "
                                f"out of memory, skipped ({error})"
                            )
                        finally:
                            self._free_gpu_memory()
                        fitted[key] = (score, error, time.perf_counter() - t0)
                    score, error, seconds = fitted[key]
                    rows.append({
                        "hop": hop,
                        "context_size": int(context),
                        "n_train": n_train,
                        "model": name,
                        "n_features": len(cols) - len(base_columns),
                        f"val_{self.metric}": score,
                        "seconds": seconds,
                        "error": error,
                    })
                    self.results_ = pd.DataFrame(rows)
                    self._write_progress(rows)

        # 3. Refit the best (hop, model) on the capped train rows plus validation.
        #    History is the whole training table plus validation, so this is a new
        #    featurizer and a new session.
        _, greater_is_better = METRICS[self.metric]
        score_col = f"val_{self.metric}"
        ranked = self.results_.dropna(subset=[score_col]).sort_values(
            score_col, ascending=not greater_is_better, kind="stable"
        )
        if ranked.empty:
            raise RuntimeError(f"Every candidate ran out of memory:\n{self.results_}")

        train_val = pd.concat([train_df, val_df], ignore_index=True)
        history_val = pd.concat([full_train, val_df], ignore_index=True)
        self.featurizer_ = None
        self.model_ = None
        for _, row in ranked.iterrows():
            best = {
                "hop": int(row["hop"]),
                "context_size": int(row["context_size"]),
                "model": row["model"],
                score_col: float(row[score_col]),
            }
            logger.info(f"Best: {best}; refitting on train + validation.")
            t0 = time.perf_counter()
            config = self._config_for_depth(best["hop"], max_train_samples=best["context_size"])
            featurizer = RDBFeaturizer(config, self.task_type)
            try:
                features, y, _ = self._features_then_downsample(
                    featurizer, train_val, target_col, rdb, key_mappings,
                    cutoff_time_column, best["context_size"], history=history_val,
                )
                Xt = featurizer.fit_preprocessor(features)
                model = self._fit_model(factories[best["model"]], config, Xt, y)
            except Exception as e:
                if not self._is_out_of_memory(e):
                    featurizer.close()
                    raise
                logger.warning(
                    f"Refit of {best} ran out of memory ({type(e).__name__}: {e}); trying the next best."
                )
                featurizer.close()
                self._free_gpu_memory()
                continue
            self.best_ = best
            self.featurizer_ = featurizer
            self.model_ = model
            self.refit_seconds_ = time.perf_counter() - t0
            break
        if self.model_ is None:
            raise RuntimeError("Every candidate ran out of memory during the refit on train + validation.")
        return self

    def predict(self, X: pd.DataFrame):
        return self.model_.predict(self._transformed(X))

    def predict_proba(self, X: pd.DataFrame):
        return self.model_.predict_proba(self._transformed(X))

    def score(self, df: pd.DataFrame) -> float:
        """``metric`` of the refitted model on ``df`` (which must contain the target column)."""
        X = self._transformed(df.drop(columns=[self.target_col_]))
        predictions = self.model_.predict_proba(X) if self.task_type == "classification" else self.model_.predict(X)
        return self._score(self.model_, df[self.target_col_], np.asarray(predictions))
