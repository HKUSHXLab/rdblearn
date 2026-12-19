"""Relational featurizer: prepared RDB, one fastdfs session, tabular preprocessor.

A session belongs to one prepared database (including its target-history table), not to a
model. Several models can fit on ``compute`` output from the same featurizer.
"""
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import fastdfs
from fastdfs import RDB, DFSConfig
from fastdfs.dfs import DFSSession
from fastdfs.utils.type_utils import safe_convert_to_string
from fastdfs.transform import (
    RDBTransformWrapper, RDBTransformPipeline, HandleDummyTable,
    FeaturizeDatetime, FillMissingPrimaryKey,
    FilterColumn, CanonicalizeTypes, EncodeCategoryColumns,
)
from fastdfs.transform.encode_categorical import encode_series_with_label_encoder
from loguru import logger
from sklearn.preprocessing import LabelEncoder

from .config import RDBLearnConfig
from .constants import TARGET_HISTORY_TABLE_NAME
from .preprocessing import TabularPreprocessor


class RDBFeaturizer:
    _TEXT_EMBEDDING_COMPONENTS = 30

    def __init__(self, config: RDBLearnConfig, task_type: str):
        if task_type not in ("classification", "regression"):
            raise ValueError(f"task_type must be 'classification' or 'regression', got {task_type!r}")
        self.config = config
        self.task_type = task_type
        self.rdb_ = None
        self.preprocessor_ = None
        self.key_mappings_ = None
        self.cutoff_time_column_ = None
        self.history_df_ = None
        self.target_history_fks_ = None
        self.train_cutoff_time_column_ = None
        self.rdb_category_encoders_ = None
        self.task_category_encoders_ = None
        self.dfs_session_ = None
        self._text_forwards_ = []
        self._text_codebooks_ = {}
        self._raw_text_lookup_ = {}
        self.raw_text_columns_ = []
        self._text_embedders_ = {}
        self.text_embedding_columns_ = []
        self._text_embedding_fitted_ = False

    def __getstate__(self):
        # The session holds a DuckDB connection, which cannot be pickled; the next
        # ``compute`` opens a new one on the prepared RDB.
        state = self.__dict__.copy()
        state["dfs_session_"] = None
        return state

    def close(self) -> None:
        if self.dfs_session_ is not None:
            self.dfs_session_.close()
            self.dfs_session_ = None

    def _dfs_config(self) -> DFSConfig:
        return self.config.dfs or DFSConfig()

    def fit_rdb(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        rdb: RDB,
        key_mappings: Dict[str, str],
        cutoff_time_column: Optional[str],
        history: Optional[pd.DataFrame] = None,
    ):
        """Prepare the RDB and return the training rows ready for :meth:`compute`.

        Target history is stored before downsampling. ``history`` is that table
        and can hold rows that are not in ``X``; it already includes the target
        column. ``None`` stores history from ``X`` and ``y``.
        """
        X = X.copy()
        self._ensure_keys_are_strings(X, key_mappings)
        self.key_mappings_ = key_mappings
        self.cutoff_time_column_ = cutoff_time_column
        self.close()

        if self.config.enable_target_augmentation:
            if cutoff_time_column is None:
                logger.debug(
                    "enable_target_augmentation is True but cutoff_time_column is None. "
                    "Skipping augmentation to prevent leakage."
                )
            else:
                if history is None:
                    self.history_df_ = X.copy()
                    target_col = y.name or "_RDBL_target"
                    self.history_df_[target_col] = y.copy()
                else:
                    self.history_df_ = history.copy()
                    self._ensure_keys_are_strings(self.history_df_, key_mappings)
                logger.info(
                    f"Storing target history for augmentation ({len(self.history_df_)} rows)."
                )
                self.train_cutoff_time_column_ = cutoff_time_column
                self.target_history_fks_ = []
                for x_col, rdb_ref in key_mappings.items():
                    if "." in rdb_ref:
                        rdb_table, rdb_col = rdb_ref.split(".", 1)
                        self.target_history_fks_.append((x_col, rdb_table, rdb_col))

        self._text_forwards_ = self._select_one_to_one_text(X, rdb, key_mappings)
        self._text_codebooks_ = {}
        self._text_embedders_ = {}
        self.text_embedding_columns_ = []
        self._text_embedding_fitted_ = False
        self.rdb_ = self._prepare_rdb(rdb)

        if len(X) > self.config.max_train_samples:
            data = X
            target_col = y.name or "_RDBL_target"
            data[target_col] = y
            downsampled = self._downsample(
                data, target_col, self.task_type,
                self.config.max_train_samples, self.config.stratified_sampling,
            )
            X = downsampled.drop(columns=[target_col])
            y = downsampled[target_col]

        if self.config.encode_categorical_as_float:
            self._fit_task_categorical_encoders(X, key_mappings, cutoff_time_column)
            X = self._apply_task_categorical_encoders(X)
        return X, y

    def compute(self, X: pd.DataFrame, rdb: Optional[RDB] = None) -> pd.DataFrame:
        """DFS features for ``X``.

        Calls against the fitted RDB (``rdb is None``) share one :class:`DFSSession`.
        A different ``rdb`` is computed one-shot and does not touch that session.
        """
        config = self._dfs_config()
        if rdb is not None or config.engine != "rf2sql":
            return self._attach_raw_text(fastdfs.compute_dfs_features(
                rdb if rdb is not None else self.rdb_,
                X,
                key_mappings=self.key_mappings_,
                cutoff_time_column=self.cutoff_time_column_,
                config=config,
            ), X)
        if self.dfs_session_ is None:
            self.dfs_session_ = DFSSession(
                self.rdb_, self.key_mappings_, self.cutoff_time_column_, config
            )
        return self._attach_raw_text(self.dfs_session_.compute(X), X)

    def features_for_prediction(
        self,
        X: pd.DataFrame,
        rdb: Optional[RDB],
        compute: Callable[..., pd.DataFrame],
    ) -> pd.DataFrame:
        """DFS features for prediction rows.

        ``compute`` is passed in so a caller can replace the DFS implementation
        (the session by default) without the featurizer knowing about it.
        """
        X = X.copy()
        if self.key_mappings_:
            self._ensure_keys_are_strings(X, self.key_mappings_)
        selected_rdb = None if rdb is None else self._prepare_rdb(rdb)
        if self.config.encode_categorical_as_float:
            X = self._apply_task_categorical_encoders(X)
        logger.info("Computing DFS features...")
        return compute(X, selected_rdb)

    def fit_preprocessor(self, X_dfs: pd.DataFrame) -> pd.DataFrame:
        logger.info("Preprocessing augmented features ...")
        self.preprocessor_ = TabularPreprocessor(
            ag_config=self.config.ag_config,
            temporal_diff_config=self.config.temporal_diff,
            cutoff_time=self.cutoff_time_column_,
        )
        model_frame = self._without_raw_text(X_dfs)
        return self.preprocessor_.fit(model_frame).transform(model_frame)

    def transform(self, X_dfs: pd.DataFrame) -> pd.DataFrame:
        logger.info("Preprocessing augmented features ...")
        return self.preprocessor_.transform(self._without_raw_text(X_dfs))

    def _prepare_rdb(self, rdb: RDB) -> RDB:
        if (
            self.config.enable_target_augmentation
            and self.history_df_ is not None
            and self.target_history_fks_ is not None
            and self.train_cutoff_time_column_ is not None
        ):
            logger.info(f"Augmenting RDB with {TARGET_HISTORY_TABLE_NAME} table.")
            rdb = rdb.add_table(
                dataframe=self.history_df_,
                name=TARGET_HISTORY_TABLE_NAME,
                time_column=self.train_cutoff_time_column_,
                foreign_keys=self.target_history_fks_,
            )
            rdb = rdb.canonicalize_key_types()
            rdb.validate_key_consistency()

        rdb = self._apply_one_to_one_text(rdb)

        logger.info("Preparing RDB with transformation pipeline.")
        steps = [
            HandleDummyTable(),
            FillMissingPrimaryKey(),
            RDBTransformWrapper(FeaturizeDatetime(features=["epochtime"])),
            RDBTransformWrapper(FilterColumn(drop_dtypes=["text"])),
        ]
        encode_transform = None
        if self.config.encode_categorical_as_float:
            encode_transform = EncodeCategoryColumns(encoders=self.rdb_category_encoders_)
            steps.append(RDBTransformWrapper(encode_transform))
        steps.append(RDBTransformWrapper(CanonicalizeTypes()))
        rdb = RDBTransformPipeline(steps)(rdb)
        if encode_transform is not None and self.rdb_category_encoders_ is None:
            self.rdb_category_encoders_ = encode_transform.encoders
        return rdb

    def _select_one_to_one_text(self, X: pd.DataFrame, rdb: RDB, key_mappings: Dict[str, str]) -> List[dict]:
        """Text columns on an entity whose task key has no duplicate values."""
        if self.config.one_to_one_text == "drop":
            return []
        selected = []
        for task_col, ref in key_mappings.items():
            if task_col not in X.columns or "." not in str(ref):
                continue
            keys = X[task_col]
            if keys.duplicated().any():
                continue
            table, pk = str(ref).split(".", 1)
            try:
                schema = rdb.get_table_metadata(table)
            except ValueError:
                continue
            for col in schema.columns:
                dtype = getattr(col.dtype, "value", col.dtype)
                if str(dtype) != "text":
                    continue
                selected.append({
                    "task_col": task_col,
                    "table": table,
                    "pk": pk,
                    "text_col": col.name,
                    "feature_name": self._one_to_one_feature_name(table, task_col, col.name),
                })
        return selected

    def _one_to_one_feature_name(self, table: str, task_col: str, text_col: str) -> str:
        """Column name each planner gives a depth-1 direct copy of this text."""
        planner = self.config.dfs.feature_planner if self.config.dfs is not None else "hopkeeper"
        if planner == "featuretools":
            return f"d1__{table}.{text_col}"
        return f"d1__{table}[{task_col}].{text_col}"

    def _apply_one_to_one_text(self, rdb: RDB) -> RDB:
        """Encode one-to-one text as float codes, or remember the strings for later.

        Encoding happens before ``FilterColumn`` drops every remaining text column,
        so HopKeeper and Featuretools both see an ordinary numeric column. Raw mode
        keeps the strings aside and still lets the filter drop the text.
        """
        forwards = self._text_forwards_
        mode = self.config.one_to_one_text
        if mode == "drop" or not forwards:
            self._raw_text_lookup_ = {}
            self.raw_text_columns_ = []
            return rdb

        by_table: Dict[str, List[dict]] = {}
        for spec in forwards:
            by_table.setdefault(spec["table"], []).append(spec)

        tables = {}
        schemas = {}
        lookups = {}
        for table, specs in by_table.items():
            df = rdb.get_table(table).copy()
            schema = rdb.get_table_metadata(table)
            pk = specs[0]["pk"]
            pk_keys = safe_convert_to_string(df[pk])
            encoded = set()
            for spec in specs:
                col = spec["text_col"]
                if col not in df.columns:
                    continue
                if mode == "raw":
                    lookup = pd.Series(df[col].to_numpy(), index=pk_keys.to_numpy())
                    lookups[spec["feature_name"]] = lookup[~lookup.index.duplicated(keep="first")]
                    continue
                codebook = self._text_codebooks_.setdefault((table, col), {})
                codes = []
                for value in df[col]:
                    if pd.isna(value):
                        codes.append(np.nan)
                        continue
                    key = value if isinstance(value, str) else str(value)
                    if key not in codebook:
                        codebook[key] = len(codebook)
                    codes.append(float(codebook[key]))
                df[col] = codes
                encoded.add(col)
            if encoded:
                columns = []
                for col_schema in schema.columns:
                    if col_schema.name in encoded:
                        columns.append(col_schema.model_copy(update={"dtype": "float"}))
                    else:
                        columns.append(col_schema)
                tables[table] = df
                schemas[table] = schema.model_copy(update={"columns": columns})

        self._raw_text_lookup_ = lookups
        self.raw_text_columns_ = [spec["feature_name"] for spec in forwards] if mode == "raw" else []
        if tables:
            logger.info(
                f"Encoded {sum(len(v) for v in by_table.values())} one-to-one text column(s) as integer codes."
            )
            return rdb.update_tables(tables, schemas)
        if lookups:
            logger.info(f"Keeping {len(lookups)} one-to-one text column(s) for the flattened table.")
        return rdb

    def _attach_raw_text(self, features: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
        if self.config.one_to_one_text != "raw" or not self._text_forwards_:
            return features
        out = features.copy()
        for spec in self._text_forwards_:
            lookup = self._raw_text_lookup_.get(spec["feature_name"])
            if lookup is None or spec["task_col"] not in X.columns:
                continue
            keys = safe_convert_to_string(X[spec["task_col"]])
            out[spec["feature_name"]] = keys.map(lookup).to_numpy()
        return self._embed_flattened_text(out)

    def _embed_flattened_text(self, features: pd.DataFrame) -> pd.DataFrame:
        """Replace raw one-to-one strings with 30 TF-IDF SVD components.

        The encoder is fit on the first feature matrix after ``fit_rdb`` (the
        training rows) and reused for later rows. A narrower n-gram matrix keeps
        fewer live components and pads the rest with zeros, so the width stays 30.
        """
        if self.config.flattened_text_embedding != "tfidf_svd" or not self._text_forwards_:
            return features
        present = [spec for spec in self._text_forwards_ if spec["feature_name"] in features.columns]
        if not present:
            return features
        if not self._text_embedding_fitted_:
            embedded, columns, embedders = self._fit_text_embedding(features, present)
            self._text_embedders_ = embedders
            self.text_embedding_columns_ = columns
            self._text_embedding_fitted_ = True
        else:
            embedded, columns = self._transform_text_embedding(features, present)
        out = features.drop(columns=[spec["feature_name"] for spec in present])
        for name, values in embedded.items():
            out[name] = values
        self.raw_text_columns_ = []
        return out

    def _fit_text_embedding(self, features: pd.DataFrame, specs: List[dict]):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        embedded = {}
        columns = []
        embedders = {}
        for spec in specs:
            texts = self._text_strings(features[spec["feature_name"]])
            vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
            try:
                matrix = vectorizer.fit_transform(texts)
            except ValueError:
                matrix = None
            n_features = 0 if matrix is None else matrix.shape[1]
            n_rows = len(texts)
            svd = None
            dense = np.zeros((n_rows, 0), dtype=np.float64)
            if n_features == 1:
                dense = matrix.toarray()
            elif n_features > 1:
                # Randomized SVD needs fewer components than n-grams, and no more
                # components than training rows.
                k = min(self._TEXT_EMBEDDING_COMPONENTS, n_features - 1, n_rows)
                if k >= 1:
                    svd = TruncatedSVD(n_components=k, random_state=0)
                    dense = svd.fit_transform(matrix)
            block = self._pad_text_components(dense, len(texts))
            names = self._text_component_names(spec["feature_name"])
            for i, name in enumerate(names):
                embedded[name] = block[:, i]
            columns.extend(names)
            embedders[spec["feature_name"]] = (vectorizer, svd)
        logger.info(
            f"Embedded {len(specs)} one-to-one text column(s) as "
            f"{self._TEXT_EMBEDDING_COMPONENTS} TF-IDF SVD components each."
        )
        return embedded, columns, embedders

    def _transform_text_embedding(self, features: pd.DataFrame, specs: List[dict]):
        embedded = {}
        columns = []
        for spec in specs:
            texts = self._text_strings(features[spec["feature_name"]])
            vectorizer, svd = self._text_embedders_[spec["feature_name"]]
            if svd is None and len(getattr(vectorizer, "vocabulary_", {})) <= 1:
                if len(getattr(vectorizer, "vocabulary_", {})) == 1:
                    dense = vectorizer.transform(texts).toarray()
                else:
                    dense = np.zeros((len(texts), 0), dtype=np.float64)
            else:
                matrix = vectorizer.transform(texts)
                dense = matrix.toarray() if svd is None else svd.transform(matrix)
            block = self._pad_text_components(dense, len(texts))
            names = self._text_component_names(spec["feature_name"])
            for i, name in enumerate(names):
                embedded[name] = block[:, i]
            columns.extend(names)
        return embedded, columns

    @staticmethod
    def _text_strings(values: pd.Series) -> List[str]:
        return [("" if pd.isna(value) else str(value)) for value in values]

    @classmethod
    def _pad_text_components(cls, dense: np.ndarray, n_rows: int) -> np.ndarray:
        block = np.zeros((n_rows, cls._TEXT_EMBEDDING_COMPONENTS), dtype=np.float64)
        if dense.size:
            width = min(dense.shape[1], cls._TEXT_EMBEDDING_COMPONENTS)
            block[:, :width] = dense[:, :width]
        return block

    @classmethod
    def _text_component_names(cls, feature_name: str) -> List[str]:
        return [
            f"{feature_name}__tfidf_{i:02d}" for i in range(cls._TEXT_EMBEDDING_COMPONENTS)
        ]

    def _without_raw_text(self, X: pd.DataFrame) -> pd.DataFrame:
        drop = [col for col in self.raw_text_columns_ if col in X.columns]
        if not drop:
            return X
        return X.drop(columns=drop)

    @staticmethod
    def _ensure_keys_are_strings(X: pd.DataFrame, key_mappings: Dict[str, str]) -> None:
        for col in key_mappings.keys():
            if col in X.columns:
                X[col] = safe_convert_to_string(X[col])

    def _task_categorical_columns(
        self,
        X: pd.DataFrame,
        key_mappings: Dict[str, str],
        cutoff_time_column: Optional[str],
    ) -> List[str]:
        exclude = set(key_mappings.keys())
        if cutoff_time_column is not None:
            exclude.add(cutoff_time_column)
        cols: List[str] = []
        for col in X.columns:
            if col in exclude:
                continue
            dtype = X[col].dtype
            if pd.api.types.is_object_dtype(dtype) or pd.api.types.is_categorical_dtype(dtype):
                cols.append(col)
        return cols

    def _fit_task_categorical_encoders(
        self,
        X: pd.DataFrame,
        key_mappings: Dict[str, str],
        cutoff_time_column: Optional[str],
    ) -> None:
        cols = self._task_categorical_columns(X, key_mappings, cutoff_time_column)
        self.task_category_encoders_ = {}
        for col in cols:
            le = LabelEncoder()
            le.fit(X[col].astype(str))
            self.task_category_encoders_[col] = le
            logger.debug(f"Task categorical encoder fitted for {col} ({len(le.classes_)} classes)")

    def _apply_task_categorical_encoders(self, X: pd.DataFrame) -> pd.DataFrame:
        encoders = self.task_category_encoders_
        if not encoders:
            return X
        out = X.copy()
        for col, le in encoders.items():
            if col not in out.columns:
                continue
            out[col] = encode_series_with_label_encoder(out[col], le)
        return out

    @staticmethod
    def _downsample(
        data: pd.DataFrame,
        target_column: str,
        task_type: str,
        max_samples: int,
        stratified_sampling: bool = False,
    ) -> pd.DataFrame:
        if len(data) <= max_samples:
            return data

        logger.info(f"Downsampling training set from {len(data)} to {max_samples} samples.")
        X = data.drop(columns=[target_column])
        y = data[target_column].values

        if task_type == "regression":
            idx = np.random.choice(len(X), max_samples, replace=False)
            return data.iloc[idx].reset_index(drop=True)

        if not stratified_sampling:
            unique_labels = np.unique(y)
            selected_indices = []
            for label in unique_labels:
                class_indices = np.where(y == label)[0]
                if len(class_indices) > 0:
                    selected_indices.append(np.random.choice(class_indices, 1)[0])
            remaining_samples = max_samples - len(selected_indices)
            if remaining_samples > 0:
                mask = np.ones(len(X), dtype=bool)
                mask[selected_indices] = False
                eligible_indices = np.where(mask)[0]
                if len(eligible_indices) > 0:
                    additional = np.random.choice(
                        eligible_indices, min(remaining_samples, len(eligible_indices)), replace=False
                    )
                    selected_indices.extend(additional)
            np.random.shuffle(selected_indices)
            return data.iloc[np.array(selected_indices)].reset_index(drop=True)

        unique_labels = np.unique(y)
        n_classes = len(unique_labels)
        samples_per_class = max(1, max_samples // n_classes)
        balanced_indices = []
        remaining_indices = []
        for label in unique_labels:
            class_indices = np.where(y == label)[0]
            if len(class_indices) == 0:
                continue
            if len(class_indices) <= samples_per_class:
                balanced_indices.extend(class_indices)
            else:
                sampled = np.random.choice(class_indices, samples_per_class, replace=False)
                balanced_indices.extend(sampled)
                mask = np.ones(len(class_indices), dtype=bool)
                mask[np.isin(class_indices, sampled)] = False
                remaining_indices.extend(class_indices[mask])
        samples_needed = max_samples - len(balanced_indices)
        if samples_needed > 0 and len(remaining_indices) > 0:
            balanced_indices.extend(np.random.choice(
                remaining_indices, min(samples_needed, len(remaining_indices)), replace=False
            ))
        np.random.shuffle(balanced_indices)
        return data.iloc[np.array(balanced_indices[:max_samples])].reset_index(drop=True)
