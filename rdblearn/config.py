from pydantic import BaseModel, Field
from typing import Literal, Optional, Union, Dict, Any, List
from dataclasses import dataclass, field
from fastdfs import DFSConfig


class TemporalDiffConfig(BaseModel):
    """Configuration for temporal difference feature generation."""
    enabled: bool = True
    # Columns to explicitly exclude from transformation
    exclude_columns: List[str] = Field(default_factory=list)


class RDBLearnConfig(BaseModel):
    """
    Configuration for RDBLearnEstimator.
    """
    # DFS Configuration (passed to fastdfs)
    # If None, defaults to HopKeeper planning and the rf2sql executor.
    # See RDBLEARN_DEFAULT_CONFIG in constants.py.
    dfs: Optional[DFSConfig] = None
    
    # Preprocessing Configuration (passed to AutoGluon feature generator)
    # If None, defaults to: {"enable_datetime_features": True, "enable_raw_text_features": False, ...}
    ag_config: Optional[Dict[str, Any]] = None
    
    # Sampling Configuration
    max_train_samples: int = 10000
    stratified_sampling: bool = False  # Ignored for RDBLearnRegressor
    
    # Target History Augmentation
    enable_target_augmentation: bool = False
    
    # Prediction Configuration
    predict_batch_size: int = 5000

    # Point prediction requested from regressors that predict a distribution (TabPFN,
    # TabICL, Kumo-Tabular): passed as `output_type` to base estimators whose `predict`
    # takes that argument. None keeps each estimator's own default.
    regression_output_type: Optional[str] = "median"

    # Temporal Difference Configuration (post-DFS transformation)
    temporal_diff: Optional[TemporalDiffConfig] = TemporalDiffConfig()

    # Label-encode schema category columns (and object/category task columns) to float before DFS.
    encode_categorical_as_float: bool = False

    # One-to-one text is a text column on the entity a unique task key points at.
    # ``raw`` puts the original strings on the flattened table after planning.
    # ``integer`` label-encodes that text and exposes the codes as a numeric direct feature.
    # ``drop`` removes every text column before planning.
    # One-to-many text is dropped in every mode.
    one_to_one_text: Literal["drop", "integer", "raw"] = "raw"

    # How raw one-to-one strings are handed to the foundation model.
    # ``tfidf_svd`` replaces each string column with 30 floats: character n-gram
    # TF-IDF reduced by truncated SVD, so TabPFN and Kumo both see numbers.
    # ``none`` leaves the strings on the flattened table and out of the model matrix.
    # Integer codes are already floats and are not embedded again.
    flattened_text_embedding: Literal["none", "tfidf_svd"] = "tfidf_svd"

    class Config:
        arbitrary_types_allowed = True
