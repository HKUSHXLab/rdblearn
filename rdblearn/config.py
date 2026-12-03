from pydantic import BaseModel, Field
from typing import Optional, Union, Dict, Any, List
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
    # If None, defaults to: {"max_depth": 2, "agg_primitives": ["max", "min", "mean", "std", "count", "mode"], "engine": "dfs2sql"}
    dfs: Optional[DFSConfig] = None
    
    # Preprocessing Configuration (passed to AutoGluon feature generator)
    # If None, defaults to: {"enable_datetime_features": True, "enable_raw_text_features": False, ...}
    ag_config: Optional[Dict[str, Any]] = None
    
    # Sampling Configuration
    max_train_samples: int = 10000
    stratified_sampling: bool = False  # Ignored for RDBLearnRegressor
    
    # Target History Augmentation
    enable_target_augmentation: bool = False
    
    # Prediction Configuration. None scores the whole frame in one call.
    predict_batch_size: Optional[int] = 5000

    # Point prediction requested from regressors that predict a distribution (TabPFN,
    # TabICL, Kumo-Tabular): passed as `output_type` to base estimators whose `predict`
    # takes that argument. None keeps each estimator's own default.
    regression_output_type: Optional[str] = "median"

    # Temporal Difference Configuration (post-DFS transformation)
    temporal_diff: Optional[TemporalDiffConfig] = TemporalDiffConfig()

    # Label-encode schema category columns (and object/category task columns) to float before DFS.
    encode_categorical_as_float: bool = False

    # Skip the integer label encoder and AutoGluon so object and category columns
    # reach TabPFN with their original dtypes. The RelBench v1 recipe turns this on.
    raw_dtypes: bool = False

    class Config:
        arbitrary_types_allowed = True
