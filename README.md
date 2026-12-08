# RDBLearn 🚀

> Relational Database Learning with Foundation Models.

📈 Latest benchmark results (**RDBLearn v1.1**) are reported in [*Parameter-Free Encoders Remain Viable for RDB Foundation Models*](https://arxiv.org/abs/2607.05476).

---

## Table of Contents

- [Introduction](#introduction)
- [Installation](#installation)
- [Usage](#usage)
- [Core API Reference](#core-api-reference)
- [Papers & Configurations](#papers--configurations)
- [License](#license)

---

<a id="introduction"></a>

## Introduction 🎯

**RDBLearn** is a framework designed to apply single-table foundation models to multi-table relational database tasks. It automates the process of flattening relational data into a single feature-rich table using Deep Feature Synthesis (DFS) and then leverages powerful single-table estimators (like TabPFN) for prediction.

### Core Components

* 🔧 **FastDFS** - Efficient Deep Feature Synthesis for automated multi-table flattening.
* 🤖 **RDBLearn Estimators** - Scikit-learn compatible `RDBLearnClassifier` and `RDBLearnRegressor` that integrate DFS and single-table models.
* ⚡ **Foundation Models** - Seamless integration with TabPFN and other foundation models for single table prediction tasks (see [Supported TFMs](#supported-tfms)).
* 🏁 **Standard Pipeline** - `StandardPipeline` runs one DFS, selects the DFS depth and foundation model on validation, refits on train + validation and reports test performance.

---

<a id="installation"></a>

## Installation ⚙️


Requires **Python 3.11 or 3.12**.

```bash
pip install rdblearn
```

This installs `fastdfs` and other PyPI dependencies. For **flash-attn** (CUDA / LimiX-style GPU workloads), install separately — PyPI packages cannot declare direct URL dependencies:

```bash
pip install -r requirements-gpu.txt
```

Or install from source:

```bash
git clone https://github.com/HKUSHXLab/rdblearn.git
cd rdblearn
git checkout v0.1.2
pip install -e .
# optional GPU wheel:
pip install -r requirements-gpu.txt
```

---

<a id="usage"></a>

## Usage 🚀

### Basic Example (RelBench rel-avito)

RDBLearn includes two features enabled by default that improve prediction quality:

- **Target History Augmentation** (`enable_target_augmentation`): Injects the full training data (`X` and `y`) as a history table into the RDB before downsampling, allowing DFS to derive entity-level aggregate features from historical target values (e.g., mean past CTR per ad). Temporal cutoffs are respected to prevent data leakage. Requires `cutoff_time_column` to be provided.
- **Temporal Difference Features** (`temporal_diff`): Converts absolute epoch-time columns produced by DFS into relative temporal differences from the cutoff time (i.e., `cutoff_time - epochtime`), so the model sees how recently events occurred rather than raw timestamps.

```python
from rdblearn.datasets import RDBDataset
from rdblearn.estimator import RDBLearnRegressor
from tabpfn import TabPFNRegressor

# 1. Load RelBench dataset and task
dataset = RDBDataset.from_relbench("rel-avito")
task = dataset.tasks["ad-ctr"]

# 2. Initialize the estimator with a base model (e.g., TabPFN)
#    Both enable_target_augmentation and temporal_diff are enabled by default.
reg = RDBLearnRegressor(
    base_estimator=TabPFNRegressor(device="cpu"), # or "cuda"
    config={
        "dfs": {"max_depth": 2},
        "enable_target_augmentation": True,
        "temporal_diff": {"enabled": True},
        "max_train_samples": 1000
    }
)

# 3. Fit on relational data
X_train = task.train_df.drop(columns=[task.metadata.target_col])
y_train = task.train_df[task.metadata.target_col]

reg.fit(
    X=X_train,
    y=y_train,
    rdb=dataset.rdb,
    key_mappings=task.metadata.key_mappings,
    cutoff_time_column=task.metadata.time_col
)

# 4. Predict
X_test = task.test_df.drop(columns=[task.metadata.target_col])
predictions = reg.predict(X=X_test)
```

See `examples/` for more detailed usage.

### Standard Pipeline

`StandardPipeline` picks the DFS depth (hop) and the foundation model on validation, then refits on train + validation:

1. One DFS at depth `max(hops)` on train and validation, with target augmentation and temporal differences on.
2. Optional **hub** (peer completion) and **period** (multi-period SQL) extras are appended after DFS and kept for every hop.
3. Every (hop, model) pair is scored on validation. A hop-`h` candidate uses exactly the columns a DFS with `max_depth=h` would produce, taken from the single deep DFS (extras stay).
4. The best pair is refit on train + validation. The refit keeps its own featurizer and fastdfs session (`pipeline.featurizer_`), because the target history now includes validation, and the chosen foundation model (`pipeline.model_`).

```python
from rdblearn import RDBDataset, StandardPipeline

dataset = RDBDataset.from_relbench("rel-trial", for_task="study-outcome")
task = dataset.tasks["study-outcome"]
md = task.metadata

pipeline = StandardPipeline(
    task_type="classification",
    hops=(2, 3, 4),
    models=("tabpfn-v3.5",),
    hub=True,
    period=True,
    task_id="relbench::rel-trial::study-outcome",
    text_encoder="tfidf",
    context_strategy="hard_pool",
    recency_window=800_000,
)
pipeline.fit(
    task.train_df, task.val_df, md.target_col,
    dataset.rdb, md.key_mappings, md.time_col,
    task_id="relbench::rel-trial::study-outcome",
)
print(pipeline.results_)              # validation score per (hop, model)
print(pipeline.score(task.test_df))   # test score of the refit model
```

#### RelBench v1 recipe

Default profile for RelBench entity tasks (flags mirror the kwargs):

```bash
python examples/rdblearn_standard_pipeline.py \
  --dataset rel-f1 --task driver-dnf \
  --hub --period --text-encoder tfidf \
  --context-strategy hard_pool --recency-window 800000
```

| Knob | Default | Effect |
|------|---------|--------|
| `--hub` / `--no-hub` | on | Post-DFS hub completion (`MEAN` over peer paths; cap 256) |
| `--period` / `--no-period` | on | Multi-period activity SQL when a RelBench `task_id` has a rule |
| `--text-encoder tfidf\|none` | `tfidf` | Attach anchor free-text; TabPFN `TRANSFORM_TEXT` (no custom TF-IDF) |
| `--context-strategy hard_pool\|random\|none` | `hard_pool` | Recency pool of size `M=recency_window`; bag `K=M/4`, 8 estimators |
| `--hurdle auto\|none` | `auto` | Regression only: `AutoHurdleRegressor` with `zero_threshold=0.05` |

See `examples/rdblearn_standard_pipeline.py`.

---

<a id="core-api-reference"></a>

## Core API Reference

### `RDBDataset`
The central class for managing relational data and task-specific tables.

- **`from_relbench(dataset_name: str) -> RDBDataset`**: Load a dataset from the RelBench benchmark.
- **`from_hf_salt(for_task: Optional[str] = None) -> RDBDataset`**: Load Hugging Face [SALT](https://huggingface.co/datasets/sap-ai-research/SALT) with eight classification tasks. All task label columns are stripped from the shared RDB so DFS cannot leak labels across tasks; labels remain in each task's `train_df` / `test_df`.
- **`from_4dbinfer(dataset_name: str) -> RDBDataset`**: Load a dataset from the 4DBInfer benchmark.
- **`save(path: str)`**: Save the RDB and all associated tasks to disk.
- **`load(path: str) -> RDBDataset`**: Load a previously saved dataset from disk.

### `RDBLearnClassifier` / `RDBLearnRegressor`
Scikit-learn compatible estimators for relational learning.

- **`__init__(base_estimator, config: Optional[dict] = None)`**:
    - `base_estimator`: A single-table estimator (e.g., `TabPFNClassifier`, `AutoGluonClassifier`).
    - `config`: Optional dictionary to override default DFS or sampling settings. Key options:
        - `dfs`: DFS configuration (e.g., `{"max_depth": 2}`).
        - `max_train_samples` (int, default 10000): Maximum training samples before downsampling.
        - `stratified_sampling` (bool, default False): Use stratified sampling for classification tasks.
        - `enable_target_augmentation` (bool, default True): Augment the RDB with the full training target history table, enabling DFS to derive entity-level target aggregate features (e.g., entity mean). Requires `cutoff_time_column` to be set during `fit`.
        - `temporal_diff` (dict or TemporalDiffConfig, default `{"enabled": True}`): Convert DFS-generated epoch-time columns into temporal difference features relative to the cutoff time. Supports `enabled` (bool) and `exclude_columns` (list of column names to skip).
        - `predict_batch_size` (int, default 5000): Batch size for prediction.
        - `regression_output_type` (str or None, default `"median"`): Point prediction requested from regressors that predict a distribution (TabPFN, TabICL, Kumo-Tabular), passed as `output_type` to any base estimator whose `predict` takes it. `None` keeps the estimator's own default (the mean for TabPFN and TabICL). LimiX and TabFM predict a single value per row, so this does not apply to them.
- **`fit(X, y, rdb, key_mappings, cutoff_time_column=None, **kwargs)`**:
    - `X`: Training features (DataFrame).
    - `y`: Training labels (Series).
    - `rdb`: The relational database context (`fastdfs.RDB`).
    - `key_mappings`: Dictionary mapping columns in `X` to `table.primary_key` in the RDB.
    - `cutoff_time_column`: Optional column name in `X` representing the time of the observation.
- **`predict(X, rdb=None, **kwargs)`**:
    - `X`: Test features.
    - `rdb`: Optional RDB context (uses the one from `fit` if not provided).
- **`predict_proba(X, rdb=None, **kwargs)`**: (Classifier only) Predict class probabilities.

**Multiclass:** When a task has more classes than the base estimator supports, `RDBLearnClassifier` automatically uses **base-10-hierarchical** inference: the label space is decomposed into decimal digit heads (each head has at most 10 classes), then digit probabilities are fused into a full `(n_samples, C)` matrix. The cap is read from the estimator: TabPFN reports its checkpoint's limit (10 for v2.5, 160 for v3.5), TabICL and Kumo-Tabular handle any number of classes, an estimator can declare `rdblearn_max_classes` (`None` for unlimited), and anything else is assumed to take 10.

**DFS sessions:** `fit` opens a fastdfs `DFSSession` on the prepared RDB, so later `predict` / `predict_proba` calls without a new `rdb` reuse its feature plan and DuckDB tables instead of rebuilding them.

### `StandardPipeline`
DFS-depth × foundation-model selection on validation, then refit on train + validation.

- **`__init__(task_type, hops=(2, 3, 4), models=("tabpfn-v3.5",), metric=None, config=None, model_params=None, hub=False, period=False, task_id=None, text_encoder=None, context_strategy=None, recency_window=800_000, hurdle=None, hurdle_zero_threshold=0.05, seed=0)`**:
    - `task_type`: `"classification"` or `"regression"`.
    - `hops`: DFS depths to sweep. DFS runs once at `max(hops)`.
    - `models`: names from the `StandardPipeline` column of [Supported TFMs](#supported-tfms), or a dict of name → zero-argument estimator factory.
    - `metric`: one of `roc_auc`, `accuracy`, `log_loss` (classification) or `mae`, `rmse`, `r2` (regression). Defaults to `roc_auc` / `mae`.
    - `config`: base `RDBLearnConfig`. Target augmentation and temporal differences are always on, and `dfs.max_depth` is set by the pipeline.
    - `model_params`: keyword overrides passed to every named model factory (e.g. `{"device": "cuda"}`).
    - `regression_output_type`: `"median"` or `"mean"` point prediction for regressors; `None` keeps `config.regression_output_type` (`"median"`). The median suits `mae`; prefer `"mean"` when selecting on `rmse` or `r2`.
    - `hub` / `period`: append hub completion and/or multi-period SQL features after DFS (extras kept for every hop).
    - `task_id`: RelBench id `relbench::{dataset}::{task}` for period rule lookup.
    - `text_encoder`: `None` or `"tfidf"` (attach anchor text; enable TabPFN `TRANSFORM_TEXT`).
    - `context_strategy`: `None` / `"random"` / `"hard_pool"`; with `hard_pool`, `recency_window` is pool size M (`K=M/4`, 8 estimators).
    - `hurdle`: `None` or `"auto"` (regression only; uses `tabpfn_extensions` AutoHurdle).
- **`fit(train_df, val_df, target_col, rdb, key_mappings, cutoff_time_column=None, task_id=None)`**: runs the sweep and the refit. One fastdfs session serves every hop and model in the sweep. The refit opens a second session, because its target history includes validation. Sets `results_` (validation score per hop and model), `best_` (the selected pair), `featurizer_` (the refit relational database and session) and `model_` (the refit foundation model). A candidate that runs out of memory gets a NaN score and an `error` entry in `results_`; if the refit of the best pair runs out of memory, the next best pair is refit instead.
- **`predict(df)`**, **`predict_proba(df)`**, **`score(df)`**: run rows through `featurizer_` and then `model_`. `score` returns the pipeline metric on `df`.

<a id="supported-tfms"></a>

### Supported TFMs
Tabular foundation models with ready-made constructors in `rdblearn.utils`. Any scikit-learn compatible estimator can also be passed as `base_estimator`.

| Model | Constructor (`rdblearn.utils`) | `StandardPipeline` name | Classes | Regression output | Install |
| --- | --- | --- | --- | --- | --- |
| [TabPFN](https://github.com/PriorLabs/TabPFN) v2, v2.5, v2.6, v3, v3.5, v3.5-fast | `make_tabpfn_classifier(version="v3.5")` / `make_tabpfn_regressor` | `tabpfn-v3.5`, `tabpfn-v3.5-fast` | 10 (v2.x), 160 (v3.5) | median (default) or mean | included |
| [Kumo-Tabular](https://huggingface.co/nvidia/Kumo-Tabular) small / medium / large | `KumoTabularWrapperClassifier(size="medium")` / `KumoTabularWrapperRegressor` | `kumo-tabular-small`, `kumo-tabular-medium`, `kumo-tabular-large` | any | median (default) or mean | separate (`structured-data-models`) |
| [TabICL](https://github.com/soda-inria/tabicl) v2 | `make_tabicl_classifier()` / `make_tabicl_regressor` | `tabicl-v2` | any | median (default) or mean | separate (`tabicl`) |
| [LimiX](https://github.com/limix-ldm/LimiX) | `LimiXWrapperClassifier(predictor)` / `LimiXWrapperRegressor` | — | 10 | single value | separate ([example](examples/rdblearn_limix_example.py)) |
| [TabFM 1.0.0](https://huggingface.co/google/tabfm-1.0.0-pytorch) | `TabFMWrapperClassifier()` / `TabFMWrapperRegressor` | — | 10 | single value | separate ([example](examples/rdblearn_tabfm_example.py)) |

TabPFN, Kumo-Tabular and TabICL are built with RDBLearn's defaults (`TABPFN_DEFAULT_CONFIG`, `TABICL_DEFAULT_CONFIG`, 8 estimators). TabPFN uses `fit_mode="fit_preprocessors"`, so one `predict` encodes the training rows and the test rows together. TabICL keeps its KV cache on. Keyword arguments override these defaults. When a task has more classes than a model supports, `RDBLearnClassifier` falls back to base-10-hierarchical inference.

### `TaskMetadata`
Data structure containing task-specific information.
- `key_mappings`: Dict[str, str]
- `target_col`: str
- `time_col`: Optional[str]
- `task_type`: Optional[str]
- `evaluation_metric`: Optional[str]

---

<a id="papers--configurations"></a>

## Papers & Configurations 📚

The continual development of RDBLearn has contributed to the following papers. Experiment configurations used in each paper are documented in **[docs/PAPER_CONFIGS.md](docs/PAPER_CONFIGS.md)**.

| Paper | Venue | Configs |
| --- | --- | --- |
| [No Need to Train Your RDB Foundation Model](https://arxiv.org/abs/2602.13697) | ICML 2026 | [PAPER_CONFIGS.md §1](docs/PAPER_CONFIGS.md#1-icml-2026--no-need-to-train-your-rdb-foundation-model) |
| [RDBLearn: Simple In-Context Prediction Over Relational Databases](https://arxiv.org/abs/2602.18495) | arXiv | [PAPER_CONFIGS.md §2](docs/PAPER_CONFIGS.md#2-package-paper--rdblearn-simple-in-context-prediction-over-relational-databases) |
| [Parameter-Free Encoders Remain Viable for RDB Foundation Models](https://arxiv.org/abs/2607.05476) | 2nd ICML Workshop on Foundation Models for Structured Data, 2026 | [PAPER_CONFIGS.md §3](docs/PAPER_CONFIGS.md#3-icml-workshop-2026--parameter-free-encoders-remain-viable-for-rdb-foundation-models) |

### BibTeX

```bibtex
@inproceedings{xu2026no,
title={No Need to Train Your {RDB} Foundation Model},
author={Linjie Xu and Yanlin Zhang and Quan Gan and Minjie Wang and David Wipf},
booktitle={Forty-third International Conference on Machine Learning},
year={2026},
url={https://openreview.net/forum?id=hrtEiSftwk}
}

@misc{zhang2026rdblearn,
  title         = {{RDBLearn}: Simple In-Context Prediction Over Relational Databases},
  author        = {Zhang, Yanlin and Xu, Linjie and Gan, Quan and Wipf, David and Wang, Minjie},
  year          = {2026},
  eprint        = {2602.18495},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DB},
  url           = {https://arxiv.org/abs/2602.18495}
}

@inproceedings{xu2026parameterfree,
title={Parameter-Free Encoders Remain Viable for {RDB} Foundation Models},
author={Linjie Xu and David Wipf},
booktitle={2nd ICML Workshop on Foundation Models for Structured Data},
year={2026},
url={https://openreview.net/forum?id=wRWaegFYMx}
}
```

---

<a id="license"></a>

## License 📜

This project is licensed under the Apache 2.0 [License](LICENSE).
