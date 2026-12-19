"""Standard pipeline on one 4DBInfer classification task.

HopKeeper plans once at hop 4 and rf2sql executes it. The sweep is hops 2, 3,
and 4, context sizes 100000, 200000, and 300000, and both default models
(tabpfn-v3.5 and kumo-tabular-medium). A higher hop with the same feature
columns as a lower hop is skipped, and a larger context that trains on the
same rows as a smaller context is skipped.

    python examples/rdblearn_4dbinfer_standard_pipeline.py \
        --dataset retailrocket --task cvr --output /tmp/retailrocket_cvr.json
"""
import argparse
import json
import os

import numpy as np
from loguru import logger

from rdblearn import RDBDataset, StandardPipeline
from rdblearn.config import RDBLearnConfig
from rdblearn.constants import RDBLEARN_DEFAULT_CONFIG

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", required=True)
parser.add_argument("--task", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--hops", type=int, nargs="+", default=[2, 3, 4])
parser.add_argument("--context-sizes", type=int, nargs="+", default=[100_000, 200_000, 300_000])
parser.add_argument("--models", nargs="+", default=["tabpfn-v3.5", "kumo-tabular-medium"])
parser.add_argument("--device", default="cuda")
parser.add_argument("--context-sampling-method", choices=["recency", "uniform"], default="recency")
parser.add_argument("--seed", type=int, default=0, help="Seeds uniform context sampling.")
args = parser.parse_args()

logger.enable("rdblearn")
np.random.seed(args.seed)
os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
progress_path = args.output + ".progress.json"

dataset = RDBDataset.from_4dbinfer(args.dataset)
task = dataset.tasks[args.task]
md = task.metadata
task_type = md.task_type or ""
if "classification" in task_type:
    kind = "classification"
elif "regression" in task_type:
    kind = "regression"
else:
    raise SystemExit(f"{args.dataset}/{args.task} has task type {task_type!r}, which this sweep does not run")

text_cfg = RDBLearnConfig(**RDBLEARN_DEFAULT_CONFIG)
print(
    f"task {args.dataset}/{args.task} type={kind} "
    f"train={tuple(task.train_df.shape)} val={tuple(task.val_df.shape)} "
    f"test={tuple(task.test_df.shape)} keys={md.key_mappings} "
    f"one_to_one_text={text_cfg.one_to_one_text} "
    f"flattened_text_embedding={text_cfg.flattened_text_embedding}",
    flush=True,
)

pipeline = StandardPipeline(
    task_type=kind,
    hops=args.hops,
    context_sizes=args.context_sizes,
    models=args.models,
    metric="roc_auc" if kind == "classification" else "mae",
    model_params={"device": args.device},
    progress_path=progress_path,
    context_sampling_method=args.context_sampling_method,
)
pipeline.fit(
    task.train_df, task.val_df, md.target_col,
    rdb=dataset.rdb, key_mappings=md.key_mappings, cutoff_time_column=md.time_col,
)
test_score = None
test_error = None
try:
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
except ImportError:
    pass
try:
    test_score = pipeline.score(task.test_df)
except Exception as exc:
    if "out of memory" not in str(exc).lower() and type(exc).__name__ != "OutOfMemoryError":
        raise
    test_error = f"{type(exc).__name__}: {exc}"
    print(f"Test scoring ran out of memory: {test_error}", flush=True)

print(pipeline.results_.to_string(index=False), flush=True)
print(f"Best: {pipeline.best_}", flush=True)
if test_score is not None:
    print(f"Test {pipeline.metric}: {test_score:.4f}", flush=True)

payload = {
    "dataset": args.dataset,
    "task": args.task,
    "one_to_one_text": text_cfg.one_to_one_text,
    "flattened_text_embedding": text_cfg.flattened_text_embedding,
    "metric": pipeline.metric,
    "feature_seconds": pipeline.dfs_seconds_,
    "refit_seconds": pipeline.refit_seconds_,
    "sweep": pipeline.results_.to_dict(orient="records"),
    "best": pipeline.best_,
    "test_score": test_score,
    "test_error": test_error,
}
with open(args.output, "w") as f:
    json.dump(payload, f, indent=2)
print(f"wrote {args.output}", flush=True)
