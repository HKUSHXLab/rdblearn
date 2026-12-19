"""Standard RDBLearn pipeline on a RelBench task.

HopKeeper plans once at the deepest hop and rf2sql executes it. The sweep is
hop x context size x foundation model on validation, then a refit of the best
triple on train + validation, then the test score.

    python examples/rdblearn_standard_pipeline.py --dataset rel-trial --task study-outcome
"""
import argparse
import json

import numpy as np
from loguru import logger

from rdblearn import RDBDataset, StandardPipeline

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="rel-trial")
parser.add_argument("--task", default="study-outcome")
parser.add_argument("--hops", type=int, nargs="+", default=[2, 3, 4])
parser.add_argument("--context-sizes", type=int, nargs="+", default=[100_000, 200_000, 300_000])
parser.add_argument("--models", nargs="+", default=["tabpfn-v3.5", "kumo-tabular-medium"])
parser.add_argument("--device", default="cuda")
parser.add_argument("--context-sampling-method", choices=["recency", "uniform"], default="recency")
parser.add_argument("--seed", type=int, default=0, help="Seeds uniform context sampling.")
parser.add_argument("--output", default=None, help="Optional JSON file for the results.")
args = parser.parse_args()

logger.enable("rdblearn")
np.random.seed(args.seed)

dataset = RDBDataset.from_relbench(args.dataset, for_task=args.task)
task = dataset.tasks[args.task]
md = task.metadata
task_type = "regression" if "regression" in (md.task_type or "") else "classification"

pipeline = StandardPipeline(
    task_type=task_type,
    hops=args.hops,
    context_sizes=args.context_sizes,
    models=args.models,
    metric="roc_auc" if task_type == "classification" else "mae",
    model_params={"device": args.device},
    context_sampling_method=args.context_sampling_method,
)
pipeline.fit(
    task.train_df, task.val_df, md.target_col,
    rdb=dataset.rdb, key_mappings=md.key_mappings, cutoff_time_column=md.time_col,
)
test_score = pipeline.score(task.test_df)

print(pipeline.results_.to_string(index=False))
print(f"Best: {pipeline.best_}")
print(f"Test {pipeline.metric} (refit on train + val): {test_score:.4f}")

if args.output:
    with open(args.output, "w") as f:
        json.dump({
            "dataset": args.dataset, "task": args.task, "metric": pipeline.metric,
            "dfs_seconds": pipeline.dfs_seconds_, "refit_seconds": pipeline.refit_seconds_,
            "sweep": pipeline.results_.to_dict(orient="records"),
            "best": pipeline.best_, "test_score": test_score,
        }, f, indent=2)
