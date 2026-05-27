"""Run tb2-eval tasks with the Terminus2 black-box agent pipeline."""

from recipe.tb2_eval.local_run.dataset import TB2EvalBench
from recipe.tb2_eval.pipeline_terminus2 import runner


dataset = TB2EvalBench(
    jsonl_path="/mnt/shared-storage-user/llmit/user/wangziyi/projs/terminalbench2-harbor-p-cluster/tb2_eval_tasks.jsonl",
    pipeline=runner,
)
