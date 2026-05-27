"""Run gdpval-synth tasks with the default sandbox pipeline."""

from recipe.gdpval_synth.local_run.dataset import GdpvalSynthBench
from recipe.gdpval_synth.pipeline import runner


tasks_root = "/mnt/shared-storage-user/llmit1/user/liujiangning/data/s2_preview_delivery/exp_agent_rl/gdpval_synth_v2"

dataset = GdpvalSynthBench(
    jsonl_path="/mnt/shared-storage-user/llmit1/user/liujiangning/data/s2_preview_delivery/exp_agent_rl/gdpval_rl_tasks.jsonl",
    tasks_root=tasks_root,
    pipeline=runner,
)
