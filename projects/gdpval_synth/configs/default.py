"""Run gdpval-synth tasks with the default agent pipeline."""

from gdpval_synth.dataset import GdpvalSynth
from gdpval_synth.pipeline import gdpval_synth_pipeline

dataset = GdpvalSynth(
    tasks_root="/mnt/shared-storage-user/llmit1/user/liujiangning/data/s2_preview_delivery/exp_agent_rl/gdpval_synth_v2",
    pipeline=gdpval_synth_pipeline(),
)
