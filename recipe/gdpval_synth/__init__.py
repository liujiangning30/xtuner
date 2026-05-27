"""gdpval-synth recipe for the refactored sandbox RL stack."""

from .local_run.dataset import GdpvalSynthBench
from .pipeline import runner

__all__ = ["GdpvalSynthBench", "runner"]
