"""tb2-eval pipeline variant that uses the Terminus2 black-box agent.

The base tb2_eval pipeline stays unchanged.  This module deep-copies its
runner and only swaps the chosen agent config/install script.
"""

from __future__ import annotations

import os
from copy import deepcopy
from typing import Any

from xtuner.v1.rl.agent_loop.sandbox_agent_loop import AgentSpec, PickAgent, RunAgentInstallDeps

from .pipeline import runner as _base_runner


TERMINUS2_AGENT = dict(
    type=AgentSpec,
    name="interndp",
    config="config_terminus2.py",
    install="install-deps_terminus2.sh",
    tools=None,
    weight=1.0,
)

_DAEMON_ENV_KEYS = (
    "RL_LLM_MODEL",
    "RL_LLM_BASE_URL",
    "RL_LLM_API_KEY",
    "XTUNER_SESSION_ID",
    "TERMINUS2_MODEL",
    "TERMINUS2_LITELLM_PROVIDER",
    "TERMINUS2_USE_PROXY",
    "TERMINUS2_PROXY_PORT",
    "TERMINUS2_MAX_EPISODES",
    "TERMINUS2_TIMEOUT",
    "TERMINUS2_PARSER",
    "TERMINUS2_TEMPERATURE",
    "TERMINUS2_TERMINAL_BACKEND",
    "TERMINUS2_PANE_WIDTH",
    "TERMINUS2_PANE_HEIGHT",
    "TERMINUS2_KILL_SESSION_ON_FINISH",
    "TERMINUS2_LOGGING_DIR",
    "TERMINAL_BENCH_SRC_DIR",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
)


def _is_hook(hook: dict[str, Any], hook_cls: type) -> bool:
    hook_type = hook.get("type")
    return hook_type is hook_cls or getattr(hook_type, "__name__", None) == hook_cls.__name__


def _patch_pick_agent(runner_cfg: dict[str, Any]) -> None:
    for hook in runner_cfg["infer"].get("pre", []):
        if isinstance(hook, dict) and _is_hook(hook, PickAgent):
            hook["agents"] = [TERMINUS2_AGENT]
            return
    raise RuntimeError("PickAgent hook not found in tb2_eval pipeline")


def _patch_daemon_env(runner_cfg: dict[str, Any]) -> None:
    env_updates = {key: os.environ[key] for key in _DAEMON_ENV_KEYS if key in os.environ}
    if not env_updates:
        return
    for entry in runner_cfg["infer"].get("entries", []):
        if isinstance(entry, dict) and entry.get("name") == "start_agent_daemon":
            entry.setdefault("env", {}).update(env_updates)
            return


def _patch_sandbox_env(runner_cfg: dict[str, Any]) -> None:
    env_updates = {key: os.environ[key] for key in _DAEMON_ENV_KEYS if key in os.environ}
    if not env_updates:
        return
    for spec in runner_cfg.get("pool", {}).get("specs", {}).values():
        if isinstance(spec, dict):
            spec.setdefault("env_vars", {}).update(env_updates)


def _patch_install_timeout(runner_cfg: dict[str, Any]) -> None:
    timeout = int(os.environ.get("TERMINUS2_INSTALL_TIMEOUT", 1200))
    for hook in runner_cfg["infer"].get("pre", []):
        if isinstance(hook, dict) and _is_hook(hook, RunAgentInstallDeps):
            hook["timeout"] = timeout
            return


runner = deepcopy(_base_runner)
_patch_pick_agent(runner)
_patch_sandbox_env(runner)
_patch_daemon_env(runner)
_patch_install_timeout(runner)
