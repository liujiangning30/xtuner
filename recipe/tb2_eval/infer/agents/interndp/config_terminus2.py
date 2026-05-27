"""Terminus2 black-box agent config for tb2-eval.

This file is uploaded as the sandbox daemon config by
``recipe.tb2_eval.pipeline_terminus2``.  It keeps the original tb2_eval recipe
layout and swaps only the agent implementation from the white-box
FunctionCallAgent harness to ``lagent.adapters.terminus2.Terminus2Adapter``.
"""

from __future__ import annotations

import os


ROUTED_PROXY_BASE_URL = "http://s-20260104203038-22bhb.ailab-evalservice.pjh-service.org.cn/v1"


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _terminus_model_name() -> str:
    model = os.environ.get("TERMINUS2_MODEL")
    if model:
        return model

    model = os.environ["RL_LLM_MODEL"]
    # LiteLLM sometimes needs a provider prefix for OpenAI-compatible custom
    # endpoints.  Keep it explicit so we do not rewrite model names silently.
    provider = os.environ.get("TERMINUS2_LITELLM_PROVIDER", "").strip("/")
    if provider and not model.startswith(f"{provider}/"):
        return f"{provider}/{model}"
    return model


workspace = os.environ.get("TASK_WORKSPACE", "/app")
base_url = os.environ.get("RL_LLM_BASE_URL", ROUTED_PROXY_BASE_URL)
api_key = os.environ.get("RL_LLM_API_KEY", "sk-admin")

proxy_config = None
if _env_bool("TERMINUS2_USE_PROXY", True):
    proxy_config = dict(
        type="lagent.adapters.proxy.SessionClient",
        real_api_key=api_key,
        real_base_url=base_url,
        session_id=os.environ.get("XTUNER_SESSION_ID"),
        port=_env_int("TERMINUS2_PROXY_PORT", 0),
        http_proxy=os.environ.get("HTTP_PROXY") or os.environ.get("HTTPS_PROXY"),
    )


agent_config = dict(
    type="lagent.adapters.terminus2.Terminus2Adapter",
    model=_terminus_model_name(),
    base_url=base_url,
    api_key=api_key,
    max_episodes=_env_int("TERMINUS2_MAX_EPISODES", 100),
    parser_name=os.environ.get("TERMINUS2_PARSER", "json"),
    temperature=_env_float("TERMINUS2_TEMPERATURE", 0.7),
    timeout=_env_int("TERMINUS2_TIMEOUT", 10800),
    working_dir=workspace,
    terminal_backend=os.environ.get("TERMINUS2_TERMINAL_BACKEND", "local"),
    pane_width=_env_int("TERMINUS2_PANE_WIDTH", 160),
    pane_height=_env_int("TERMINUS2_PANE_HEIGHT", 40),
    kill_session_on_finish=_env_bool("TERMINUS2_KILL_SESSION_ON_FINISH", True),
    logging_dir=os.environ.get("TERMINUS2_LOGGING_DIR") or None,
    proxy=proxy_config,
)


if __name__ == "__main__":
    import asyncio

    from lagent.utils import create_object

    async def main():
        agent = create_object(agent_config)
        res = await agent("list the files in the current directory")
        print(res)

    asyncio.run(main())
