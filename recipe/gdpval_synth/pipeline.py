"""gdpval-synth sandbox rollout pipeline for the refactored RL stack."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from lagent.serving.sandbox.providers.gateway import GatewayProvider
from lagent.utils import create_object

from xtuner.v1.rl.agent_loop.sandbox_agent_loop import (
    AgentSpec,
    DetachedShellEntry,
    EntryCapture,
    EntryDiagnostics,
    EntryFailurePolicy,
    EntryMonitor,
    EntryProcessHealthCheck,
    ExecHook,
    InstallLagent,
    Judger,
    JudgerValidator,
    ParseJudgerStdout,
    PickAgent,
    ReadFileHook,
    ReturnCodeFileCompletion,
    Runner,
    RunAgentInstallDeps,
    SandboxHealthCheck,
    SandboxPool,
    SandboxSpec,
    SandboxStage,
    ShellEntry,
    UploadAgentConfigSource,
    UploadChosenAgent,
    UploadHook,
)
from xtuner.v1.rl.agent_loop.sandbox_agent_loop.sandbox import Hook, upload_tar_and_extract
from xtuner.v1.rl.agent_loop.sandbox_agent_loop.schemas import AgentRolloutItem, StageRecord


HERE = Path(__file__).resolve().parent
SETUP_DIR = HERE / "infer" / "setup"
AGENT_TEMPLATES = HERE / "infer" / "agents"
JUDGERS = HERE / "judgers"


PATHS = SimpleNamespace(
    setup_dir="/tmp/infer/setup",
    judger_dir="/tmp/judgers/combined_judger",
    agent_config="/tmp/agent_config.py",
    agent_sock="/tmp/lagent_agent.sock",
    agent_daemon_log="/tmp/agent_daemon.log",
    agent_daemon_pid="/tmp/agent_daemon.pid",
    agent_response="/tmp/agent_response.txt",
    message="/tmp/message.json",
    verifier="/tmp/verifier",
)

SHARED_LAGENT_PYTHON = os.getenv(
    "LAGENT_PYTHON",
    "/mnt/llm-ai-infra/miniconda3/envs/train/bin/python",
)
LAGENT_PYTHONPATH = "{workspace}:/tmp:${{PYTHONPATH:-}}"


def _lagent_cmd(workspace: str, command: str) -> str:
    return f'PYTHONPATH="{LAGENT_PYTHONPATH.format(workspace=workspace)}" "{SHARED_LAGENT_PYTHON}" {command}'


def _start_agent_daemon_cmd(workspace: str) -> str:
    return _lagent_cmd(
        workspace,
        (
            f"-m lagent.serving.sandbox.client_cli start-agent-daemon "
            f"--mode agent --config {PATHS.agent_config} --sock {PATHS.agent_sock} "
            f"--pid-file {PATHS.agent_daemon_pid} --log {PATHS.agent_daemon_log} --truncate-log"
        ),
    )


def _wait_agent_daemon_cmd(workspace: str) -> str:
    return _lagent_cmd(
        workspace,
        (
            f"-m lagent.serving.sandbox.client_cli wait-ready "
            f"--sock {PATHS.agent_sock} --pid-file {PATHS.agent_daemon_pid} "
            f"--log {PATHS.agent_daemon_log} --timeout 60"
        ),
    )


def _agent_chat_cmd(workspace: str) -> str:
    return _lagent_cmd(
        workspace,
        (
            f"-m lagent.serving.sandbox.client_cli chat "
            f'--sock {PATHS.agent_sock} --instruction-file "{workspace}/instruction.md" '
            f"--response-out {PATHS.agent_response} --log {PATHS.agent_daemon_log}"
        ),
    )


def _agent_get_messages_cmd(workspace: str) -> str:
    return _lagent_cmd(
        workspace,
        (
            f"-m lagent.serving.sandbox.client_cli get-messages "
            f"--sock {PATHS.agent_sock} --message-out {PATHS.message} "
            f"--log {PATHS.agent_daemon_log}"
        ),
    )


def _stop_agent_daemon_cmd(workspace: str) -> str:
    return _lagent_cmd(
        workspace,
        (
            f"-m lagent.serving.sandbox.client_cli shutdown "
            f"--sock {PATHS.agent_sock} --pid-file {PATHS.agent_daemon_pid} "
            f"--log {PATHS.agent_daemon_log}"
        ),
    )


def entry_failure(*, include_entry_output: bool = False) -> dict[str, Any]:
    files = [dict(path=PATHS.agent_daemon_log, key="daemon_log", optional=True)]
    if include_entry_output:
        files.extend(
            [
                dict(entry_file="stdout", key="entry_stdout", optional=True),
                dict(entry_file="stderr", key="entry_stderr", optional=True),
            ]
        )
    return dict(
        type=EntryFailurePolicy,
        diagnostics=dict(type=EntryDiagnostics, files=files),
        diagnostic_error_policy="preserve_entry_error",
    )


def agent_env(workspace: str) -> dict[str, str]:
    return {
        "TASK_WORKSPACE": workspace,
        "WORKSPACE": workspace,
        "GDPVAL_WORKSPACE": workspace,
        "RL_LLM_MODEL": os.environ.get("RL_LLM_MODEL", "agentic_rl_qwen35a3b_service"),
        "RL_LLM_BASE_URL": os.environ.get(
            "RL_LLM_BASE_URL",
            "http://s-20260104203038-22bhb.ailab-evalservice.pjh-service.org.cn/v1",
        ),
        "RL_LLM_API_KEY": os.environ.get("RL_LLM_API_KEY", "sk-admin"),
    }


DEFAULT_AGENTS: list[dict[str, Any]] = [
    dict(
        type=AgentSpec,
        name="internclaw",
        config="config.py",
        install="install-deps.sh",
        tools="tools",
        weight=1.0,
    )
]

DEFAULT_SANDBOX = dict(
    type=SandboxSpec,
    image=os.getenv("GDPVAL_SANDBOX_IMAGE", "ubuntu2404-v3"),
    ttl_seconds=11700,
    key=os.getenv("SANDBOX_PROVIDER_KEY"),
    workspace_path="/task_dir/home/workspace",
)
DEFAULT_PROVIDER = {
    "type": GatewayProvider,
    "gateway_url": os.getenv("SANDBOX_GATEWAY_URL", "http://env-gateway.ailab.ailab.ai"),
}


class UploadPythonTestHook(Hook):
    """Upload hidden python_test scripts for validate-only execution."""

    name = "upload_python_test"

    def __init__(self, *, workspace: str) -> None:
        self.workspace = workspace

    async def __call__(self, client: Any, item: AgentRolloutItem, record: StageRecord) -> None:
        if item.task_root is None:
            raise ValueError("AgentRolloutItem.task_root is required by UploadPythonTestHook")

        task_root = Path(item.task_root)
        python_test_dir = task_root / "environment" / "data" / "python_test"

        if not python_test_dir.is_dir():
            rubric_path = task_root / "rubric.json"
            if not rubric_path.exists():
                return
            rubric = json.loads(rubric_path.read_text(encoding="utf-8"))
            for criterion in rubric.get("criteria", []):
                prefix = criterion.get("python_test_path_prefix", "")
                if prefix:
                    python_test_dir = Path(prefix) / "python_test"
                    break
            else:
                return

        if not python_test_dir.is_dir():
            return

        files = {
            f"{self.workspace}/python_test/{path.name}": path
            for path in python_test_dir.iterdir()
            if path.is_file() and path.suffix == ".py"
        }
        if files:
            await upload_tar_and_extract(client, files, "/")


def _judger_env(name: str, root: str, workspace: str) -> dict[str, str]:
    return {
        "JUDGER_NAME": name,
        "TASK_WORKSPACE": workspace,
        "TASK_JUDGER_DIR": root,
        "RUBRIC_PATH": f"{workspace}/rubric.json",
        "DELIVERABLE_SPEC_PATH": f"{workspace}/deliverable_spec.json",
        "JUDGE_MODEL_BASE_URL": os.environ.get(
            "JUDGE_MODEL_BASE_URL",
            "http://s-20260104203038-22bhb.ailab-evalservice.pjh-service.org.cn/v1",
        ),
        "JUDGE_MODEL_API_KEY": os.environ.get("JUDGE_MODEL_API_KEY", "sk-admin"),
        "JUDGE_MODEL_NAME": os.environ.get("JUDGE_MODEL_NAME", "agentic_rl_qwen35a3b_service"),
    }


def _rule_judger(workspace: str) -> dict[str, Any]:
    root = f"{PATHS.verifier}/rule_judger"
    return dict(
        type=Judger,
        name="rule_judger",
        weight=1.0,
        stage=dict(
            type=SandboxStage,
            sandbox="main",
            pre=[
                dict(
                    type=UploadHook,
                    mappings=[
                        dict(base=str(JUDGERS / "combined_judger"), source="rule_judge*", target=f"{root}/"),
                    ],
                ),
                dict(
                    type=UploadHook,
                    mappings=[
                        dict(source="rubric.json", target=f"{workspace}/"),
                        dict(source="deliverable_spec.json", target=f"{workspace}/"),
                    ],
                ),
            ],
            entries=[
                dict(
                    type=ShellEntry,
                    name="run_rule_judger",
                    cmd=f"bash {root}/rule_judge_wrap.sh",
                    env=_judger_env("rule_judger", root, workspace),
                    timeout=1000,
                )
            ],
            post=[dict(type=ParseJudgerStdout, judger_name="rule_judger")],
        ),
    )


def _extractor_judger(workspace: str) -> dict[str, Any]:
    root = f"{PATHS.verifier}/extractor_judger"
    return dict(
        type=Judger,
        name="extractor_judger",
        weight=1.0,
        stage=dict(
            type=SandboxStage,
            sandbox="main",
            pre=[
                dict(
                    type=UploadHook,
                    mappings=[
                        dict(base=str(JUDGERS / "combined_judger"), source="extractor_judge*", target=f"{root}/"),
                        dict(
                            base=str(JUDGERS / "combined_judger"),
                            source="simple_judge.py",
                            target=f"{root}/simple_judge.py",
                        ),
                        dict(
                            base=str(JUDGERS / "combined_judger"),
                            source="rule_judge.py",
                            target=f"{root}/rule_judge.py",
                        ),
                    ],
                ),
                dict(type=UploadPythonTestHook, workspace=workspace),
                dict(
                    type=UploadHook,
                    mappings=[
                        dict(source="rubric.json", target=f"{workspace}/"),
                        dict(source="deliverable_spec.json", target=f"{workspace}/"),
                    ],
                ),
            ],
            entries=[
                dict(
                    type=ShellEntry,
                    name="run_extractor_judger",
                    cmd=f"bash {root}/extractor_judge_wrap.sh",
                    env=_judger_env("extractor_judger", root, workspace),
                    timeout=1800,
                )
            ],
            post=[dict(type=ParseJudgerStdout, judger_name="extractor_judger")],
        ),
    )


def _combined_judger(workspace: str) -> dict[str, Any]:
    root = f"{PATHS.verifier}/combined_judger"
    return dict(
        type=Judger,
        name="combined_judger",
        weight=1.0,
        stage=dict(
            type=SandboxStage,
            sandbox="main",
            pre=[
                dict(
                    type=UploadHook,
                    mappings=[
                        dict(base=str(JUDGERS / "combined_judger"), source="combined_judge*", target=f"{root}/"),
                        dict(base=str(JUDGERS / "combined_judger"), source="rule_judge*", target=f"{root}/"),
                        dict(base=str(JUDGERS / "combined_judger"), source="extractor_judge*", target=f"{root}/"),
                        dict(
                            base=str(JUDGERS / "combined_judger"),
                            source="simple_judge.py",
                            target=f"{root}/simple_judge.py",
                        ),
                    ],
                ),
                dict(type=UploadPythonTestHook, workspace=workspace),
                dict(
                    type=UploadHook,
                    mappings=[
                        dict(source="rubric.json", target=f"{workspace}/"),
                        dict(source="deliverable_spec.json", target=f"{workspace}/"),
                    ],
                ),
            ],
            entries=[
                dict(
                    type=ShellEntry,
                    name="run_combined_judger",
                    cmd=f"bash {root}/combined_judge_wrap.sh",
                    env=_judger_env("combined_judger", root, workspace),
                    timeout=1800,
                )
            ],
            post=[
                dict(type=ParseJudgerStdout, judger_name="combined_judger"),
                dict(
                    type=ReadFileHook,
                    path=f"{workspace}/_judger_logs/combined_judger.stdout.log",
                    key="combined_judger_stdout",
                    optional=True,
                ),
                dict(
                    type=ReadFileHook,
                    path=f"{workspace}/_judger_logs/combined_judger.stderr.log",
                    key="combined_judger_stderr",
                    optional=True,
                ),
            ],
        ),
    )


def _workspace_of(sandbox: SandboxSpec | dict[str, Any]) -> str:
    if isinstance(sandbox, dict):
        return str(sandbox.get("workspace_path", "/task_dir/home/workspace"))
    return sandbox.workspace_path


def _runner_config(
    *,
    sandbox: SandboxSpec | dict[str, Any] = DEFAULT_SANDBOX,
    agents: list[AgentSpec | dict[str, Any]] = DEFAULT_AGENTS,
    provider: dict[str, Any] = DEFAULT_PROVIDER,
) -> dict[str, Any]:
    workspace = _workspace_of(sandbox)
    env = agent_env(workspace)

    return dict(
        type=Runner,
        pool=dict(
            type=SandboxPool,
            provider=provider,
            specs={"main": sandbox},
        ),
        infer=dict(
            type=SandboxStage,
            sandbox="main",
            pre=[
                dict(type=ExecHook, cmd=f"mkdir -p {workspace}"),
                dict(
                    type=UploadHook,
                    mappings=[
                        dict(
                            base=str(SETUP_DIR),
                            source="*",
                            target=PATHS.setup_dir + "/",
                            flatten=True,
                        ),
                    ],
                ),
                dict(
                    type=InstallLagent,
                    lagent_src_dir=os.getenv(
                        "LAGENT_SRC_DIR",
                        "/mnt/shared-storage-user/llmit/user/liukuikun/workspace/lagent",
                    ),
                ),
                dict(type=PickAgent, agents=agents, template_root=str(AGENT_TEMPLATES)),
                dict(
                    type=UploadHook,
                    mappings=[
                        dict(
                            source="**/*",
                            target=f"{workspace}/",
                            exclude=[
                                "metadata.json",
                                "deliverable_files/**",
                                "rubric.json",
                                "deliverable_spec.json",
                                "environment/data/python_test/**",
                            ],
                        ),
                    ],
                ),
                dict(
                    type=ExecHook,
                    cmd=f"bash {PATHS.setup_dir}/pre_entry.sh",
                    env={"TASK_WORKSPACE": workspace},
                    timeout=300,
                ),
                dict(type=UploadChosenAgent, target_dir=f"{workspace}/agent/"),
                dict(type=UploadAgentConfigSource, dst=PATHS.agent_config),
                dict(type=RunAgentInstallDeps, workspace=workspace),
            ],
            entries=[
                dict(
                    type=ShellEntry,
                    name="start_agent_daemon",
                    cmd=_start_agent_daemon_cmd(workspace),
                    timeout=60,
                    env=env,
                    failure=entry_failure(),
                ),
                dict(
                    type=ShellEntry,
                    name="wait_agent_daemon",
                    cmd=_wait_agent_daemon_cmd(workspace),
                    timeout=90,
                    env=env,
                    failure=entry_failure(),
                ),
                dict(
                    type=DetachedShellEntry,
                    name="agent_chat",
                    cmd=_agent_chat_cmd(workspace),
                    env=env,
                    capture=dict(type=EntryCapture, root="/tmp", prefix="xt_entry"),
                    monitor=dict(
                        type=EntryMonitor,
                        timeout=7200,
                        probes=[
                            dict(type=ReturnCodeFileCompletion, interval_sec=2.0),
                            dict(type=SandboxHealthCheck, interval_sec=10.0, probe_timeout_sec=10.0, fail_after=3),
                            dict(type=EntryProcessHealthCheck, interval_sec=10.0, probe_timeout_sec=10.0, fail_after=2),
                        ],
                    ),
                    failure=entry_failure(include_entry_output=True),
                ),
                dict(
                    type=ShellEntry,
                    name="agent_get_messages",
                    cmd=_agent_get_messages_cmd(workspace),
                    timeout=300,
                    env=env,
                    failure=entry_failure(),
                ),
                dict(
                    type=ShellEntry,
                    name="stop_agent_daemon",
                    cmd=_stop_agent_daemon_cmd(workspace) + " || true",
                    timeout=30,
                    env=env,
                ),
            ],
            post=[
                dict(type=ReadFileHook, path=PATHS.message, key="message"),
                dict(type=ReadFileHook, path=PATHS.agent_response, key="agent_response", optional=True),
            ],
        ),
        validate=dict(
            type=JudgerValidator,
            judgers=[_combined_judger(workspace)],
            aggregator="weighted_sum",
        ),
    )


runner = _runner_config()


def gdpval_synth_pipeline(
    *,
    sandbox: SandboxSpec | dict[str, Any] = DEFAULT_SANDBOX,
    agents: list[AgentSpec | dict[str, Any]] = DEFAULT_AGENTS,
    provider: dict[str, Any] = DEFAULT_PROVIDER,
) -> Runner:
    """Build a concrete Runner for local/manual execution."""
    return create_object(_runner_config(sandbox=sandbox, agents=agents, provider=provider))
