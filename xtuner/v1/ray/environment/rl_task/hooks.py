"""Specialized hooks — agent setup, instruction rendering, output/judger
plumbing.

Each class here is a :class:`sandbox.Hook` subclass with a clear purpose
you can infer from its name.  Primitive hooks (Upload/Exec/Download) cover
the common case; specialized hooks encapsulate logic that's awkward to
express as a plain lambda (e.g. running agent config exec on host).

Context dict keys this module reads/writes::

    ctx["task_root"]        : Path  (set by Runner)
    ctx["data"]             : TaskData  (set by Runner)
    ctx["workspace"]        : str  (set by Runner from stage.sandbox.workspace_path)
    ctx["uid"]              : dict  (set by Runner)
    ctx["runtime"]          : dict  (lagent_src_dir, llm_base_url, llm_api_key)
    ctx["chosen_agent"]     : AgentSpec  (set by PickAgent)
    ctx["judger_result"]    : JudgerResult  (set by ParseJudgerStdout)
    ctx["result"]           : StageResult  (set by SandboxStage after entry)
"""

from __future__ import annotations

import asyncio
import base64
import gzip
import json
import os
import tarfile
from io import BytesIO
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from xtuner.v1.ray.environment.rl_task import bundle
from xtuner.v1.ray.environment.rl_task.sandbox import (
    Hook,
    StageResult,
    exec_in,
    http_upload,
    tar_dir,
    upload_tar_and_extract,
    walk_files,
)
from xtuner.v1.ray.environment.rl_task.schemas import AgentSpec, CriterionScore, JudgerResult
from xtuner.v1.utils import get_logger


# ─────────────────────────────────────────────────────────────────
# Agent selection
# ─────────────────────────────────────────────────────────────────


class PickAgent(Hook):
    """Weighted-pick one agent from ``agents``; record it in ``ctx``.

    Selection is deterministic on ``ctx["uid"]["root_id"]`` so the same
    rollout always picks the same agent.  Also stores ``template_root`` in
    ``ctx["agent_template_root"]`` so downstream hooks
    (:class:`UploadChosenAgent`, :class:`UploadAgentConfigSource`,
    :class:`RunAgentInstallDeps`) know where the agent's files live on
    the host.
    """

    name = "pick_agent"

    def __init__(self, agents: list[AgentSpec], *, template_root: str):
        if not agents:
            raise ValueError("PickAgent.agents is empty")
        self.agents = agents
        self.template_root = Path(template_root)

    async def __call__(self, client: Any, ctx: dict[str, Any]) -> None:
        group_id = (ctx.get("uid") or {}).get("root_id", 0)
        weights = [max(a.weight, 0.0) for a in self.agents]
        total = sum(weights)
        if total <= 0:
            chosen = self.agents[group_id % len(self.agents)]
        else:
            target = (group_id * 2654435761 % 2**32) / 2**32 * total
            running = 0.0
            chosen = self.agents[-1]
            for agent, w in zip(self.agents, weights):
                running += w
                if target < running:
                    chosen = agent
                    break
        ctx["chosen_agent"] = chosen
        ctx["agent_template_root"] = self.template_root


# ─────────────────────────────────────────────────────────────────
# Lagent runtime (library + python wrapper + minimal inits)
# ─────────────────────────────────────────────────────────────────


_LAGENT_PY_PATH = "/tmp/lagent-py"
_LAGENT_PY_WRAPPER = """#!/bin/bash
PYTHONPATH="${TASK_WORKSPACE:-/workspace}:/tmp:${PYTHONPATH:-}" \
exec /mnt/llm-ai-infra/miniconda3/envs/train/bin/python "$@"
"""

# Minimal __init__ replacements so vendored lagent doesn't eager-import
# optional deps (pandas, etc.) that sandbox images may lack.
_MINIMAL_ACTIONS_INIT = (
    "from .action_executor import ActionExecutor, AsyncActionExecutor\n"
    "from .base_action import AsyncActionMixin, BaseAction, tool_api\n"
    "from .builtin_actions import FinishAction, InvalidAction, NoAction\n"
    "from .parser import BaseParser, JsonParser, TupleParser\n"
)
_MINIMAL_HOOKS_INIT = "from .hook import Hook, RemovableHandle\n"


class InstallLagent(Hook):
    """Ship the lagent library + a python wrapper into the sandbox.

    Reads ``ctx["runtime"]["lagent_src_dir"]`` — if set, uploads the local
    ``lagent/`` tree to ``/tmp/lagent/`` and replaces the eager-import
    ``__init__.py`` files with minimal ones.  Always writes the
    ``/tmp/lagent-py`` bash wrapper.
    """

    name = "install_lagent"

    async def __call__(self, client: Any, ctx: dict[str, Any]) -> None:
        lagent_src = (ctx.get("runtime") or {}).get("lagent_src_dir")
        if lagent_src is not None:
            blob = await asyncio.to_thread(
                tar_dir,
                Path(lagent_src) / "lagent",
                "lagent",
            )
            await http_upload(
                client,
                "/tmp/_lagent.tar.gz",
                base64.b64encode(blob).decode(),
            )
            await exec_in(
                client,
                "cd /tmp && tar xzf /tmp/_lagent.tar.gz && rm /tmp/_lagent.tar.gz",
            )
            await http_upload(
                client,
                "/tmp/lagent/actions/__init__.py",
                base64.b64encode(_MINIMAL_ACTIONS_INIT.encode()).decode(),
            )
            await http_upload(
                client,
                "/tmp/lagent/hooks/__init__.py",
                base64.b64encode(_MINIMAL_HOOKS_INIT.encode()).decode(),
            )
        await http_upload(
            client,
            _LAGENT_PY_PATH,
            base64.b64encode(_LAGENT_PY_WRAPPER.encode()).decode(),
        )
        await exec_in(client, f"chmod +x {_LAGENT_PY_PATH}")


# ─────────────────────────────────────────────────────────────────
# Instruction render: bench-specific string rewrites, in place
# ─────────────────────────────────────────────────────────────────


class RenderInstruction(Hook):
    """Rewrite the instruction file + upload the rendered version.

    Works via a /tmp scratch file and an UploadHook.  Two substitution
    passes:
      1. ``rewrites`` (bench-supplied literal map, with ``$TASK_WORKSPACE``
         in values pre-resolved to the absolute path).
      2. ``{{KEY}}`` → the corresponding env var (from
         ``ctx["env_vars_for_instruction"]``, if set).

    Writes the rendered path back into ``ctx["instruction_rendered_path"]``
    so a following :class:`UploadHook` can ship it.
    """

    name = "render_instruction"

    def __init__(self, rewrites: dict[str, str] | None = None):
        self.rewrites = dict(rewrites or {})

    async def __call__(self, client: Any, ctx: dict[str, Any]) -> None:
        data = ctx["data"]
        workspace = ctx["workspace"]
        task_root = ctx["task_root"]

        src = task_root / data.instruction
        if not src.exists():
            return

        text = src.read_text(encoding="utf-8")
        resolved = {
            needle: bundle.rewrite_text(repl, {"$TASK_WORKSPACE": workspace}) for needle, repl in self.rewrites.items()
        }
        text = bundle.rewrite_text(text, resolved)
        env_for_placeholders = ctx.get("env_vars_for_instruction", {})
        text = bundle.rewrite_text(
            text,
            {"{{" + k + "}}": v for k, v in env_for_placeholders.items()},
        )

        tmp = Path("/tmp") / f".rendered_{src.name}"
        tmp.write_text(text, encoding="utf-8")
        # Upload the rendered file over the mirror-version.
        sandbox_path = f"{workspace}/{data.instruction}"
        await upload_tar_and_extract(client, {sandbox_path: tmp}, "/")


# ─────────────────────────────────────────────────────────────────
# Agent config: upload config.py source (daemon execs it in-sandbox)
# ─────────────────────────────────────────────────────────────────


class UploadAgentConfigSource(Hook):
    """Upload the chosen agent's ``config.py`` source file to ``dst``.

    The lagent daemon exec's this file in the sandbox to build the agent
    dict — so ``os.environ`` lookups inside ``config.py`` resolve against
    the sandbox's own env (populated by :class:`BenchEnv`), not the host's.

    Agent template lives at ``ctx["agent_template_root"] / chosen.name /``
    (populated by :class:`PickAgent`).
    """

    name = "upload_agent_config_source"

    def __init__(self, dst: str = "/tmp/agent_config.py"):
        self.dst = dst

    async def __call__(self, client: Any, ctx: dict[str, Any]) -> None:
        chosen: AgentSpec = ctx["chosen_agent"]
        template_root: Path = ctx["agent_template_root"]
        cfg_path = template_root / chosen.name / chosen.config
        if not cfg_path.is_file():
            raise FileNotFoundError(f"agent config {cfg_path!r} not found")
        await upload_tar_and_extract(client, {self.dst: cfg_path}, "/")


# ─────────────────────────────────────────────────────────────────
# Upload the chosen agent's template tree
# ─────────────────────────────────────────────────────────────────


class UploadChosenAgent(Hook):
    """Ship the chosen agent's template dir into the workspace.

    Reads ``ctx["agent_template_root"]`` and ``ctx["chosen_agent"]`` (both
    set by :class:`PickAgent`); uploads the chosen subtree under
    ``target_dir/<agent_name>/``.
    """

    name = "upload_chosen_agent"

    def __init__(self, *, target_dir: str):
        self.target_dir = target_dir.rstrip("/")

    async def __call__(self, client: Any, ctx: dict[str, Any]) -> None:
        chosen: AgentSpec = ctx["chosen_agent"]
        template_root: Path = ctx["agent_template_root"]
        src = template_root / chosen.name
        if not src.is_dir():
            raise FileNotFoundError(f"agent template {src!r} not found for chosen agent {chosen.name!r}")
        files: dict[str, Path] = {}
        for f in walk_files(src):
            rel = f.relative_to(src).as_posix()
            files[f"{self.target_dir}/{chosen.name}/{rel}"] = f
        await upload_tar_and_extract(client, files, "/")


class RunAgentInstallDeps(Hook):
    """Run the chosen agent's ``install-deps.sh`` if it has one.

    Looks for ``<workspace>/agent/<name>/install-deps.sh`` after the agent
    template has been uploaded.  No-op if the file doesn't exist in the
    chosen agent's template.
    """

    name = "run_agent_install_deps"

    def __init__(self, *, workspace: str, timeout: int = 600):
        self.workspace = workspace
        self.timeout = timeout

    async def __call__(self, client: Any, ctx: dict[str, Any]) -> None:
        chosen: AgentSpec = ctx["chosen_agent"]
        script = f"{self.workspace}/agent/{chosen.name}/install-deps.sh"
        await exec_in(
            client,
            f'[ -f "{script}" ] && bash "{script}" || true',
            timeout_sec=self.timeout,
            raise_on_error=True,
        )


# ─────────────────────────────────────────────────────────────────
# Env-var builder (replaces lambda env= on SandboxStage)
# ─────────────────────────────────────────────────────────────────


class BenchEnv:
    """Callable that produces the infer stage's env vars from ctx.

    Exports only what wrappers + agent config actually read — no
    speculative vars.  ``extras`` lets a bench-specific pipeline inject
    additional literal vars (e.g. upstream-convention aliases like
    ``WORKSPACE``, ``CLAW_WORKSPACE``) without subclassing.

    Also stores the map in ``ctx["env_vars_for_instruction"]`` so
    :class:`RenderInstruction` can substitute ``{{KEY}}`` placeholders.

    Pass an instance to ``SandboxStage(env=BenchEnv(...))``.
    """

    def __init__(self, *, workspace: str, extras: dict[str, str] | None = None):
        self.workspace = workspace
        self.extras = dict(extras or {})

    def __call__(self, ctx: dict[str, Any]) -> dict[str, str]:
        data = ctx["data"]
        runtime = ctx.get("runtime") or {}
        env = {
            "TASK_WORKSPACE": self.workspace,
            "TASK_INSTRUCTION": f"{self.workspace}/{data.instruction}",
        }
        for env_key, runtime_key in (
            ("RL_LLM_MODEL", "llm_model"),
            ("RL_LLM_BASE_URL", "llm_base_url"),
            ("RL_LLM_API_KEY", "llm_api_key"),
        ):
            val = runtime.get(runtime_key)
            if val:
                env[env_key] = val
        env.update(self.extras)
        ctx["env_vars_for_instruction"] = env
        return env


# ─────────────────────────────────────────────────────────────────
# Daemon log retrieval (post-hook)
# ─────────────────────────────────────────────────────────────────


class DumpDaemonLogOnFailure(Hook):
    """Post-hook: pull ``/tmp/agent_daemon.log`` and log its tail on failure.

    Two triggers:
      - Stage's entry returned non-zero (``rc != 0``) — usual sandbox error.
      - Silent-pass: ``rc == 0`` but the pulled ``message_key`` contents show
        the last ``policy_agent.messages`` entry lacks ``raw_content_ids``
        (LLM call somehow produced no token ids — typically an exception
        swallowed by the agent layer).  Disable by passing ``message_key=None``.

    Always stores the full daemon log at ``ctx["pulled"][key]`` for
    downstream consumers regardless of whether we log.
    """

    name = "dump_daemon_log_on_failure"

    def __init__(
        self,
        path: str = "/tmp/agent_daemon.log",
        *,
        tail_lines: int = 500,
        key: str = "daemon_log",
        message_key: str | None = "message",
    ):
        self.path = path
        self.tail_lines = tail_lines
        self.key = key
        self.message_key = message_key

    async def __call__(self, client: Any, ctx: dict[str, Any]) -> None:
        try:
            blob = await client.download_file(self.path)
        except Exception as exc:
            get_logger().warning(f"could not download daemon log at {self.path}: {exc}")
            return
        text = blob.decode(errors="replace")
        ctx.setdefault("pulled", {})[self.key] = text

        result = ctx.get("result")
        rc = getattr(result, "return_code", 0) if result else 0

        should_dump = rc != 0
        reason = f"rc={rc}"
        if not should_dump and self.message_key:
            raw = (ctx.get("pulled") or {}).get(self.message_key) or ""
            try:
                msgs = json.loads(raw).get("policy_agent.messages", []) if raw else []
            except Exception:
                msgs = []
            last = msgs[-1] if msgs else {}
            required = ("raw_content", "raw_content_ids", "raw_content_logprobs")
            missing = [k for k in required if not last.get(k)]
            if missing:
                should_dump = True
                reason = f"silent-pass (last message missing {missing})"

        if should_dump:
            lines = text.splitlines()
            tail = "\n".join(lines[-self.tail_lines :]) if len(lines) > self.tail_lines else text
            get_logger().error(f"daemon log tail [{reason}] ({self.path}):\n{tail}")


# ─────────────────────────────────────────────────────────────────
# Judger result parsing
# ─────────────────────────────────────────────────────────────────


class ParseJudgerStdout(Hook):
    """Turn the stage's stdout into a :class:`JudgerResult` at
    ``ctx['judger_result']``.

    Accepts the two payload shapes the wrappers can emit:
      - JudgerResult-shaped dict (has ``total`` key).
      - ``{"total_score": ..., <criterion>: <number>, …}`` (legacy shape).
    """

    name = "parse_judger_stdout"

    def __init__(self, judger_name: str):
        self.judger_name = judger_name

    async def __call__(self, client: Any, ctx: dict[str, Any]) -> None:
        ctx["judger_result"] = _parse_stage_stdout(self.judger_name, ctx["result"])


# ─────────────────────────────────────────────────────────────────
# Artifact persistence (opt-in via XTUNER_DUMP_DIR env var)
# ─────────────────────────────────────────────────────────────────


class PersistPulledHook(Hook):
    """Post-hook: persist ``ctx["pulled"]`` to local disk.

    Pairs with :class:`sandbox.DownloadHook` / :class:`ReadFileHook` which
    populate ``ctx["pulled"]``; this hook walks those entries and writes them
    to ``<root>/<task_id>/<subdir>/<basename>`` (files) or extracts them
    (directory entries, per ``ctx["pulled_kinds"]``).

    Root directory resolution (first non-empty wins):
      1. explicit ``root=`` constructor arg
      2. ``ctx["runtime"]["dump_dir"]``
      3. ``XTUNER_DUMP_DIR`` environment variable

    When none resolve, the hook is a no-op — safe to leave in the default
    pipeline.  Does **not** clear ``ctx["pulled"]`` so downstream consumers
    (e.g. ``_mark_completed`` reading ``infer.pulled["message"]``) still see
    the data.  The stage's :class:`StageResult.pulled` is refreshed after
    all post-hooks run, so dumping here is always safe.

    Init args:
        subdir (str): Sub-path under ``<root>/<task_id>/`` — separates
            per-stage dumps (``"infer"``, ``"validate"``, ...).
        keys (list[str] | None): If set, only persist these keys from
            ``ctx["pulled"]`` — useful when multiple stages share the dict
            and you want stage-scoped dumps.  ``None`` means "persist all".
        root (str | Path | None): Override the root dir (skips env / ctx
            lookup).  Mostly for tests.
    """

    name = "persist_pulled"

    def __init__(
        self,
        *,
        subdir: str,
        keys: list[str] | None = None,
        root: str | Path | None = None,
    ) -> None:
        self.subdir = subdir
        self.keys = list(keys) if keys is not None else None
        self._root_override = Path(root) if root is not None else None

    async def __call__(self, client: Any, ctx: dict[str, Any]) -> None:
        root = self._resolve_root(ctx)
        if root is None:
            return

        pulled: dict[str, Any] = ctx.get("pulled") or {}
        kinds: dict[str, str] = ctx.get("pulled_kinds") or {}
        if not pulled:
            return

        tid = ctx["data"].id
        out = root / tid / self.subdir
        out.mkdir(parents=True, exist_ok=True)

        selected = self.keys if self.keys is not None else list(pulled.keys())
        for remote_path in selected:
            if remote_path not in pulled:
                continue
            blob = pulled[remote_path]
            kind = kinds.get(remote_path, "file")
            name = Path(remote_path).name or remote_path.replace("/", "_")
            dest = out / name
            if kind == "dir":
                await asyncio.to_thread(_extract_tar_dir, blob, dest, remote_path, tid)
            else:
                payload = blob if isinstance(blob, (bytes, bytearray)) else str(blob).encode("utf-8")
                dest.write_bytes(payload)
                get_logger().info(f"[{tid}] dumped file {remote_path} -> {dest}")

    def _resolve_root(self, ctx: dict[str, Any]) -> Path | None:
        if self._root_override is not None:
            return self._root_override
        runtime_root = (ctx.get("runtime") or {}).get("dump_dir")
        if runtime_root:
            return Path(runtime_root)
        env_root = os.environ.get("XTUNER_DUMP_DIR")
        if env_root:
            return Path(env_root)
        return None


def _extract_tar_dir(blob: bytes, dest: Path, remote_path: str, tid: str) -> None:
    """Extract a gzipped tar (falling back to plain tar) into ``dest``.

    Last-resort: if both decode paths fail, save the raw bytes to
    ``<dest>.tar.gz`` so the artifact is not lost.
    """
    dest.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(fileobj=BytesIO(gzip.decompress(blob))) as tf:
            tf.extractall(dest)
    except Exception:
        try:
            with tarfile.open(fileobj=BytesIO(blob)) as tf:
                tf.extractall(dest)
        except Exception as exc:
            raw = dest.with_suffix(".tar.gz")
            raw.write_bytes(blob)
            get_logger().warning(
                f"[{tid}] could not extract {remote_path}, saved raw to {raw}: {exc}"
            )
            return
    get_logger().info(f"[{tid}] dumped dir {remote_path} -> {dest}")


class PersistJudgerStdoutHook(Hook):
    """Post-hook: dump the judger stage's ``stdout`` / ``stderr`` /
    ``return_code`` to local disk.

    Pairs with :class:`ParseJudgerStdout` — ``ParseJudgerStdout`` only
    parses the JSON payload from stdout into ``ctx["judger_result"]``;
    when parsing fails (judger crashed, JSON malformed, dependency
    install errored, etc.) the raw output is the only signal a human
    has.  This hook persists it whether the stage succeeded or not.

    Reads from ``ctx["result"]`` (set by ``SandboxStage`` after the
    entry runs) — purely client-side, so it survives even when the
    sandbox dies before companion ``DownloadHook``s could pull artifact
    files.

    Output layout (mirrors :class:`PersistPulledHook`)::

        <root>/<task_id>/<subdir>/
            <judger>.stdout.log
            <judger>.stderr.log
            <judger>.rc.log

    Root resolution uses the same precedence as :class:`PersistPulledHook`
    (constructor ``root=`` arg → ``ctx["runtime"]["dump_dir"]`` →
    ``XTUNER_DUMP_DIR``); when none resolve, the hook is a no-op.

    Args:
        judger_name (str): Used as the filename prefix.
        subdir (str): Sub-path under ``<root>/<task_id>/`` — keep it in
            sync with the paired ``PersistPulledHook(subdir=...)`` so
            both dumps land together (typically ``"validate"``).
        only_on_failure (bool): When ``True`` (default ``False``) skip
            dumping if the stage finished with ``return_code == 0``
            *and* ``ctx["judger_result"]`` has no ``error``.  Useful to
            cut log volume on the happy path.
        root (str | Path | None): Override the root dir (mostly for
            tests).
    """

    name = "persist_judger_stdout"

    def __init__(
        self,
        judger_name: str,
        *,
        subdir: str,
        only_on_failure: bool = False,
        root: str | Path | None = None,
    ) -> None:
        self.judger_name = judger_name
        self.subdir = subdir
        self.only_on_failure = only_on_failure
        self._root_override = Path(root) if root is not None else None

    async def __call__(self, client: Any, ctx: dict[str, Any]) -> None:
        result = ctx.get("result")
        if result is None:
            return

        if self.only_on_failure and self._stage_succeeded(result, ctx):
            return

        root = self._resolve_root(ctx)
        if root is None:
            return

        try:
            tid = ctx["data"].id
        except (KeyError, AttributeError):
            return
        out = root / tid / self.subdir
        out.mkdir(parents=True, exist_ok=True)

        prefix = self.judger_name
        stdout = getattr(result, "stdout", "") or ""
        stderr = getattr(result, "stderr", "") or ""
        rc = getattr(result, "return_code", 0)
        error = getattr(result, "error", None)

        try:
            (out / f"{prefix}.stdout.log").write_text(stdout, encoding="utf-8")
            (out / f"{prefix}.stderr.log").write_text(stderr, encoding="utf-8")
            rc_line = f"return_code={rc}\n"
            if error:
                rc_line += f"error={error}\n"
            (out / f"{prefix}.rc.log").write_text(rc_line, encoding="utf-8")
        except OSError as exc:
            get_logger().warning(f"[{tid}] persist judger stdout failed: {exc}")
            return

        get_logger().info(f"[{tid}] dumped judger {prefix} stdout/stderr -> {out}")

    @staticmethod
    def _stage_succeeded(result: Any, ctx: dict[str, Any]) -> bool:
        rc = getattr(result, "return_code", 0)
        if rc != 0:
            return False
        judger_result = ctx.get("judger_result")
        # JudgerResult is a pydantic model with an optional ``error`` field.
        if judger_result is not None and getattr(judger_result, "error", None):
            return False
        return True

    def _resolve_root(self, ctx: dict[str, Any]) -> Path | None:
        if self._root_override is not None:
            return self._root_override
        runtime_root = (ctx.get("runtime") or {}).get("dump_dir")
        if runtime_root:
            return Path(runtime_root)
        env_root = os.environ.get("XTUNER_DUMP_DIR")
        if env_root:
            return Path(env_root)
        return None


# ─────────────────────────────────────────────────────────────────
# Internals
# ─────────────────────────────────────────────────────────────────


def _parse_stage_stdout(name: str, result: StageResult) -> JudgerResult:
    if result.return_code != 0:
        return JudgerResult(
            judger_name=name,
            total=0.0,
            error=f"return_code={result.return_code}: {result.stderr[:500]}",
        )
    stdout = result.stdout.strip()
    if not stdout:
        return JudgerResult(
            judger_name=name,
            total=0.0,
            error=f"empty stdout; stderr_tail={result.stderr[-500:]}",
        )

    json_line = stdout
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            json_line = line
            break

    try:
        payload = json.loads(json_line)
    except json.JSONDecodeError as exc:
        return JudgerResult(
            judger_name=name,
            total=0.0,
            error=f"json decode: {exc}; stderr_tail={result.stderr[-500:]}",
        )

    if isinstance(payload, dict) and "total" in payload:
        payload.setdefault("judger_name", name)
        try:
            return JudgerResult(**payload)
        except ValidationError as exc:
            return JudgerResult(judger_name=name, total=0.0, error=f"schema: {exc}")

    if isinstance(payload, dict) and "total_score" in payload:
        total = float(payload.pop("total_score"))
        criteria = {k: CriterionScore(score=float(v)) for k, v in payload.items() if isinstance(v, (int, float))}
        return JudgerResult(judger_name=name, total=total, criteria=criteria)

    return JudgerResult(
        judger_name=name,
        total=0.0,
        error=f"unrecognized payload: {json_line[:200]}",
    )
