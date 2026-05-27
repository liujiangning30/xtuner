"""Run gdpval-synth validation against an existing local workspace."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from lagent.serving.sandbox.providers.gateway import GatewayProvider

from recipe.gdpval_synth.pipeline import DEFAULT_SANDBOX, _combined_judger
from xtuner.v1.rl.agent_loop.sandbox_agent_loop import AgentRolloutItem, JudgerValidator, SandboxPool
from xtuner.v1.rl.agent_loop.sandbox_agent_loop.sandbox import upload_tar_and_extract


def _workspace_of(sandbox: dict[str, Any]) -> str:
    return str(sandbox.get("workspace_path", "/task_dir/home/workspace"))


def _collect_workspace_files(local_dir: Path, remote_root: str) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for path in local_dir.rglob("*"):
        if path.is_file():
            rel = path.relative_to(local_dir).as_posix()
            files[f"{remote_root}/{rel}"] = path
    return files


async def main_async(args: argparse.Namespace) -> int:
    task_root = Path(args.task_root).resolve()
    ws_dir = Path(args.workspace_dir).resolve()
    if not task_root.is_dir():
        raise FileNotFoundError(f"--task-root is not a directory: {task_root}")
    if not ws_dir.is_dir():
        raise FileNotFoundError(f"--workspace-dir is not a directory: {ws_dir}")

    sandbox = dict(DEFAULT_SANDBOX)
    if args.image:
        sandbox["image"] = args.image
    workspace = _workspace_of(sandbox)

    provider = {
        "type": GatewayProvider,
        "gateway_url": args.gateway,
    }
    pool = SandboxPool(provider=provider, specs={"main": sandbox})
    item = AgentRolloutItem(
        id=task_root.name,
        data_source="gdpval-synth-validate-only",
        instruction="instruction.md",
        task_root=task_root,
        uid=0,
        group_id=0,
    )

    try:
        client = await pool.get("main")
        files = _collect_workspace_files(ws_dir, workspace)
        if files:
            await upload_tar_and_extract(client, files, "/")

        validator = JudgerValidator(judgers=[_combined_judger(workspace)], aggregator="weighted_sum")
        score, failed = await validator.run(item, pool)
        payload = {
            "id": item.id,
            "score": score,
            "failed": failed,
            "judgers": {
                name: record.model_dump(mode="json")
                for name, record in item.judgers.items()
            },
            "error": item.error.model_dump(mode="json") if item.error else None,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 1 if failed else 0
    finally:
        await pool.release_all()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task-root", required=True)
    parser.add_argument("--workspace-dir", required=True)
    parser.add_argument("--gateway", default="http://env-gateway.ailab.ailab.ai")
    parser.add_argument("--image", default="")
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
