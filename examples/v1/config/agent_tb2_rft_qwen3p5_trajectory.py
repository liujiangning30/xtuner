"""TB2 RFT trajectory production entrypoint.

This file is intentionally executable. It is submitted by
``examples/v1/scripts/run_rl_submit.sh`` as:

    python3 $CONFIG_PATH --num-workers $((node_count * 8)) --work-dir $WORK_DIR

Unlike an RL training config, this entrypoint does not build
``RLColocateTrainerConfig`` or training workers. It only:

1. attaches to the Ray cluster created by the submit script,
2. deploys rollout/model workers with ``RolloutConfig``,
3. registers their session URLs to routedapiproxy,
4. runs the tb2 sandbox agent pipeline for K samples per task,
5. writes JSONL records that can be filtered/converted for RFT.

Required env from ``run_rl_submit.sh``:
    MODEL_PATH, DATA_PATH, WORK_DIR

Useful env:
    MODEL_NAME
    RFT_PROMPT_REPEAT_K=8
    RFT_ACCEPT_REWARD_THRESHOLD=1.0
    RFT_CONCURRENCY=64
    RFT_LIMIT=0
    RFT_OUTPUT=${WORK_DIR}/tb2_rft_trajectories.jsonl
    RFT_ACCEPTED_OUTPUT=${WORK_DIR}/tb2_rft_accepted.jsonl
    RFT_SKIP_IDS=/path/to/skip_ids.txt
    RFT_ROLLOUT_TP_SIZE=2
    RFT_ROLLOUT_EP_SIZE=1
    RFT_CONTEXT_LENGTH=67584
    RFT_ROLLOUT_MAX_BATCH_SIZE_PER_INSTANCE=512
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import traceback
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable

import ray
from lagent.utils import create_object

from recipe.tb2_rl.local_run.dataset import TB2RLBench
from recipe.tb2_rl.pipeline import runner as tb2_runner
from xtuner.v1.rl.agent_loop.sandbox_agent_loop import AgentRolloutItem
from xtuner.v1.rl.agent_loop.sandbox_agent_loop.trace import init_writer
from xtuner.v1.rl.rollout.worker import RolloutConfig
from xtuner.v1.rl.utils import (
    AcceleratorResourcesConfig,
    AutoAcceleratorWorkers,
    CPUResourceManager,
    set_cpu_resource_manager,
)
from xtuner.v1.rl.utils.misc import (
    check_chat_completions,
    delete_from_routedapiproxy,
    register_to_routedapiproxy,
)
from xtuner.v1.utils import get_logger


EXPERIMENT_NAME = "tb2_rft_trajectory"
DEFAULT_MAX_PROMPT_LENGTH = 2048
DEFAULT_MAX_RESPONSE_LENGTH = 65536
ROUTED_PROXY_BASE_URL = "http://s-20260104203038-22bhb.ailab-evalservice.pjh-service.org.cn/v1"


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _load_skip_ids(path: str | None) -> set[str]:
    if not path:
        return set()
    skip_path = Path(path)
    if not skip_path.exists():
        raise FileNotFoundError(f"RFT_SKIP_IDS file does not exist: {skip_path}")
    return {line.strip() for line in skip_path.read_text(encoding="utf-8").splitlines() if line.strip()}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]


def _resolve_annotation_paths(data_path: str | Path) -> list[Path]:
    """Accept either a tb2 JSONL path or the RL metadata JSON used by training."""
    data_path = Path(data_path)
    text = data_path.read_text(encoding="utf-8").lstrip()
    if not text:
        raise ValueError(f"DATA_PATH is empty: {data_path}")

    if text[0] != "{":
        return [data_path]

    metadata = json.loads(text)
    if not isinstance(metadata, dict):
        raise ValueError(f"Unsupported DATA_PATH format: {data_path}")

    paths: list[Path] = []
    for dataset_name, dataset_info in metadata.items():
        if not isinstance(dataset_info, dict) or "annotation" not in dataset_info:
            raise ValueError(f"Dataset {dataset_name!r} does not contain an annotation field.")
        for annotation in _as_list(dataset_info["annotation"]):
            paths.append(Path(annotation))
    if not paths:
        raise ValueError(f"No annotation paths found in {data_path}")
    return paths


def _iter_dataset_items(annotation_paths: Iterable[Path], skip_ids: set[str]) -> list[tuple[Path, AgentRolloutItem]]:
    pairs: list[tuple[Path, AgentRolloutItem]] = []
    for annotation_path in annotation_paths:
        dataset = TB2RLBench(jsonl_path=annotation_path, pipeline=tb2_runner, skip_ids=skip_ids)
        pairs.extend(dataset.iter_tasks())
    return pairs


def _inject_session_id(runner_cfg: dict[str, Any], session_id: str) -> None:
    for entry in runner_cfg.get("infer", {}).get("entries", []):
        if isinstance(entry, dict) and entry.get("name") == "start_agent_daemon":
            entry.setdefault("env", {})["XTUNER_SESSION_ID"] = session_id


def _resolve_runner(item: AgentRolloutItem) -> Any:
    runner_cfg = item.pipeline or tb2_runner
    if isinstance(runner_cfg, str):
        module_name, _, attr = runner_cfg.rpartition(".")
        if not module_name or not attr:
            raise ValueError(f"Invalid runner import path: {runner_cfg!r}")
        module = __import__(module_name, fromlist=[attr])
        runner_cfg = getattr(module, attr)

    if isinstance(runner_cfg, dict):
        runner_cfg = deepcopy(runner_cfg)
        _inject_session_id(runner_cfg, str(item.uid))
        return create_object(runner_cfg)
    return runner_cfg


def _serialize_artifacts(artifacts: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in artifacts.items():
        if isinstance(value, (bytes, bytearray)):
            out[key] = f"<{len(value)} bytes>"
        else:
            out[key] = value
    return out


def _safe_json_loads(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _read_instruction(item: AgentRolloutItem) -> str | None:
    if item.task_root is None:
        return None
    instruction_path = Path(item.task_root) / item.instruction
    if not instruction_path.exists():
        return None
    return instruction_path.read_text(encoding="utf-8")


def _status_value(status: Any) -> str:
    return getattr(status, "value", str(status))


def _to_rft_record(
    item: AgentRolloutItem,
    *,
    task_dir: Path,
    repeat_idx: int,
    accept_reward_threshold: float,
) -> dict[str, Any]:
    artifacts = _serialize_artifacts(item.artifacts)
    message_payload = _safe_json_loads(artifacts.get("message"))
    messages = None
    tools = None
    if isinstance(message_payload, dict):
        messages = message_payload.get("policy_agent.messages") or message_payload.get("messages")
        tools = message_payload.get("tools")

    status = _status_value(item.status)
    reward = item.reward
    accepted = status == "completed" and reward is not None and reward >= accept_reward_threshold
    error = item.error.model_dump(mode="json") if item.error is not None else None

    return {
        "id": item.id,
        "uid": item.uid,
        "group_id": item.group_id,
        "repeat_idx": repeat_idx,
        "data_source": item.data_source,
        "ability": item.ability,
        "tags": item.tags,
        "task_dir": str(task_dir),
        "instruction_file": item.instruction,
        "prompt": _read_instruction(item),
        "status": status,
        "reward": reward,
        "accepted": accepted,
        "response": artifacts.get("agent_response"),
        "messages": messages,
        "tools": tools,
        "message": message_payload,
        "artifacts": artifacts,
        "error": error,
        "metadata": item.metadata,
    }


async def _run_one(
    idx: int,
    task_dir: Path,
    base_item: AgentRolloutItem,
    *,
    repeat_idx: int,
    group_id: int,
    accept_reward_threshold: float,
) -> dict[str, Any]:
    item = base_item.model_copy(
        update={
            "group_id": group_id,
            "uid": idx,
            "pipeline": base_item.pipeline or tb2_runner,
        },
        deep=True,
    )
    try:
        rollout_runner = _resolve_runner(item)
        result = await rollout_runner.run(item)
        return _to_rft_record(
            result,
            task_dir=task_dir,
            repeat_idx=repeat_idx,
            accept_reward_threshold=accept_reward_threshold,
        )
    except Exception as exc:
        tb = traceback.format_exc()
        return {
            "id": item.id,
            "uid": item.uid,
            "group_id": item.group_id,
            "repeat_idx": repeat_idx,
            "task_dir": str(task_dir),
            "status": "failed",
            "reward": None,
            "accepted": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": tb,
        }


def _build_resources(args: argparse.Namespace) -> AcceleratorResourcesConfig:
    return AcceleratorResourcesConfig(
        accelerator=args.accelerator,
        num_workers=args.num_workers,
        num_cpus_per_worker=args.num_cpus_per_worker,
        cpu_memory_per_worker=args.cpu_memory_per_worker_gb * 1024**3,
        num_accelerators_per_node=args.accelerators_per_node,
    )


def _build_rollout_config(args: argparse.Namespace, resources: AcceleratorResourcesConfig) -> RolloutConfig:
    return RolloutConfig(
        model_name=args.model_name,
        fp32_lm_head=args.fp32_lm_head,
        env=EXPERIMENT_NAME,
        device=resources.accelerator,
        model_path=args.model_path,
        dtype=args.dtype,
        tensor_parallel_size=args.rollout_tp_size,
        expert_parallel_size=args.rollout_ep_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        context_length=args.context_length,
        enable_return_routed_experts=args.enable_return_routed_experts,
        rollout_max_batch_size_per_instance=args.rollout_max_batch_size_per_instance,
        worker_log_dir=Path(args.work_dir) / "rollout_worker_logs",
        tool_call_parser=args.tool_call_parser,
        reasoning_parser=args.reasoning_parser,
    )


def _register_rollout_to_proxy(rollout_controller: Any, model_name: str, logger: Any) -> None:
    info_dict = ray.get(rollout_controller.get_rollout_metadata.remote())
    delete_from_routedapiproxy(model_name)
    logger.info(f"deleted {model_name} from routedapiproxy")
    logger.info("registering rollout session servers to routedapiproxy")

    worker_session_url_dict = info_dict["worker_session_url_dict"]
    worker_session_urls_status = info_dict["worker_session_urls_status"]
    registered = 0
    for _, worker_session_url in sorted(worker_session_url_dict.items()):
        if not worker_session_urls_status.get(worker_session_url, False):
            continue
        register_to_routedapiproxy(model_name, worker_session_url)
        if not check_chat_completions(worker_session_url, model_name):
            raise RuntimeError(f"check chat completions failed for {worker_session_url}")
        registered += 1

    if registered == 0:
        raise RuntimeError("no active rollout session server was registered")

    if not check_chat_completions(ROUTED_PROXY_BASE_URL, model_name):
        raise RuntimeError(f"check chat completions failed for {ROUTED_PROXY_BASE_URL}")
    logger.info(f"registered {registered} session server(s) to routedapiproxy")


async def main_async(args: argparse.Namespace) -> int:
    init_writer()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger(log_dir=work_dir, tag="RFTTrajectory")

    ray.init(address="auto")
    os.environ["RL_LLM_MODEL"] = args.model_name
    os.environ.setdefault("RL_LLM_BASE_URL", ROUTED_PROXY_BASE_URL)
    os.environ.setdefault("RL_LLM_API_KEY", "sk-admin")

    logger.info(f"building placement group with {args.num_workers} {args.accelerator} worker(s)")
    resources = _build_resources(args)
    placement_group = AutoAcceleratorWorkers.build_placement_group(resources, name="rft_trajectory")
    cpu_resource_manager = CPUResourceManager(placement_group)
    cpu_resource_manager.log_initial_snapshot()
    set_cpu_resource_manager(cpu_resource_manager)

    logger.info(f"deploying rollout service for model={args.model_name}, model_path={args.model_path}")
    rollout_config = _build_rollout_config(args, resources)
    rollout_controller = rollout_config.build(placement_group)
    _register_rollout_to_proxy(rollout_controller, args.model_name, logger)

    annotation_paths = _resolve_annotation_paths(args.data_path)
    pairs = _iter_dataset_items(annotation_paths, _load_skip_ids(args.skip_ids))
    if args.limit:
        pairs = pairs[: args.limit]
    if not pairs:
        raise RuntimeError("no tasks to run")

    output_path = Path(args.output)
    accepted_output_path = Path(args.accepted_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    accepted_output_path.parent.mkdir(parents=True, exist_ok=True)

    sem = asyncio.Semaphore(max(1, args.concurrency))
    total = len(pairs) * args.repeat_k
    completed = 0
    accepted_count = 0

    async def guarded(idx: int, task_dir: Path, item: AgentRolloutItem, repeat_idx: int, group_id: int) -> dict[str, Any]:
        async with sem:
            return await _run_one(
                idx,
                task_dir,
                item,
                repeat_idx=repeat_idx,
                group_id=group_id,
                accept_reward_threshold=args.accept_reward_threshold,
            )

    coros = []
    sample_idx = 0
    for group_id, (task_dir, item) in enumerate(pairs):
        for repeat_idx in range(args.repeat_k):
            coros.append(guarded(sample_idx, task_dir, item, repeat_idx, group_id))
            sample_idx += 1

    logger.info(
        f"running {total} rollout sample(s), base_tasks={len(pairs)}, repeat_k={args.repeat_k}, "
        f"concurrency={args.concurrency}"
    )

    with output_path.open("w", encoding="utf-8") as out_fp, accepted_output_path.open(
        "w", encoding="utf-8"
    ) as accepted_fp:
        for coro in asyncio.as_completed(coros):
            record = await coro
            completed += 1
            line = json.dumps(record, ensure_ascii=False)
            out_fp.write(line + "\n")
            out_fp.flush()
            if record.get("accepted"):
                accepted_count += 1
                accepted_fp.write(line + "\n")
                accepted_fp.flush()
            if completed == 1 or completed % args.progress_interval == 0 or completed == total:
                logger.info(f"progress {completed}/{total}, accepted={accepted_count}")

    cpu_resource_manager.log_registered_summary()
    logger.info(f"wrote all trajectories to {output_path}")
    logger.info(f"wrote accepted trajectories to {accepted_output_path}")

    try:
        ray.get(rollout_controller.shutdown.remote(), timeout=60)
    except Exception as exc:
        logger.warning(f"rollout shutdown failed: {exc}")
    return 0


def _default_model_name(model_path: str) -> str:
    return os.environ.get("MODEL_NAME") or Path(model_path).name


def build_parser() -> argparse.ArgumentParser:
    model_path = os.environ.get("MODEL_PATH", "")
    work_dir = os.environ.get("WORK_DIR", str(Path.cwd() / "work_dirs" / "tb2_rft_trajectory"))
    default_context_length = DEFAULT_MAX_PROMPT_LENGTH + DEFAULT_MAX_RESPONSE_LENGTH

    parser = argparse.ArgumentParser(description="Produce tb2 RFT rollout trajectories on a Ray cluster.")
    parser.add_argument("--num-workers", type=int, required=True, help="Number of accelerator workers to allocate.")
    parser.add_argument("--work-dir", default=work_dir)
    parser.add_argument("--model-path", default=model_path)
    parser.add_argument("--model-name", default=_default_model_name(model_path))
    parser.add_argument("--data-path", default=os.environ.get("DATA_PATH", ""))
    parser.add_argument("--output", default=os.environ.get("RFT_OUTPUT", str(Path(work_dir) / "tb2_rft_trajectories.jsonl")))
    parser.add_argument(
        "--accepted-output",
        default=os.environ.get("RFT_ACCEPTED_OUTPUT", str(Path(work_dir) / "tb2_rft_accepted.jsonl")),
    )
    parser.add_argument("--repeat-k", type=int, default=_env_int("RFT_PROMPT_REPEAT_K", 8))
    parser.add_argument("--accept-reward-threshold", type=float, default=_env_float("RFT_ACCEPT_REWARD_THRESHOLD", 1.0))
    parser.add_argument("--limit", type=int, default=_env_int("RFT_LIMIT", 0), help="Limit base tasks; 0 means all.")
    parser.add_argument("--concurrency", type=int, default=_env_int("RFT_CONCURRENCY", 64))
    parser.add_argument("--progress-interval", type=int, default=_env_int("RFT_PROGRESS_INTERVAL", 20))
    parser.add_argument("--skip-ids", default=os.environ.get("RFT_SKIP_IDS"))
    parser.add_argument("--accelerator", choices=("GPU", "NPU"), default=os.environ.get("ACCELERATOR", "GPU").upper())
    parser.add_argument("--accelerators-per-node", type=int, default=_env_int("ACCELERATOR_PER_NODE", 8))
    parser.add_argument("--num-cpus-per-worker", type=float, default=_env_float("RFT_NUM_CPUS_PER_WORKER", 12))
    parser.add_argument("--cpu-memory-per-worker-gb", type=int, default=_env_int("RFT_CPU_MEMORY_PER_WORKER_GB", 16))
    parser.add_argument("--rollout-tp-size", type=int, default=_env_int("RFT_ROLLOUT_TP_SIZE", 2))
    parser.add_argument("--rollout-ep-size", type=int, default=_env_int("RFT_ROLLOUT_EP_SIZE", 1))
    parser.add_argument("--dtype", default=os.environ.get("RFT_DTYPE", "bfloat16"))
    parser.add_argument("--gpu-memory-utilization", type=float, default=_env_float("RFT_GPU_MEMORY_UTILIZATION", 0.8))
    parser.add_argument("--context-length", type=int, default=_env_int("RFT_CONTEXT_LENGTH", default_context_length))
    parser.add_argument(
        "--rollout-max-batch-size-per-instance",
        type=int,
        default=_env_int("RFT_ROLLOUT_MAX_BATCH_SIZE_PER_INSTANCE", 512),
    )
    parser.add_argument(
        "--tool-call-parser",
        choices=("none", "qwen3", "qwen3p5"),
        default=os.environ.get("RFT_TOOL_CALL_PARSER", "none"),
    )
    parser.add_argument(
        "--reasoning-parser",
        choices=("none", "qwen3"),
        default=os.environ.get("RFT_REASONING_PARSER", "none"),
    )
    parser.add_argument(
        "--fp32-lm-head",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("RFT_FP32_LM_HEAD", "1") == "1",
    )
    parser.add_argument(
        "--enable-return-routed-experts",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("RFT_ENABLE_RETURN_ROUTED_EXPERTS", "1") == "1",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.model_path:
        raise ValueError("MODEL_PATH or --model-path is required.")
    if not args.model_name:
        raise ValueError("MODEL_NAME or --model-name is required.")
    if not args.data_path:
        raise ValueError("DATA_PATH or --data-path is required.")
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
