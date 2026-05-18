import os

os.environ["XTUNER_USE_LMDEPLOY"] = "1"

import hashlib

from copy import deepcopy
from functools import partial

import ray
from intern_s1_delivery.advantage.rloo_entropy_badword import (
    OverlongRLOOGroupEntropyBadwordAdvantageConfig,
)
from ray.util.placement_group import placement_group

from gdpval_synth.gdpval_rl_tokenize_fn import RLGdpvalSynthTokenizeFnConfig
from xtuner.v1.config import AdamWConfig, FSDPConfig, LRConfig
from xtuner.v1.data_proto.rl_data import (
    RLAgentDataItem,
    RLDataFlowItem,
    RLJudgerResponseItem,
    RLRolloutResponseItem,
    RolloutState,
    SampleParams,
    update_dataflow_item,
)
from xtuner.v1.datasets import DatasetConfig, Qwen3VLTokenizeFnConfig
from xtuner.v1.datasets.config import DataloaderConfig
from xtuner.v1.model import Qwen3_5_VLMoE35BA3Config
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.ray.base import (
    AcceleratorResourcesConfig,
    AutoAcceleratorWorkers,
    CPUResourcesConfig,
)
from xtuner.v1.ray.config.tokenize import TokenizeControllerConfig
from xtuner.v1.ray.config.worker import RolloutConfig
from xtuner.v1.ray.dataflow import DataFlowConfig, ReplayBufferConfig
from xtuner.v1.ray.environment.composed_env import ComposedEnvironment
from xtuner.v1.ray.environment.install_agent_env import InstallAgentEnvironment
from xtuner.v1.ray.environment.lagent.parsers import Qwen3_5FunctionCallParser
from xtuner.v1.ray.evaluator import EvaluatorConfig
from xtuner.v1.ray.judger.compass_verifier_v2 import CompassVerifierV2Config
from xtuner.v1.ray.judger.controller import JudgerConfig, JudgerController
from xtuner.v1.ray.rollout import RolloutController
from xtuner.v1.rl.base import WorkerConfig
from xtuner.v1.rl.base.rollout_is import RolloutImportanceSampling
from xtuner.v1.rl.grpo import GRPOLossConfig
from xtuner.v1.train.agent_rl_trainer import AgentRLTrainerConfig
from xtuner.v1.train.trainer import LoadCheckpointConfig
from xtuner.v1.utils import get_logger
from xtuner.v1.utils.compute_metric import compute_metric

if not ray.is_initialized():
    ray.init(ignore_reinit_error=True, runtime_env={"env_vars": {"RAY_DEBUG_POST_MORTEM": "0"}})

experimental_name = os.path.basename(__file__).split(".py")[0]
work_dir = os.environ["WORK_DIR"]
model_name = os.environ["RL_LLM_MODEL"]
model_path = "/mnt/shared-storage-user/llmit1/user/wangziyi/exp/mindcopilot_rl/work_dirs/ckpt/interns2-35ba3-base05-20260424a-rl-data260428rc0-56k-badword-mtp4-resume800/20260430074140/hf-40"
stop_word = "<|im_end|>"

# basic settings
global_batch_size = 128
prompt_repeat_k = 8
max_concurrent_groups = 512
# Number of InstallAgentEnvironment replicas for the gdpval task. Each replica
# owns its own sandbox-provider HTTP client so concurrency is sharded; this
# avoids the "single client gets the whole burst" pattern that triggered the
# RemoteProtocolError storm in 0512b run #1.
install_agent_env_replicas = 64

max_prompt_length = 4096
pack_max_length = 130 * 1024
max_response_length = 128 * 1024

train_ep_size = 1
train_sp_size = 4
rollout_tp_size = 4
rollout_ep_size = 1
fp32_lm_head = True
enable_float8_rollout = False
rollout_max_batch_size = 128
max_prefill_token_num = 1024
enable_return_routed_experts = True
enable_partial_rollout = False
# Allow more in-flight rollouts to absorb sandbox-side latency tails without
# starving training; tb2_0503rc1 uses 0.3 for the same reason.
staleness_threshold = 0.3
tail_batch_candidate_steps = 0
auto_resume = True
skip_load_weights = True
lr = 1e-6
train_optimizer_steps = 8  # mini batch steps
hf_interval = 5
total_epochs = 10
# evaluation settings
enable_evaluate = True
enable_initial_evaluate = False
evaluate_step = 5

# agent setting
max_turn = 5  # 最大对话轮次
lower_tool_turn_bound = 3  # 是否惩罚使用工具的轮次小于该值的样本 , None表示不启用该惩罚
enable_repeated_tool_call_penalty = True  # 是否惩罚重复调用工具的样本
enable_no_thinking_penalty = False
max_tool_response_length = 8192


# 1. resources
resources = AcceleratorResourcesConfig(
    accelerator="GPU",
    num_workers=64,
    num_cpus_per_worker=12,
    cpu_memory_per_worker=16 * 1024**3,  # 16 GB
)
judger_cpu_resources = CPUResourcesConfig.from_total(total_cpus=16, num_workers=16, total_memory=64 * 1024**3)

# 2. rollout
rollout_config = RolloutConfig(
    env=experimental_name,
    device=resources.accelerator,
    model_name=model_name,
    model_path=model_path,
    dtype="bfloat16",
    tensor_parallel_size=rollout_tp_size,
    expert_parallel_size=rollout_ep_size,
    gpu_memory_utilization=0.7,
    enable_float8=enable_float8_rollout,
    skip_load_weights=skip_load_weights,
    context_length=max_response_length,
    rollout_max_batch_size_per_instance=rollout_max_batch_size,
    chunked_prefill_size=4096,
    # Cap the over-concurrency multiplier so the sandbox-side gateway is not
    # hit with 2x peak load (the 2.0 setting in run #1 amplified the burst
    # that produced 1512 RemoteProtocolError on env-gateway).
    allow_over_concurrency_ratio=1.2,
    rollout_timeout=36000,
    enable_return_routed_experts=enable_return_routed_experts,
    extra_rollout_config=dict(
        lmdeploy_log_level="ERROR",
        lmdeploy_uvicorn_log_level="ERROR",
        lmdeploy_speculative_algorithm="qwen3_5_mtp",
        lmdeploy_speculative_num_draft_tokens=4,
    ),
    fp32_lm_head=fp32_lm_head,
    # Dedicated tokenize controller pool — keeps the rollout server's main
    # event loop free from CPU-bound tokenize work, which mattered when most
    # gdpval samples carry long deliverable file contexts.
    tokenize_controller_config=TokenizeControllerConfig(
        num_ray_actors=256,
        num_cpus_per_actor=0.5,
        num_processes_per_actor=1,
    ),
)

# sampling params
training_sample_params = SampleParams(
    max_tokens=max_response_length, top_k=0, top_p=0.999, temperature=1.0, min_tokens=0
)
evaluation_sample_params = deepcopy(training_sample_params)
evaluation_sample_params.temperature = 0.8

# Per-source judger weights (kept minimal — only the source(s) gdpval routes through).
data_judger_mapping = {
    "gdpval-synth": {"compass_verifier_v2": 1.0},
    "tb2-eval": {"compass_verifier_v2": 1.0},
}

tokenize_fn_cfg = Qwen3VLTokenizeFnConfig(
    processor_path=model_path,
    min_pixels=None,
    video_min_total_pixels=None,
    video_max_total_pixels=None,
    video_min_frames=None,
    video_max_frames=None,
    fps=None,
    rand_video_max_frames=24,
    add_vision_id=True,
    system_message=None,
    hash=None,
    enable_3d_rope=False,
    oss_loader_cfg=None,
    debug=True,
    oss_time_log_thr=10,
    chat_template="qwen3-vl-rl",
)


# 2. dataset — gdpval only.
train_dataset_cfg = [
    {
        "dataset": DatasetConfig(
            name="gdpval-synth",
            anno_path="/mnt/shared-storage-user/llmit1/user/liujiangning/data/s2_preview_delivery/exp_agent_rl/gdpval_rl_tasks.jsonl",
            sample_ratio=1.0,
            media_root=None,
            class_name="JsonlDataset",
        ),
        "tokenize_fn": RLGdpvalSynthTokenizeFnConfig(
            root_path="/mnt/shared-storage-user/llmit1/user/liujiangning/data/s2_preview_delivery/exp_agent_rl/gdpval_synth_v2",
            max_length=max_prompt_length,
        ),
    },
]

# Eval reuses the tb2 task suite that ships with this codebase. Disabling
# enable_evaluate above is the way to skip it; we don't pull in any extra
# eval dataset here.
from tb2_eval.tb2_eval_tokenize_fn import RLTB2EvalTokenizeFnConfig  # noqa: E402  (kept local — only needed when enable_evaluate)

eval_dataset_cfg = (
    [
        {
            "dataset": DatasetConfig(
                name="tb2-eval",
                anno_path="/mnt/shared-storage-user/llmit1/user/liukuikun/delivery/data/tb2_eval_tasks.jsonl",
                sample_ratio=1.0,
                media_root=None,
                class_name="JsonlDataset",
            ),
            "tokenize_fn": RLTB2EvalTokenizeFnConfig(
                root_path="/mnt/shared-storage-user/llmit/user/wangziyi/projs/terminalbench2-harbor-p-cluster/terminal-bench-2",
                max_length=max_prompt_length,
            ),
        },
    ]
    if enable_evaluate
    else []
)
dataloader_config = DataloaderConfig(pack_max_length=pack_max_length, collator="fake_collator", pack_level="none")


# 3. judger — share a single CompassVerifierV2 controller across all replicas
# so judger placement is stable and observable.
compass_judger_cfg = JudgerConfig(
    enable_weighted_judgers=True,
    reward_judger_configs=[
        CompassVerifierV2Config(
            hosts=[
                "10.102.206.46:23333",
                "10.102.206.46:23334",
                "10.102.206.46:23335",
                "10.102.206.46:23336",
                "10.102.206.46:23337",
                "10.102.206.46:23338",
                "10.102.206.46:23339",
                "10.102.206.46:23340",
            ]
        ),
    ],
)
compass_judger_controller = JudgerController.remote(
    compass_judger_cfg,
    ray.get(
        placement_group(
            bundles=[{"CPU": 1, "memory": 1024**3}] * len(compass_judger_cfg.reward_judger_configs),
            strategy="PACK",
        ).ready(),
        timeout=30,
    ),
)


def prepare_agent_inputs_for_gdpval(env, group_data_item: RLDataFlowItem):
    return group_data_item


def convert_rollout_tractory_to_train_for_gdpval(env, group_data_items):
    """Postprocess gdpval rollout results into trainable items.

    Hardened against the failure mode that crashed run #1: when a rollout
    returns ``rc=0`` but the agent never produced an assistant turn (e.g.
    sandbox daemon hit HTTP 502 on every LLM call), the last message has
    no ``raw_content_ids`` / ``raw_content_logprobs``. Mark such samples
    as ``RolloutState.SKIPPED`` with reward 0.0 instead of letting them
    leak into the train batch as zero-token responses.
    """
    agent_data_items, rollout_response_items, judger_response_items = [], [], []
    for i in range(len(group_data_items)):
        messages = group_data_items[i].env.agent.extra_info["message_dict"]["policy_agent.messages"]
        tools = group_data_items[i].env.agent.extra_info["message_dict"].get("policy_agent.tools")
        agent_data_items.append(RLAgentDataItem(extra_info=dict(messages=messages, tools=tools)))

        last_msg = messages[-1] if messages else None
        has_assistant_response = (
            isinstance(last_msg, dict)
            and last_msg.get("raw_content_ids") is not None
            and last_msg.get("raw_content_logprobs") is not None
        )
        if not messages or not has_assistant_response:
            get_logger().warning(
                f"[convert_rollout_tractory_to_train_for_gdpval] skipped guard: "
                f"n_messages={len(messages)} "
                f"first_turn={len(messages) <= 1} "
                f"last_has_response={has_assistant_response} "
                f"last_sender={last_msg.get('sender') if isinstance(last_msg, dict) else None} "
                f"last_finish_reason={last_msg.get('finish_reason') if isinstance(last_msg, dict) else None}"
            )
            rollout_response_items.append(RLRolloutResponseItem(state=RolloutState.SKIPPED))
            judger_response_items.append(RLJudgerResponseItem(reward=dict(score=0.0)))
            continue

        rollout_response_items.append(
            RLRolloutResponseItem(
                response=messages[-1]["raw_content"],
                response_ids=messages[-1]["raw_content_ids"],
                logprobs=messages[-1]["raw_content_logprobs"],
                state=RolloutState.COMPLETED,
            )
        )
        reward_payload = group_data_items[i].env.judger.extra_info["total"]
        judger_response_items.append(RLJudgerResponseItem(reward=dict(score=reward_payload)))
    group_data_items = update_dataflow_item(group_data_items, "env.agent", agent_data_items)
    group_data_items = update_dataflow_item(group_data_items, "env.rollout", rollout_response_items)
    group_data_items = update_dataflow_item(group_data_items, "env.judger", judger_response_items)
    return group_data_items


pg = AutoAcceleratorWorkers.build_placement_group(resources)
rollout_controller = ray.remote(max_concurrency=1000)(RolloutController).remote(
    rollout_config, pg, tool_call_parser=Qwen3_5FunctionCallParser()
)
load_checkpoint_cfg = LoadCheckpointConfig(load_optimizer_states=False, load_optimizer_args=False)


def rollout_env_router_fn(item: RLDataFlowItem):
    source = item.data.extra_info.get("origin_data_source", "") or item.data.data_source
    if "tb2-eval" in source:
        return "eval_tb2eval"
    # Default route — gdpval is the only training source enabled here.
    return "train_gdpval"


environment_config = dict(
    type=ComposedEnvironment,
    environment=experimental_name,
    rollout_controller=rollout_controller,
    environments={
        # Sharded across N replicas so the sandbox HTTP client pool is not a
        # single hot spot. Each replica owns its own httpx.AsyncClient and
        # provider concurrency budget.
        "train_gdpval": [
            dict(
                type=InstallAgentEnvironment,
                environment="train_gdpval",
                rollout_controller=rollout_controller,
                preprocess_func=prepare_agent_inputs_for_gdpval,
                postprocess_func=convert_rollout_tractory_to_train_for_gdpval,
            )
            for _ in range(install_agent_env_replicas)
        ],
        "eval_tb2eval": [
            dict(
                type=InstallAgentEnvironment,
                environment="eval_tb2eval",
                rollout_controller=rollout_controller,
                preprocess_func=prepare_agent_inputs_for_gdpval,
                postprocess_func=convert_rollout_tractory_to_train_for_gdpval,
            )
            for _ in range(install_agent_env_replicas)
        ],
    },
    router=rollout_env_router_fn,
)

# 4. dataflow and evaluator
dataflow_config = DataFlowConfig(
    env=experimental_name,
    max_concurrent=max_concurrent_groups,
    enable_partial_rollout=enable_partial_rollout,
    tail_batch_candidate_steps=tail_batch_candidate_steps,
    staleness_threshold=staleness_threshold,
    max_retry_times=3,
    prompt_repeat_k=prompt_repeat_k,
    global_batch_size=global_batch_size,
    sample_params=training_sample_params,
)

evaluator_cfg = (
    EvaluatorConfig(
        enable_evaluate=enable_evaluate,
        enable_initial_evaluate=enable_initial_evaluate,
        dataset_cfg=eval_dataset_cfg,
        tokenizer=model_path,
        eval_sample_ratio=1.0,
        evaluate_step=evaluate_step,
        compute_metric_func=partial(compute_metric, source_normalizer={}),
        sample_params=evaluation_sample_params,
        max_concurrent=8192,
    )
    if enable_evaluate
    else None
)


def group_sample_filter_func(group_samples):
    # filter samples that did not produce a trainable response
    group_samples = [s for s in group_samples if s.env.rollout.response_ids is not None]
    # filter all-same-reward groups (no contrast for advantage estimation)
    rewards = [d.env.judger.reward["score"] for d in group_samples]
    if len(set(rewards)) == 1:
        print(f"filter all same reward sample: {rewards}")
        return []
    return group_samples


replay_buffer_cfg = ReplayBufferConfig(
    dataset_cfg=train_dataset_cfg,
    dataloader_cfg=dataloader_config,
    tokenizer=model_path,
    # postprocessor_func=group_sample_filter_func,
)

# 5. Train worker
model_cfg = Qwen3_5_VLMoE35BA3Config(
    freeze_vision=True,
    freeze_projector=True,
)
model_cfg.float8_cfg = None
model_cfg.text_config.ep_size = 1
model_cfg.text_config.z_loss_cfg = None
model_cfg.text_config.balancing_loss_cfg = None
model_cfg.text_config.freeze_routers = True
model_cfg.text_config.mtp_config = MTPConfig(
    num_layers=4,
    loss_scaling_factor=1.0,
    detach_mtp_lm_head_weight=True,
    detach_mtp_inputs=True,
    share_weights=True,
)
model_cfg.text_config.vocab_size = 251392

optim_cfg = AdamWConfig(
    lr=lr,
    betas=(0.9, 0.95),
    max_grad_norm=1.0,
    weight_decay=0.1,
    foreach=False,
    skip_grad_norm_threshold=5,
    eps=1e-15,
)
loss_cfg = GRPOLossConfig(
    policy_loss_cfg=dict(
        cliprange_high=0.2,
        cliprange_low=0.2,
        loss_type="intern_s1_delivery.modules.pg_loss.pg_loss_fn",
        clip_ratio_c=5.0,
        log_prob_diff_min=-20.0,
        log_prob_diff_max=20.0,
    ),
    ignore_idx=-100,
    use_kl_loss=False,
    kl_loss_coef=0.0,
    kl_loss_type="low_var_kl",
    mode="chunk",
    chunk_size=512,
    rollout_is=RolloutImportanceSampling(
        rollout_is_level="token",
        rollout_is_mode="both",
        rollout_is_threshold=(5, 0),
        rollout_is_mask_threshold=(5, 0.5),
        rollout_is_veto_threshold=(20, 0),
    ),
)
lr_cfg = LRConfig(lr_type="constant", warmup_ratio=0, lr_min=lr)
fsdp_cfg = FSDPConfig(torch_compile=False, cpu_offload=False, ep_size=train_ep_size, fp32_lm_head=fp32_lm_head)
train_worker_cfg: WorkerConfig = WorkerConfig(
    model_cfg=model_cfg,
    load_from=model_path,
    optim_cfg=optim_cfg,
    loss_cfg=loss_cfg,
    lr_cfg=lr_cfg,
    fsdp_cfg=fsdp_cfg,
    sp_size=train_sp_size,
    optimizer_steps=train_optimizer_steps,
    pack_max_length=pack_max_length,
)


# 6. RL Trainer
trainer = AgentRLTrainerConfig(
    load_from=model_path,
    pg=pg,
    environment_config=environment_config,
    dataflow_config=dataflow_config,
    replay_buffer_config=replay_buffer_cfg,
    train_worker_cfg=train_worker_cfg,
    evaluator_config=evaluator_cfg,
    tokenizer_path=model_path,
    work_dir=work_dir,
    total_epochs=total_epochs,
    hf_interval=hf_interval,
    skip_load_weights=skip_load_weights,
    auto_resume=auto_resume,
    checkpoint_interval=1,
    checkpoint_maxkeep=1,
    load_checkpoint_cfg=load_checkpoint_cfg,
    checkpoint_no_save_optimizer=True,
    skip_checkpoint_validation=True,
    advantage_estimator_config=OverlongRLOOGroupEntropyBadwordAdvantageConfig(
        entropy_upper_bound=0.65,
        entropy_lower_bound=0.25,
        tau_upper=0.0,
        tau_lower=0.0,
        coeff_min_upper=0.2,
        coeff_min_lower=0.5,
        overlong_filer=True,
        badword_ratio_cost_factor=1.0,
        tokenizer_path=model_path,
    ),
)


import torch.distributed as dist

from xtuner.v1.train.agent_rl_trainer import AgentRLTrainer

trainer = AgentRLTrainer.from_config(trainer)
trainer.fit()

if dist.is_initialized():
    dist.destroy_process_group()
