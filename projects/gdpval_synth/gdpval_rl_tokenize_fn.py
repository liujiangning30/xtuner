# Copyright (c) OpenMMLab. All rights reserved.
"""gdpval-synth RL tokenize function.

Reads each JSONL entry ``{"task_dir": <relative-path>}``, resolves the task
directory under ``root_path``, loads ``metadata.json`` / ``instruction.md``,
and emits an :class:`RLDatasetItem` whose ``extra_info`` carries enough
context for the RL pipeline (``gdpval_synth.pipeline.gdpval_synth_pipeline``)
to launch the sandbox and score the rollout.

The :class:`TaskData` built here mirrors :meth:`GdpvalSynth.load_task` in
``dataset.py`` so offline training data and online evaluation share the same
contract.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict
from transformers import PreTrainedTokenizer

from xtuner.v1.data_proto.rl_data import RLDatasetItem
from xtuner.v1.datasets.rl_tokenize_fn.rl_tokenize_fn import RLTokenizeFn
from xtuner.v1.datasets.utils import CachableTokenizeFunction
from xtuner.v1.ray.environment.rl_task.schemas import TaskData
from xtuner.v1.utils import get_logger

logger = get_logger()


DATA_SOURCE = "gdpval-synth"
PIPELINE_PATH = "gdpval_synth.pipeline.gdpval_synth_pipeline"
DEFAULT_SANDBOX_IMAGE = "ubuntu2404-v3"
DEFAULT_SANDBOX_WORKSPACE = "/task_dir/home/workspace"
DEFAULT_SANDBOX_TTL = 11700


class RLGdpvalSynthTokenizeFn(RLTokenizeFn):
    def __init__(
        self,
        root_path: str,
        tokenizer_fn: CachableTokenizeFunction | None,
        tokenizer: PreTrainedTokenizer,
        max_length: int | None = None,
        ignore_multimodal_info: bool = False,
        data_judger_mapping: dict | None = None,
        system_prompt: str | None = None,
        tokenizer_hash: str | None = None,
        hash: str | None = None,
    ):
        super().__init__(tokenizer_fn=tokenizer_fn, tokenizer=tokenizer)
        self.root_path = root_path
        self.tokenizer_fn = tokenizer_fn
        self.max_length = max_length
        self.ignore_multimodal_info = ignore_multimodal_info
        self.data_judger_mapping = data_judger_mapping
        self.system_prompt = system_prompt
        self._tokenizer_hash = tokenizer_hash
        self._hash = hash

    def __call__(self, item: dict, **kwargs) -> RLDatasetItem:
        task_dir = Path(self.root_path) / item["task_dir"]
        meta = json.loads((task_dir / "metadata.json").read_text(encoding="utf-8"))

        instruction_path = task_dir / "instruction.md"
        context = instruction_path.read_text(encoding="utf-8")
        if self.system_prompt:
            context = f"{self.system_prompt}\n\n{context}"
        data = self.tokenizer(context, add_special_tokens=False)
        prompt_token_ids = data["input_ids"]
        num_tokens = len(data["input_ids"])

        if self.state == "cache":
            if self.max_length is not None and num_tokens > self.max_length:
                num_tokens = 0  # will be filtered out by the dataset filter
        else:
            if self.max_length is not None:
                assert num_tokens <= self.max_length, f"num_tokens {num_tokens} > max_length {self.max_length}"

        task_data = TaskData(
            id=meta.get("task_id") or task_dir.name,
            data_source=DATA_SOURCE,
            ability=meta.get("task_type"),
            tags=[meta.get("sector", ""), meta.get("occupation", "")],
            instruction="instruction.md",
        )

        sandbox_spec = {
            "image": item.get("image", DEFAULT_SANDBOX_IMAGE),
            "ttl_seconds": DEFAULT_SANDBOX_TTL,
            "workspace_path": DEFAULT_SANDBOX_WORKSPACE,
        }

        rl_out_data = {
            "messages": [{"role": "user", "content": context}],
            "input_ids": prompt_token_ids,
            "num_tokens": num_tokens,
            "proxy_attn_flops": float(num_tokens),  # unused for RL. for compatibility of jsonldataset
            "reward_model": {"style": "gdpval_synth"},
            "ability": meta.get("task_type"),
            "data_source": {DATA_SOURCE: 1.0},
            "extra_info": {
                "sandbox_spec": sandbox_spec,
                "task_data": task_data,
                "task_dir": task_dir.as_posix(),
                "pipeline": PIPELINE_PATH,
                "origin_data_source": DATA_SOURCE,
            },
        }
        return rl_out_data  # type: ignore

    def hash(self) -> str:
        raise ValueError("不应该触发这个方法, 因为 RLTokenizeFn 不需要缓存。")


class RLGdpvalSynthTokenizeFnConfig(BaseModel):
    model_config = ConfigDict(title="gdpval-synth RL dataset config for xtuner", extra="forbid")
    root_path: str
    tokenize_fn_cfg: BaseModel | None = None
    max_length: int | None = None
    ignore_multimodal_info: bool = False  # eval is True
    system_prompt: str | None = None
    hash: str | None = None

    def build(
        self, tokenizer: PreTrainedTokenizer, tokenizer_hash: str | None = None, anno_name: str | None = None, **kwargs
    ) -> RLGdpvalSynthTokenizeFn:
        tokenizer_fn = None
        if self.tokenize_fn_cfg:
            tokenizer_fn = self.tokenize_fn_cfg.build(
                tokenizer=tokenizer,
                tokenizer_hash=tokenizer_hash,
                anno_name=anno_name,
                **kwargs,
            )
        return RLGdpvalSynthTokenizeFn(
            root_path=self.root_path,
            tokenizer_fn=tokenizer_fn,
            tokenizer=tokenizer,
            max_length=self.max_length,
            ignore_multimodal_info=self.ignore_multimodal_info,
            system_prompt=self.system_prompt,
            tokenizer_hash=tokenizer_hash,
            hash=self.hash,
        )
