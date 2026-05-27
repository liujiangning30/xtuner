# Copyright (c) OpenMMLab. All rights reserved.
"""gdpval-synth RL tokenize function for the refactored XTuner stack."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict
from transformers import PreTrainedTokenizer

from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.datasets.data_item import CacheItem
from xtuner.v1.datasets.utils import CachableTokenizeFunction
from xtuner.v1.rl.agent_loop.sandbox_agent_loop.schemas import AgentRolloutItem


class RLGdpvalSynthTokenizeFn(CachableTokenizeFunction[RolloutState]):
    """Read gdpval jsonl records and emit ``RolloutState``.

    Expected jsonl item shape:

    ``{"task_dir": "relative/path"}``

    Optional fields:

    ``image`` or ``pipeline_overrides`` can override the sandbox config.
    """

    DATA_SOURCE_NAME = "gdpval-synth"
    PIPELINE_DOTTED = "recipe.gdpval_synth.pipeline.runner"

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        root_path: str,
        max_length: int | None = None,
        tools_schema: list | None = None,
        data_judger_mapping: dict | None = None,
        system_prompt: str | None = None,
    ):
        super().__init__(tokenizer)
        self.root_path = Path(root_path)
        self.max_length = max_length
        self.tools_schema = tools_schema if tools_schema is not None else []
        self.data_judger_mapping = data_judger_mapping
        self.system_prompt = system_prompt

    def __call__(self, item: dict[str, Any], **kwargs) -> RolloutState | CacheItem:
        task_dir = self.root_path / item["task_dir"]
        meta = json.loads((task_dir / "metadata.json").read_text(encoding="utf-8"))
        context = (task_dir / "instruction.md").read_text(encoding="utf-8")

        message = [{"role": "user", "content": context}]
        if self.system_prompt:
            message = [{"role": "system", "content": self.system_prompt}] + message

        raw_prompt = self.tokenizer.apply_chat_template(
            message,
            tools=self.tools_schema,
            add_generation_prompt=True,
            tokenize=False,
        )
        data = self.tokenizer(raw_prompt, add_special_tokens=False)
        prompt_token_ids = data["input_ids"]
        num_tokens = len(prompt_token_ids)

        if self.state == "cache":
            if self.max_length is not None and num_tokens > self.max_length:
                num_tokens = 0
            return CacheItem(num_tokens=num_tokens, proxy_attn_flops=float(num_tokens))

        if self.max_length is not None:
            assert num_tokens <= self.max_length, f"num_tokens {num_tokens} > max_length {self.max_length}"

        if self.data_judger_mapping is not None:
            data_source = self.data_judger_mapping.get(self.DATA_SOURCE_NAME)
        else:
            data_source = {self.DATA_SOURCE_NAME: 1.0}

        pipeline_overrides = copy.deepcopy(item.get("pipeline_overrides", {}))
        if "image" in item:
            pipeline_overrides.setdefault("pool", {}).setdefault("specs", {}).setdefault("main", {})["image"] = item[
                "image"
            ]

        rollout_item = AgentRolloutItem(
            id=meta.get("task_id") or task_dir.name,
            data_source=self.DATA_SOURCE_NAME,
            ability=meta.get("task_type"),
            tags=[meta.get("sector", ""), meta.get("occupation", "")],
            instruction="instruction.md",
            task_root=task_dir,
            pipeline=self.PIPELINE_DOTTED,
            pipeline_overrides=pipeline_overrides,
        )

        return RolloutState(
            prompt_ids=prompt_token_ids,
            message=message,
            reward_model={"style": self.DATA_SOURCE_NAME},
            num_tokens=num_tokens,
            proxy_attn_flops=float(num_tokens),
            data_source=data_source,
            extra_fields={
                "rollout_item": rollout_item,
                "ability": meta.get("task_type"),
            },
        )

    def hash(self) -> str:
        return type(self).__name__


class RLGdpvalSynthTokenizeFnConfig(BaseModel):
    model_config = ConfigDict(title="gdpval-synth RL dataset config for xtuner", extra="forbid")

    root_path: str
    max_length: int | None = None
    tools_schema: list | None = None
    data_judger_mapping: dict | None = None
    system_prompt: str | None = None

    def build(self, tokenizer: PreTrainedTokenizer, **kwargs) -> RLGdpvalSynthTokenizeFn:
        return RLGdpvalSynthTokenizeFn(
            tokenizer=tokenizer,
            root_path=self.root_path,
            max_length=self.max_length,
            tools_schema=self.tools_schema,
            data_judger_mapping=self.data_judger_mapping,
            system_prompt=self.system_prompt,
        )
