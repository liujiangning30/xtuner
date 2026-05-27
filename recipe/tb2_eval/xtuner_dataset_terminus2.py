"""tb2-eval tokenize config that routes samples to the Terminus2 pipeline."""

from __future__ import annotations

from transformers import PreTrainedTokenizer

from .xtuner_dataset import RLTB2EvalTokenizeFn, RLTB2EvalTokenizeFnConfig


class RLTB2EvalTerminus2TokenizeFn(RLTB2EvalTokenizeFn):
    PIPELINE_DOTTED = "recipe.tb2_eval.pipeline_terminus2.runner"


class RLTB2EvalTerminus2TokenizeFnConfig(RLTB2EvalTokenizeFnConfig):
    def build(self, tokenizer: PreTrainedTokenizer, **kwargs) -> RLTB2EvalTerminus2TokenizeFn:
        return RLTB2EvalTerminus2TokenizeFn(
            tokenizer=tokenizer,
            max_length=self.max_length,
            tools_schema=self.tools_schema,
            data_judger_mapping=self.data_judger_mapping,
            system_prompt=self.system_prompt,
        )
