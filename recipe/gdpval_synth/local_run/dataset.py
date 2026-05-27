"""gdpval-synth local dataset: read generated JSONL records."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterator

from xtuner.v1.rl.agent_loop.sandbox_agent_loop.runner import Runner
from xtuner.v1.rl.agent_loop.sandbox_agent_loop.schemas import AgentRolloutItem

logger = logging.getLogger(__name__)


class GdpvalSynthBench:
    """Yield one :class:`AgentRolloutItem` per generated JSONL row."""

    name = "gdpval-synth"

    def __init__(
        self,
        jsonl_path: str | Path,
        *,
        tasks_root: str | Path,
        pipeline: Runner | dict,
        skip_ids: set[str] | list[str] | None = None,
    ):
        self.jsonl_path = Path(jsonl_path)
        self.tasks_root = Path(tasks_root).resolve()
        self.pipeline = pipeline
        self.skip_ids = set(skip_ids or ())
        self._records = [
            json.loads(line)
            for line in self.jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def iter_tasks(self) -> Iterator[tuple[Path, AgentRolloutItem]]:
        for record in self._records:
            try:
                item = self.load_task(record)
            except Exception as exc:
                logger.warning("skipping %s: %s", record.get("task_dir"), exc)
                continue
            if item.id in self.skip_ids:
                logger.info("skipping %s (in skip_ids)", item.id)
                continue
            assert item.task_root is not None
            yield item.task_root, item

    def load_task(self, record: dict) -> AgentRolloutItem:
        task_dir = Path(record["task_dir"])
        if not task_dir.is_absolute():
            task_dir = self.tasks_root / task_dir
        task_dir = task_dir.resolve()

        meta = json.loads((task_dir / "metadata.json").read_text(encoding="utf-8"))
        pipeline_overrides = record.get("pipeline_overrides", {})
        if "image" in record:
            pipeline_overrides = {
                **pipeline_overrides,
                "pool": {
                    **pipeline_overrides.get("pool", {}),
                    "specs": {
                        **pipeline_overrides.get("pool", {}).get("specs", {}),
                        "main": {
                            **pipeline_overrides.get("pool", {}).get("specs", {}).get("main", {}),
                            "image": record["image"],
                        },
                    },
                },
            }

        return AgentRolloutItem(
            id=meta.get("task_id") or task_dir.name,
            data_source=self.name,
            ability=meta.get("task_type"),
            tags=[meta.get("sector", ""), meta.get("occupation", "")],
            instruction=record.get("instruction", "instruction.md"),
            task_root=task_dir,
            pipeline=self.pipeline,
            pipeline_overrides=pipeline_overrides,
        )
