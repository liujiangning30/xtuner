#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def iter_task_dirs(tasks_root: Path) -> list[Path]:
    """Return sorted task directories (parents of ``metadata.json``).

    Args:
        tasks_root (Path): Root of the bench tasks tree.

    Returns:
        list[Path]: Directories that directly contain ``metadata.json``.
    """
    roots: list[Path] = []
    for metadata in sorted(tasks_root.rglob("metadata.json")):
        parent = metadata.parent
        try:
            parent.relative_to(tasks_root)
        except ValueError:
            continue
        roots.append(parent)
    return roots


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tasks-root",
        type=Path,
        default=Path("/mnt/shared-storage-user/llmit1/user/liujiangning/data/s2_preview_delivery/exp_agent_rl/gdpval_synth_v2"),
        help="Absolute path to the bench tasks directory.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Write JSONL here.  Defaults to <tasks_root>/../gdpval_rl_tasks.jsonl",
    )
    args = parser.parse_args()

    tasks_root = args.tasks_root.resolve()
    if not tasks_root.is_dir():
        print(f"tasks root is not a directory: {tasks_root}", file=sys.stderr)
        return 1

    output = args.output or (tasks_root.parent / "gdpval_rl_tasks.jsonl")
    with open(output, "w", encoding="utf-8") as fp:
        for task_dir in iter_task_dirs(tasks_root):
            rel = task_dir.relative_to(tasks_root).as_posix()
            fp.write(json.dumps({"task_dir": rel}, ensure_ascii=False) + "\n")
    print(f"wrote: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
