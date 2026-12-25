"""Validate expected files for a single-node data-parallel checkpoint."""

import json
import re
from pathlib import Path


def complete_checkpoint(path: Path, zero3: bool, world_size: int = 1) -> bool:
    def ready(file):
        return file.is_file() and file.stat().st_size > 0

    try:
        step = json.loads((path / "trainer_state.json").read_text())["global_step"]
        if not isinstance(step, int) or step <= 0 or path.name != f"checkpoint-{step}":
            return False
        if not zero3:
            return all(
                ready(path / name)
                for name in (
                    "adapter_model.safetensors",
                    "adapter_config.json",
                    "optimizer.pt",
                    "scheduler.pt",
                )
            )
        tag = (path / "latest").read_text().strip()
        if tag != f"global_step{step}":
            return False
        for kind in ("model", "optim"):
            ranks = set()
            for file in (path / tag).glob(f"*{kind}_states.pt"):
                match = re.search(r"zero_pp_rank_(\d+)_mp_rank_00_", file.name)
                if match and ready(file):
                    ranks.add(int(match[1]))
            if ranks != set(range(world_size)):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False
