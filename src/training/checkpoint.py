"""Validate expected files for a single-node data-parallel checkpoint."""

import json
import re
from pathlib import Path


def complete_checkpoint(path: Path, zero3: bool, world_size: int = 1) -> bool:
    def ready(file: Path) -> bool:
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


def inventory(path: Path) -> dict[str, int]:
    return {
        str(f.relative_to(path)): f.stat().st_size
        for f in path.rglob("*")
        if f.is_file() and f.name != "complete.json"
    }


def seal(path: Path, zero3: bool, world_size: int) -> None:
    from .runtime import write_json

    if not complete_checkpoint(path, zero3, world_size):
        raise RuntimeError(f"Incomplete checkpoint: {path}")
    write_json(path / "complete.json", inventory(path))


def recovery(out: Path, zero3: bool, world_size: int) -> tuple[Path, list[Path]]:
    """Choose the newest sealed checkpoint, retaining rejected paths for inspection."""
    paths = sorted(
        (p for p in out.glob("checkpoint-*") if re.fullmatch(r"checkpoint-\d+", p.name)),
        key=lambda p: int(p.name.split("-")[1]),
        reverse=True,
    )
    bad = []
    for path in paths:
        try:
            if complete_checkpoint(path, zero3, world_size) and json.loads(
                (path / "complete.json").read_text()
            ) == inventory(path):
                state = json.loads((path / "trainer_state.json").read_text())
                best = state.get("best_model_checkpoint")
                if best and Path(best) != path:
                    best_path = Path(best)
                    if (
                        best_path.parent.resolve() != out.resolve()
                        or not complete_checkpoint(best_path, zero3, world_size)
                        or json.loads((best_path / "complete.json").read_text())
                        != inventory(best_path)
                    ):
                        bad.append(path)
                        continue
                return path, bad
        except (FileNotFoundError, ValueError, TypeError):
            pass
        bad.append(path)
    raise ValueError(
        "No complete sealed checkpoint available. Preserve this run and use a new output path."
    )
