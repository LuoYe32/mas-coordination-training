"""Single-node Qwen2.5 launch profiles for a shared adapter. Run once per node."""

import argparse
import json
import math
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any

from src.jsonl import read_records
from src.preparation.shared import SplitGuard
from src.schemas.training import SharedExample, TrainingConfig
from src.training.encoding import encode

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GPUS = 8
# hidden, intermediate, attention heads, layers
SIZES = {32: (5120, 27648, 40, 64), 72: (8192, 29568, 64, 80)}


def check_model(size: int, model: Path) -> None:
    h, m, heads, layers = SIZES[size]
    expected = dict(
        model_type="qwen2",
        hidden_size=h,
        intermediate_size=m,
        num_attention_heads=heads,
        num_hidden_layers=layers,
        num_key_value_heads=8,
        vocab_size=152064,
        tie_word_embeddings=False,
    )
    actual = json.loads((model / "config.json").read_text())
    for name, value in expected.items():
        if actual.get(name) != value:
            raise ValueError(f"Qwen2.5-{size}B: expected {name}={value}")
    index = json.loads((model / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if not shards or not all((model / f).is_file() and (model / f).stat().st_size for f in shards):
        raise ValueError("Missing safetensors shards")


def budget(size: int, config: TrainingConfig, gpus: int = DEFAULT_GPUS) -> dict[str, float]:
    h, m, heads, layers = SIZES[size]
    kv = h // heads * 8
    params = 2 * 152064 * h + h + layers * (2 * h * (h + kv) + 3 * h * m + 2 * h + h + 2 * kv)
    adapter = layers * config.lora.r * (9 * h + 2 * kv + 3 * m)
    return dict(
        base_bf16_gib_per_rank=round(2 * params / gpus / 2**30, 2),
        lora_parameters=adapter,
        effective_batch=gpus * config.trainer.gradient_accumulation_steps,
    )


def inspect_rows(
    folder: Path, tok: Any, limit: int
) -> tuple[dict[str, object], list[SharedExample]]:
    lengths: list[int] = []
    longest: dict[str, tuple[int, SharedExample]] = {}
    counts: Counter[str] = Counter()

    guard = SplitGuard()
    for row in read_records(folder / "shared_train.jsonl", SharedExample.model_validate_json):
        guard.check(row, "train")
        item = encode(tok, row.role, row.model_dump(), limit, "chat")
        length = len(item["input_ids"])
        lengths.append(length)
        counts[row.role] += 1
        if row.role not in longest or longest[row.role][0] < length:
            longest[row.role] = (length, row)
    if len(counts) != 2:
        raise ValueError("Expected both roles in shared_train.jsonl")
    validation = folder / "shared_validation.jsonl"
    if validation.exists():
        count = 0
        for row in read_records(validation, SharedExample.model_validate_json):
            count += 1
            guard.check(row, "validation")
            encode(tok, row.role, row.model_dump(), limit, "chat")
        if not count:
            raise ValueError("Empty validation split")
    lengths.sort()
    return dict(
        rows=counts,
        tokens=sum(lengths),
        p95=lengths[math.ceil(0.95 * len(lengths)) - 1],
        maximum=lengths[-1],
    ), [x[1] for x in longest.values()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("size", type=int, choices=SIZES)
    p.add_argument("mode", choices=["budget", "check", "smoke", "train"])
    p.add_argument("--model", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--save-steps", type=int, default=100)
    p.add_argument("--min-free-gib", type=int, default=1)
    p.add_argument("--gpus", type=int, default=DEFAULT_GPUS)
    p.add_argument("--config", type=Path)
    p.add_argument("--zero3", type=Path, default=ROOT / "configs/zero3.json")
    a = p.parse_args()
    if a.gpus < 1:
        p.error("--gpus must be positive")
    if not math.isfinite(a.epochs) or a.epochs <= 0 or a.save_steps < 1 or a.min_free_gib < 0:
        p.error("Invalid epochs, save interval or disk reserve")
    profile = (a.config or ROOT / f"configs/qwen{a.size}.toml").resolve()
    config = TrainingConfig.model_validate(tomllib.loads(profile.read_text()))
    memory = budget(a.size, config, a.gpus)
    print(json.dumps(memory), flush=True)
    if a.mode == "budget":
        return
    if not a.model or not a.data or not 1 <= a.limit <= 32768:
        p.error("Provide --model, --data and a token limit from 1 to 32768")
    check_model(a.size, a.model)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    stats, longest = inspect_rows(a.data, tokenizer, a.limit)
    print(json.dumps(stats), flush=True)
    if a.mode == "check":
        return
    if not a.out:
        p.error("Provide --out")
    from src.schemas.training import ZeroConfig

    ZeroConfig.model_validate_json(a.zero3.read_bytes())
    import torch

    if torch.cuda.device_count() < a.gpus:
        p.error(
            f"Requested {a.gpus} GPUs, visible {torch.cuda.device_count()}. Check CUDA_VISIBLE_DEVICES."
        )
    data = a.data.resolve()
    extra = ["--epochs", str(a.epochs), "--save-steps", str(a.save_steps)]
    if a.mode == "smoke":
        data = a.out.resolve().with_name(a.out.name + "-smoke-input")
        rows = [r.model_dump_json() + "\n" for r in longest]
        content = "".join(rows) * math.ceil(memory["effective_batch"] / 2)
        sample = data / "shared_train.jsonl"
        if a.resume:
            if sample.read_text() != content:
                p.error("Smoke input changed")
        else:
            data.mkdir(parents=True)
            sample.write_text(content)
        extra = ["--steps", "3" if a.resume else "2", "--save-steps", "1"]
    if a.resume:
        extra.append("--resume")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={a.gpus}",
            "-m",
            "scripts.train",
            str(data),
            "shared",
            str(a.model.resolve()),
            str(a.out.resolve()),
            "--config",
            str(profile),
            "--precision",
            "bf16",
            "--template",
            "chat",
            "--limit",
            str(a.limit),
            "--zero3",
            str(a.zero3.resolve()),
            "--min-free-gib",
            str(a.min_free_gib),
            *extra,
        ],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
