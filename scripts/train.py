"""Train one shared or role-specific LoRA adapter from local files."""

import argparse
import tomllib
from pathlib import Path

from src.schemas.training import RunOptions, TrainingConfig
from src.training.runtime import check_space, journal
from src.training.train_sft import train


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("role", choices=["shared", "orchestrator", "subagent"])
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--steps", type=int, default=-1)
    p.add_argument("--precision", choices=["auto", "bf16", "fp32"], default="auto")
    p.add_argument("--template", choices=["auto", "chat", "plain"], default="auto")
    p.add_argument("--save-steps", type=int, default=100)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--zero3", type=Path, help="DeepSpeed ZeRO-3 JSON config (CUDA BF16)")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--local-rank", "--local_rank", type=int)
    p.add_argument(
        "--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/training.toml"
    )
    p.add_argument("--min-free-gib", type=int, default=1)
    raw = p.parse_args()
    raw.out = raw.out.resolve()
    with journal(raw.out):
        args = RunOptions.model_validate(vars(raw))
        check_space(args.out.parent, args.min_free_gib * 2**30)

        with args.config.open("rb") as f:
            config = TrainingConfig.model_validate(tomllib.load(f))
        train(args, config)


if __name__ == "__main__":
    main()
