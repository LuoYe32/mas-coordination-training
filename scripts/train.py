"""Train one role-specific LoRA adapter from local files."""
import argparse
from pathlib import Path
import tomllib
from src.training.train_sft import train

def main():
    p = argparse.ArgumentParser()
    p.add_argument('folder', type=Path)
    p.add_argument('role', choices=['orchestrator', 'subagent'])
    p.add_argument('model', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--limit', type=int, default=4096)
    p.add_argument('--epochs', type=float, default=1)
    p.add_argument('--steps', type=int, default=-1)
    p.add_argument('--precision', choices=['auto', 'bf16', 'fp32'], default='auto')
    p.add_argument('--template', choices=['auto', 'chat', 'plain'], default='auto')
    p.add_argument('--save-steps', type=int, default=100)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--local-rank', '--local_rank', type=int)
    p.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[1]/'configs/training.toml')
    args = p.parse_args()
    if args.save_steps < 1:
        p.error('--save-steps must be positive')

    with args.config.open('rb') as f:
        config = tomllib.load(f)
    train(args, config)

if __name__ == '__main__':
    main()
