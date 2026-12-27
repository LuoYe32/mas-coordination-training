"""Convert selected dialogues or role exports from a single run in a fresh directory."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from src.preparation.mas import convert
from src.preparation.shared import merge_roles


def export(source: Path, out: Path) -> dict[str, Any]:
    if out.exists():
        raise ValueError("Output already exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        staging = Path(tmp) / "shared"
        staging.mkdir()
        if (source / "sft_manifest.json").is_file():
            report = convert(source, staging)
        else:
            report = merge_roles(source, staging)
        staging.rename(out)
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(export(args.source, args.out))
