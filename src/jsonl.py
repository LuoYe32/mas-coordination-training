"""Streaming JSON Lines I/O with source locations for validation errors."""

import json
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")


def read_records(path: Path, parse: Callable[[str], T] = json.loads) -> Iterator[T]:
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                yield parse(line.decode("utf-8"))
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc


def write_records(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)
