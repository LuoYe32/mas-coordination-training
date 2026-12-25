"""Run journal and atomic metadata for single-node Linux/macOS jobs."""

import fcntl
import json
import logging
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

log = logging.getLogger("sft")


def write_json(path: Path, data: object) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8") as f:
        tmp = Path(f.name)
        try:
            json.dump(data, f, allow_nan=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def check_space(path: Path, minimum: int) -> None:
    free = shutil.disk_usage(path).free
    if free < minimum:
        raise OSError(f"Low disk space at {path}: {free} bytes free, need at least {minimum}")


@contextmanager
def journal(out: Path) -> Iterator[None]:
    rank = int(os.environ.get("RANK", "0"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with (out.parent / f".{out.name}.lock").open("a") as lock:
        if rank == 0:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another trainer is using {out}") from exc
        path = out.parent / f"{out.name}.rank{rank}.log"
        handler = logging.FileHandler(path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.setLevel(logging.INFO)
        log.addHandler(handler)
        try:
            log.info("started pid=%d rank=%d", os.getpid(), rank)
            yield
            log.info("finished")
        except (Exception, KeyboardInterrupt):
            log.exception("training interrupted")
            raise
        finally:
            log.removeHandler(handler)
            handler.close()
