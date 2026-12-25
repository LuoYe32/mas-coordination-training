import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.prepare_shared import export
from src.schemas.training import ZeroConfig
from src.training.checkpoint import recovery, seal
from src.training.runtime import check_space, journal, write_json


class RecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def checkpoint(self, step: int) -> Path:
        path = self.root / f"checkpoint-{step}"
        path.mkdir()
        write_json(path / "trainer_state.json", {"global_step": step})
        for name in [
            "adapter_config.json",
            "adapter_model.safetensors",
            "optimizer.pt",
            "scheduler.pt",
        ]:
            (path / name).write_bytes(b"data")
        seal(path, False, 1)
        return path

    def test_fallback(self) -> None:
        old = self.checkpoint(1)
        latest = self.checkpoint(2)
        (latest / "optimizer.pt").write_bytes(b"x")
        self.assertEqual(recovery(self.root, False, 1), (old, [latest]))
        (old / "complete.json").unlink()
        with self.assertRaises(ValueError):
            recovery(self.root, False, 1)

    def test_best_missing(self) -> None:
        latest = self.checkpoint(3)
        write_json(
            latest / "trainer_state.json",
            {"global_step": 3, "best_model_checkpoint": str(self.root / "checkpoint-2")},
        )
        seal(latest, False, 1)
        with self.assertRaises(ValueError):
            recovery(self.root, False, 1)

    def test_atomic(self) -> None:
        path = self.root / "metrics.json"
        write_json(path, {"a": 1})
        with self.assertRaises(ValueError):
            write_json(path, {"a": float("nan")})
        self.assertEqual(json.loads(path.read_text()), {"a": 1})

    def test_log_and_lock(self) -> None:
        with (
            patch.dict(os.environ, RANK="0"),
            self.assertRaisesRegex(RuntimeError, "Another trainer"),
            journal(self.root / "test"),
            journal(self.root / "test"),
        ):
            self.fail("concurrent writer")
        self.assertIn("Another trainer", (self.root / "test.rank0.log").read_text())

    def test_space(self) -> None:
        with self.assertRaisesRegex(OSError, "Low disk"):
            check_space(self.root, 2**80)

    def test_zero_config(self) -> None:
        ZeroConfig.model_validate_json(Path("configs/zero3.json").read_bytes())
        with self.assertRaises(ValueError):
            ZeroConfig.model_validate({"zero_optimization": {"stage": 2}})

    def test_bad_data(self) -> None:
        path = self.root / "selected_train.jsonl"
        for line in [b"{}", b"invalid", b"\xff"]:
            path.write_bytes(Path("examples/selected_train.jsonl").read_bytes() + line)
            with self.assertRaisesRegex(ValueError, "selected_train.jsonl:3"):
                export(self.root, self.root / "out")
            self.assertFalse((self.root / "out").exists())
