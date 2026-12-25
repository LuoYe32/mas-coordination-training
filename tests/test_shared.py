import json
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_shared import export
from src.training.checkpoint import complete_checkpoint


class SharedTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "shared"
        self.train = self.root / "selected_train.jsonl"
        self.row = json.loads(Path("examples/selected_train.jsonl").read_text().splitlines()[0])
        self.train.write_text(json.dumps(self.row))

    def test_turns(self) -> None:
        self.row["turns"] *= 2
        self.train.write_text(json.dumps(self.row))
        export(self.root, self.out)
        rows = list(map(json.loads, (self.out / "shared_train.jsonl").read_text().splitlines()))
        self.assertEqual(len(rows), 5)
        self.assertEqual(json.loads(rows[0]["prompt"])["history"], [])
        self.assertNotIn("documents", json.loads(rows[2]["prompt"]))
        self.assertEqual(len(json.loads(rows[4]["prompt"])["history"]), 2)
        self.assertEqual(rows[4]["completion"], "ANSWER: Leeds")
        self.assertNotIn("reply", json.loads(rows[1]["prompt"]))

    def test_leak(self) -> None:
        for changes in [
            {"question_id": "alias", "question": " WHERE is NORTH Hall? "},
            {"question": "Different"},
        ]:
            (self.root / "selected_validation.jsonl").write_text(json.dumps(self.row | changes))
            with self.assertRaisesRegex(ValueError, "split"):
                export(self.root, self.out)
            self.assertFalse(self.out.exists())

    def test_mixed(self) -> None:
        (self.root / "subagent_train.jsonl").touch()
        with self.assertRaisesRegex(ValueError, "one input"):
            export(self.root, self.out)

    def test_zero(self) -> None:
        path = self.root / "checkpoint-5"
        step = path / "global_step5"
        step.mkdir(parents=True)
        (path / "trainer_state.json").write_text('{"global_step":5}')
        (path / "latest").write_text("global_step5")
        for rank in range(2):
            self.assertFalse(complete_checkpoint(path, True, 2))
            for kind in ("model", "optim"):
                file = step / f"bf16_zero_pp_rank_{rank}_mp_rank_00_{kind}_states.pt"
                file.write_bytes(b"state")
        self.assertTrue(complete_checkpoint(path, True, 2))
        file.write_bytes(b"")
        self.assertFalse(complete_checkpoint(path, True, 2))
