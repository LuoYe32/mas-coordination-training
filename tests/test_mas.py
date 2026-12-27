import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from scripts.prepare_shared import export
from scripts.qwen import main
from src.training.encoding import encode


class MockTemplate:
    chat_template = "template"

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> list[int]:
        return [i for i in range(len(messages))]


class ImportTests(unittest.TestCase):
    def test_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            messages = [
                {"role": r, "content": f"turn {i}"}
                for i, r in enumerate(["system", "user", "assistant", "user", "assistant"])
            ]
            roles = ["orchestrator", "subagent"]
            shard = folder / "part.jsonl"
            shard.write_text(
                "".join(
                    json.dumps(
                        dict(
                            schema_version=1,
                            example_id=r,
                            role=r,
                            messages=messages,
                            metadata=dict(pair_id="p", root_uid="uid", role=r),
                        )
                    )
                    + "\n"
                    for r in roles
                )
            )
            manifest = dict(
                schema_version=1,
                contract=dict(train_only=True, ground_truth_included=False),
                source_export=dict(split=dict(train_eval_intersection_size=0)),
                counts=dict(n_examples=2, n_pairs=1, n_roots=1),
                datasets=dict(
                    sft_role_examples=dict(
                        rows=2,
                        files=[
                            dict(
                                name=shard.name,
                                rows=2,
                                sha256=hashlib.sha256(shard.read_bytes()).hexdigest(),
                            )
                        ],
                    )
                ),
            )
            (folder / "sft_manifest.json").write_text(json.dumps(manifest))
            export(folder, folder / "out")
            row = json.loads((folder / "out/shared_train.jsonl").read_text().splitlines()[0])
            self.assertNotIn("turn 4", row["prompt"])
            self.assertEqual(
                encode(MockTemplate(), row["role"], row, 10)["labels"], [-100, -100, 2, -100, 4]
            )
            shard.write_text("bad")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                export(folder, folder / "bad")
            self.assertFalse((folder / "bad").exists())

    def test_launch(self) -> None:
        fake = SimpleNamespace(
            cuda=SimpleNamespace(device_count=lambda: 8),
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: object()),
        )
        with (
            patch.dict("sys.modules", torch=fake, transformers=fake),
            patch("scripts.qwen.check_model"),
            patch("scripts.qwen.inspect_rows", return_value=({}, [])),
            patch("scripts.qwen.subprocess.run") as run,
        ):
            for n in [2, 8]:
                with patch(
                    "sys.argv",
                    [
                        "qwen",
                        "32",
                        "train",
                        "--model",
                        "model",
                        "--data",
                        "rows",
                        "--out",
                        "out",
                        "--gpus",
                        str(n),
                    ],
                ):
                    main()
                self.assertIn(f"--nproc-per-node={n}", run.call_args.args[0])
