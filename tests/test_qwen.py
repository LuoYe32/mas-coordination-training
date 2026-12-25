import json
import tempfile
import tomllib
import unittest
from pathlib import Path

from scripts.qwen import ROOT, TrainingConfig, budget, check_model, inspect_rows


class Chat:
    chat_template = "test"

    def apply_chat_template(
        self, messages: list[dict[str, str]], tokenize: bool, add_generation_prompt: bool
    ) -> list[int]:
        return [1] if add_generation_prompt else [1, 2, 3]


class QwenTests(unittest.TestCase):
    def test_profiles(self) -> None:
        for size, gib in [(32, 7.63), (72, 16.93)]:
            path = ROOT / f"configs/qwen{size}.toml"
            cfg = TrainingConfig.model_validate(tomllib.loads(path.read_text()))
            estimate = budget(size, cfg)
            self.assertEqual(estimate["base_bf16_gib_per_rank"], gib)
            self.assertEqual(estimate["effective_batch"], 32)

    def test_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "config.json").write_text(
                json.dumps(
                    dict(
                        model_type="qwen2",
                        hidden_size=5120,
                        intermediate_size=27648,
                        num_attention_heads=40,
                        num_hidden_layers=64,
                        num_key_value_heads=8,
                        vocab_size=152064,
                        tie_word_embeddings=False,
                    )
                )
            )
            (p / "model.safetensors.index.json").write_text('{"weight_map":{"a":"part"}}')
            with self.assertRaisesRegex(ValueError, "shards"):
                check_model(32, p)
            (p / "part").write_bytes(b"weights")
            check_model(32, p)
            with self.assertRaisesRegex(ValueError, "hidden_size"):
                check_model(72, p)

    def test_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            file = p / "shared_train.jsonl"
            rows = [
                dict(
                    question_id="q",
                    state_id=role,
                    role=role,
                    completion="ANSWER: a",
                    prompt=json.dumps(dict(question="q", **context)),
                )
                for role, context in (
                    ("orchestrator", dict(history=[])),
                    ("subagent", dict(query="q", documents=[])),
                )
            ]
            file.write_text(json.dumps(rows[0]))
            with self.assertRaisesRegex(ValueError, "both roles"):
                inspect_rows(p, Chat(), 3)
            file.write_text("\n".join(map(json.dumps, rows)))
            stats, longest = inspect_rows(p, Chat(), 3)
            self.assertEqual(stats["tokens"], 6)
            self.assertEqual(len(longest), 2)
            with self.assertRaisesRegex(ValueError, "needs 3"):
                inspect_rows(p, Chat(), 2)
