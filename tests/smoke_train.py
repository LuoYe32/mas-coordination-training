"""Offline training test using a tiny randomly initialized model and synthetic data."""

import argparse
import json
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ddp", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model = root / "model"
        out = root / "adapter"
        vocab = {w: i for i, w in enumerate("<unk> <eos> user assistant North ASK ANSWER".split())}
        backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tok = PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token="<unk>", eos_token="<eos>"
        )
        tok.chat_template = (
            "{% for m in messages %}{{ m.role + ' ' + m.content + eos_token }}"
            "{% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
        )
        tok.save_pretrained(model)
        LlamaForCausalLM(
            LlamaConfig(
                vocab_size=len(tok),
                hidden_size=32,
                intermediate_size=64,
                num_attention_heads=2,
                num_hidden_layers=1,
            )
        ).save_pretrained(model)
        from scripts.prepare_shared import export

        report = export(Path("examples"), root / "shared")
        launch = [sys.executable]
        if args.ddp:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            launch += [
                "-m",
                "torch.distributed.run",
                "--master-addr=127.0.0.1",
                f"--master-port={port}",
                "--nproc-per-node=2",
            ]
        cmd = launch + [
            "-m",
            "scripts.train",
            str(root / "shared"),
            "shared",
            str(model),
            str(out),
            "--cpu",
            "--template",
            "chat",
            "--save-steps",
            "1",
        ]
        subprocess.run(cmd + ["--steps", "1"], check=True)
        broken = out / "checkpoint-2"
        broken.mkdir()
        (broken / "trainer_state.json").write_text("{")

        subprocess.run(cmd + ["--steps", "3", "--resume"], check=True)
        assert (out / "adapter_model.safetensors").exists() and (out / "tokenizer.json").exists()
        assert len(list(out.glob("checkpoint-*"))) == 2
        assert len(list(out.glob("incomplete-checkpoint-2-*"))) == 1
        assert "resume" in (root / "adapter.rank0.log").read_text()

        assert json.loads((out / "metrics.json").read_text())["best_eval_loss"] is not None
        state = json.loads((out / "checkpoint-3/trainer_state.json").read_text())
        assert state["global_step"] == 3 and state["log_history"][0]["step"] == 1
        assert json.loads((out / "run.json").read_text())["world_size"] == (2 if args.ddp else 1)
        run = json.loads((out / "run.json").read_text())
        assert run["examples_by_role"] == report["examples"]["train"]
        from peft import PeftModel
        from safetensors.torch import load_file

        best = Path(json.loads((out / "metrics.json").read_text())["best_checkpoint"])
        expected = load_file(best / "adapter_model.safetensors")
        saved = load_file(out / "adapter_model.safetensors")
        assert saved.keys() == expected.keys() and all(saved[k].equal(expected[k]) for k in saved)
        PeftModel.from_pretrained(LlamaForCausalLM.from_pretrained(model), out)
        print("Shared training, best adapter, reload and resume OK")


if __name__ == "__main__":
    main()
