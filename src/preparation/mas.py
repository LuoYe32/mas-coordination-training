"""Import verified mas_labeling v1 train shards without changing chat messages."""

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from src.jsonl import read_records, write_records
from src.schemas.training import ChatContext, Message, SharedExample


def convert(source: Path, out: Path) -> dict[str, Any]:
    manifest = json.loads((source / "sft_manifest.json").read_bytes())
    contract = manifest["contract"]
    if (
        manifest["schema_version"] != 1
        or contract["train_only"] is not True
        or contract["ground_truth_included"] is not False
        or manifest["source_export"]["split"]["train_eval_intersection_size"] != 0
    ):
        raise ValueError("Expected a disjoint train-only mas_labeling v1 export")
    dataset = manifest["datasets"]["sft_role_examples"]
    counts = manifest["counts"]
    pairs: dict[str, tuple[str, set[str]]] = {}
    seen: set[str] = set()

    def rows() -> Iterator[dict[str, Any]]:
        for item in dataset["files"]:
            path = (source / item["name"]).resolve()
            if path.parent != source.resolve() or path.suffix != ".jsonl":
                raise ValueError("Invalid shard path")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                    raise ValueError(f"Shard hash mismatch: {path.name}")
            n = 0
            for raw in read_records(path, json.loads):
                n += 1
                meta = raw["metadata"]
                uid, pair, role = meta["root_uid"], meta["pair_id"], raw["role"]
                if (
                    not isinstance(pair, str)
                    or not pair
                    or raw["schema_version"] != 1
                    or raw["example_id"] in seen
                    or meta["role"] != role
                ):
                    raise ValueError(f"Invalid or duplicate example at {path.name}:{n}")
                seen.add(raw["example_id"])
                owner, roles = pairs.setdefault(pair, (uid, set()))
                if uid != owner or role in roles:
                    raise ValueError("Duplicate role or inconsistent root for pair")
                roles.add(role)
                messages = raw["messages"]
                if not messages or messages[-1].get("role") != "assistant":
                    raise ValueError("Missing final assistant target")
                target = Message.model_validate(messages[-1])
                chat = ChatContext.model_validate({"question": uid, "messages": messages[:-1]})
                yield SharedExample(
                    question_id=uid,
                    state_id=raw["example_id"],
                    role=role,
                    format="mas-v1",
                    prompt=chat.model_dump_json(),
                    completion=target.content,
                ).model_dump()
            if n != item["rows"]:
                raise ValueError("Incorrect shard length")

    write_records(out / "shared_train.jsonl", rows())
    roots = len({uid for uid, _ in pairs.values()})
    if (
        not pairs
        or len(pairs) != counts["n_pairs"]
        or roots != counts["n_roots"]
        or not len(seen) == dataset["rows"] == counts["n_examples"] == 2 * len(pairs)
    ):
        raise ValueError("Incomplete pairs or inconsistent SFT counts")
    report = {
        "questions": {"train": roots},
        "examples": {"train": {"orchestrator": len(pairs), "subagent": len(pairs)}},
    }
    (out / "counts.json").write_text(json.dumps(report, indent=2))
    return report
