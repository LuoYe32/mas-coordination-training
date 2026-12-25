"""Convert accepted dialogues or ready role examples without scoring or filtering."""

import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from src.jsonl import read_records, write_records
from src.schemas.training import Dialogue, SFTExample, SharedExample

Role = Literal["orchestrator", "subagent"]
ROLES: tuple[Role, ...] = ("orchestrator", "subagent")
PARTS = ("train", "validation", "test")


def expand(dialogue: Dialogue) -> Iterator[tuple[Role, dict[str, object], str]]:
    history: list[dict[str, str]] = []
    question = dialogue.question
    for turn in dialogue.turns:
        yield "orchestrator", {"question": question, "history": list(history)}, "ASK: " + turn.query
        yield (
            "subagent",
            {
                "question": question,
                "query": turn.query,
                "documents": [doc.model_dump() for doc in turn.documents],
            },
            turn.reply,
        )
        history.append({"query": turn.query, "reply": turn.reply})
    yield "orchestrator", {"question": question, "history": history}, "ANSWER: " + dialogue.answer


def examples(source: Path, part: str) -> Iterator[tuple[str, Role, str, str]]:
    dialogues = source / f"selected_{part}.jsonl"
    if dialogues.exists():
        for d in read_records(dialogues, Dialogue.model_validate_json):
            for role, context, target in expand(d):
                yield d.question_id, role, json.dumps(context, ensure_ascii=False), target
    for role in ROLES:
        path = source / f"{role}_{part}.jsonl"
        if path.exists():
            for row in read_records(path, SFTExample.model_validate_json):
                yield row.question_id, role, row.prompt, row.completion


class SplitGuard:
    def __init__(self) -> None:
        self.ids: dict[str, tuple[str, str]] = {}
        self.questions: dict[str, str] = {}

    def check(self, row: SharedExample, part: str) -> None:
        qid = row.question_id
        question = " ".join(json.loads(row.prompt)["question"].casefold().split())
        if self.ids.setdefault(qid, (question, part)) != (question, part):
            raise ValueError(f"Inconsistent question or split: {qid}")
        if self.questions.setdefault(question, part) != part:
            raise ValueError(f"Question repeated across splits: {qid}")


def merge_roles(source: Path, out: Path) -> dict[str, Any]:
    guard = SplitGuard()
    counts = {}
    if any((source / f"selected_{p}.jsonl").exists() for p in PARTS) and any(
        (source / f"{r}_{p}.jsonl").exists() for r in ROLES for p in PARTS
    ):
        raise ValueError("Use only one input format")

    def rows(part: str, totals: Counter[str]) -> Iterator[dict[str, Any]]:
        for qid, role, prompt, completion in examples(source, part):
            row = SharedExample(
                question_id=qid,
                role=role,
                prompt=prompt,
                completion=completion,
                state_id=hashlib.sha256(prompt.encode()).hexdigest(),
            )
            guard.check(row, part)
            totals[role] += 1
            yield row.model_dump()

    for part in PARTS:
        if any((source / f"{prefix}_{part}.jsonl").exists() for prefix in (*ROLES, "selected")):
            totals: Counter[str] = Counter()
            write_records(out / f"shared_{part}.jsonl", rows(part, totals))
            if not totals:
                raise ValueError(f"Empty split: {part}")
            counts[part] = dict(totals)
    if set(counts.get("train", {})) != set(ROLES):
        raise ValueError("Expected both roles in train")
    report = dict(examples=counts, questions=Counter(p for _, p in guard.ids.values()))
    (out / "counts.json").write_text(json.dumps(report, indent=2))
    return report
