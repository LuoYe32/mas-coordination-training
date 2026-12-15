"""Data contract for one completed rollout and cross-record validation."""
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from src.preparation.split import split

Text = Annotated[str, Field(pattern=r'\S')]
Count = Annotated[int, Field(ge=0)]


class Record(BaseModel):
    # Keep generator metadata, but never send arbitrary fields to the model.
    model_config = ConfigDict(strict=True, extra='allow', hide_input_in_errors=True)


class Document(Record):
    id: Text | int
    text: Text


class Step(Record):
    input_tokens: Count
    output_tokens: Count
    search_calls: Count
    samples: Annotated[list[Text], Field(min_length=2)] | None = None


class AskStep(Step):
    action: Literal['ASK']
    query: Text
    documents: list[Document]
    subagent_answer: Text


class AnswerStep(Step):
    action: Literal['ANSWER']
    answer: Text


Decision = Annotated[AskStep | AnswerStep, Field(discriminator='action')]


class Trajectory(Record):
    """Zero or more ASK turns followed by exactly one final ANSWER."""
    question_id: Text
    trajectory_id: Text
    question: Text
    ground_truth: Text
    steps: Annotated[list[Decision], Field(min_length=1)]
    split: Literal['train', 'validation', 'test'] | None = None
    resources: list[Text] | None = None
    max_asks: Count | None = None
    prefix_length: Count = 0

    @property
    def final_answer(self) -> str:
        last = self.steps[-1]
        assert isinstance(last, AnswerStep)
        return last.answer

    @model_validator(mode='after')
    def check_path(self) -> Self:
        if not isinstance(self.steps[-1], AnswerStep) or any(
            isinstance(s, AnswerStep) for s in self.steps[:-1]
        ):
            raise ValueError('Expected ASK* ANSWER')
        asks = len(self.steps) - 1
        if self.max_asks is not None and asks > self.max_asks:
            raise ValueError('ASK budget exceeded')
        if self.prefix_length > asks:
            raise ValueError('prefix_length must leave a decision to select')
        if len({len(s.samples) for s in self.steps if s.samples is not None}) > 1:
            raise ValueError('Different probe counts')
        return self


Row = Trajectory | dict[str, Any]


def read_jsonl(path: Path) -> Iterator[Trajectory]:
    with path.open(encoding='utf-8') as source:
        for line_no, line in enumerate(source, 1):
            if line.strip():
                try:
                    yield Trajectory.model_validate_json(line)
                except ValidationError as exc:
                    raise ValueError(f'{path}:{line_no}: {exc}') from exc


def require(ok: object, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def validated(rows: Iterable[Row]) -> Iterator[tuple[Trajectory, str]]:
    questions, seen = {}, set()
    for raw in rows:
        row = Trajectory.model_validate(raw)
        qid = row.question_id
        part = row.split or split(qid)
        meta = (part, row.question, row.ground_truth)
        require(questions.setdefault(qid, meta) == meta, f'Inconsistent question or split: {qid}')
        key = (qid, row.trajectory_id)
        require(key not in seen, f'Duplicate trajectory: {key}')
        seen.add(key)
        yield row, part
