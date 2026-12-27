"""Contracts for training inputs and the TOML configuration."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

Text = Annotated[str, Field(pattern=r"\S")]


class StrictModel(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False, hide_input_in_errors=True
    )


class SFTExample(StrictModel):
    question_id: Text
    state_id: Text
    prompt: Text
    completion: Text


class AdapterSettings(StrictModel):
    r: PositiveInt
    lora_alpha: PositiveInt
    target_modules: Text | Annotated[list[Text], Field(min_length=1)]
    lora_dropout: Annotated[float, Field(ge=0, lt=1)] = 0.0


class TrainerSettings(StrictModel):
    learning_rate: PositiveFloat
    save_total_limit: PositiveInt
    seed: NonNegativeInt
    gradient_accumulation_steps: PositiveInt = 1


class TrainingConfig(StrictModel):
    lora: AdapterSettings
    trainer: TrainerSettings


class RunOptions(StrictModel):
    role: Literal["orchestrator", "subagent", "shared"]
    limit: PositiveInt
    epochs: PositiveFloat
    steps: Literal[-1] | PositiveInt
    save_steps: PositiveInt
    folder: Path
    model: Path
    out: Path
    config: Path
    precision: Literal["auto", "bf16", "fp32"]
    template: Literal["auto", "chat", "plain"]
    cpu: bool
    resume: bool
    zero3: Path | None = None
    local_rank: int | None = None
    min_free_gib: NonNegativeInt = 1

    @model_validator(mode="after")
    def check_device(self) -> "RunOptions":
        if self.cpu and (self.zero3 or self.precision == "bf16"):
            raise ValueError("CPU mode cannot use ZeRO-3 or BF16")
        if self.zero3 and self.precision == "fp32":
            raise ValueError("ZeRO-3 requires BF16")
        return self


class HistoryTurn(StrictModel):
    query: Text
    reply: Text


class Evidence(StrictModel):
    id: Text | int
    text: Text


class DecisionContext(StrictModel):
    question: Text
    history: list[HistoryTurn]
    resources: list[Text] | None = None
    remaining_asks: NonNegativeInt | None = None


class ReplyContext(StrictModel):
    question: Text
    query: Text
    documents: list[Evidence]


class Message(StrictModel):
    role: Literal["user", "system", "assistant"]
    content: Text


class ChatContext(StrictModel):
    question: Text
    messages: list[Message] = Field(min_length=2)

    @model_validator(mode="after")
    def structure(self) -> "ChatContext":
        expected = ["system", "user"] + ["assistant", "user"] * ((len(self.messages) - 2) // 2)
        if [msg.role for msg in self.messages] != expected:
            raise ValueError("Expected system and alternating user/assistant turns")
        return self


class SharedExample(SFTExample):
    format: Literal["local", "mas-v1"] = "local"
    role: Literal["orchestrator", "subagent"]

    @model_validator(mode="after")
    def check_local_context(self) -> "SharedExample":
        if self.format == "mas-v1":
            chat = ChatContext.model_validate_json(self.prompt)
            if chat.question != self.question_id:
                raise ValueError("Mismatched chat identity")
        elif self.role == "orchestrator":
            DecisionContext.model_validate_json(self.prompt)
            if (
                not self.completion.startswith(("ASK: ", "ANSWER: "))
                or not self.completion.split(":", 1)[1].strip()
            ):
                raise ValueError("Expected ASK or ANSWER")
        else:
            ReplyContext.model_validate_json(self.prompt)
        return self


class Turn(HistoryTurn):
    documents: list[Evidence]


class Dialogue(StrictModel):
    question_id: Text
    question: Text
    turns: list[Turn]
    answer: Text


class ZeroStage(BaseModel):
    model_config = ConfigDict(strict=True, extra="allow")
    stage: Literal[3]
    stage3_gather_16bit_weights_on_model_save: Literal[True]


class ZeroConfig(BaseModel):
    model_config = ConfigDict(strict=True, extra="allow")
    zero_optimization: ZeroStage
