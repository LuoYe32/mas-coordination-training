import json
from typing import Any


def user_content(role: str, prompt: str) -> str:
    if role not in ("orchestrator", "subagent"):
        raise ValueError("Expected a concrete role for this turn")
    instruction = (
        "Reply ASK: <query> or ANSWER: <answer>."
        if role == "orchestrator"
        else "Answer the query using the documents. State if evidence is missing."
    )
    return instruction + "\n" + prompt


def format_input(role: str, prompt: str) -> str:
    return user_content(role, prompt) + "\nResponse:\n"


def use_chat(tokenizer: Any, mode: str) -> bool:
    available = bool(getattr(tokenizer, "chat_template", None))
    if mode == "chat" and not available:
        raise ValueError("Tokenizer has no chat template")
    return mode != "plain" and available


def encode_messages(tok: Any, messages: list[dict[str, str]]) -> tuple[list[int], list[int]]:
    def render(end: int, generation: bool) -> list[int]:
        return list(
            tok.apply_chat_template(
                messages[:end], tokenize=True, add_generation_prompt=generation, return_dict=False
            )
        )

    ids = render(len(messages), False)
    labels = [-100] * len(ids)
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        before = render(i, True)
        after = render(i + 1, False)
        if (
            len(before) >= len(after)
            or after[: len(before)] != before
            or ids[: len(after)] != after
        ):
            raise ValueError("Unstable chat prefix, cannot mask assistant targets")
        labels[len(before) : len(after)] = after[len(before) :]
    return ids, labels


def encode(
    tokenizer: Any, role: str, row: dict[str, Any], limit: int, mode: str = "auto"
) -> dict[str, list[int]]:
    if row.get("format") == "mas-v1":
        if not use_chat(tokenizer, mode):
            raise ValueError("mas-v1 requires a chat template")
        messages = json.loads(row["prompt"])["messages"]
        messages.append({"role": "assistant", "content": row["completion"]})
        ids, labels = encode_messages(tokenizer, messages)
        if len(ids) > limit:
            raise ValueError(
                f"Example {row['state_id']} needs {len(ids)} tokens. Increase --limit."
            )
        return dict(input_ids=ids, attention_mask=[1] * len(ids), labels=labels)
    if use_chat(tokenizer, mode):
        messages = [dict(role="user", content=user_content(role, row["prompt"]))]
        prefix = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        messages.append(dict(role="assistant", content=row["completion"]))
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
        if ids[: len(prefix)] != prefix or len(ids) <= len(prefix):
            raise ValueError(
                "Chat template generation prefix differs from training prefix. "
                "Check the model template or explicitly use --template plain."
            )
    else:
        prefix = tokenizer.encode(format_input(role, row["prompt"]), add_special_tokens=False)
        if tokenizer.bos_token_id is not None:
            prefix.insert(0, tokenizer.bos_token_id)
        ids = prefix + tokenizer.encode(row["completion"], add_special_tokens=False)
        if tokenizer.eos_token_id is None:
            raise ValueError("Plain template requires EOS")
        ids.append(tokenizer.eos_token_id)
    if len(ids) > limit:
        raise ValueError(f"Example {row['state_id']} needs {len(ids)} tokens. Increase --limit.")
    labels = [-100] * len(prefix) + ids[len(prefix) :]
    return dict(input_ids=ids, attention_mask=[1] * len(ids), labels=labels)
