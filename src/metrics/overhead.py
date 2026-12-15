from src.schemas.trajectory import Step


def overhead(step: Step) -> tuple[int, int]:
    return step.input_tokens + step.output_tokens, step.search_calls
