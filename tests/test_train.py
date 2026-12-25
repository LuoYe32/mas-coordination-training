import unittest

from src.training.encoding import encode


class Chat:
    chat_template = "test"

    def apply_chat_template(
        self, messages: list[dict[str, str]], tokenize: bool, add_generation_prompt: bool
    ) -> list[int]:
        return [1, 2, 3] if add_generation_prompt else [1, 2, 3, 4, 5]


class ChatTest(unittest.TestCase):
    row = dict(prompt="question", completion="answer", state_id="state")

    def test_chat_mask(self) -> None:
        result = encode(Chat(), "orchestrator", self.row, 5)
        self.assertEqual(result["labels"], [-100, -100, -100, 4, 5])
        with self.assertRaises(ValueError):
            encode(Chat(), "orchestrator", self.row, 4)

    def test_missing_template(self) -> None:
        with self.assertRaises(ValueError):
            encode(object(), "subagent", self.row, 50, "chat")

    def test_diverging_prefix(self) -> None:
        class Diverging(Chat):
            def apply_chat_template(
                self, messages: list[dict[str, str]], tokenize: bool, add_generation_prompt: bool
            ) -> list[int]:
                return [len(messages)]

        tok = Diverging()
        with self.assertRaises(ValueError):
            encode(tok, "subagent", self.row, 50)
