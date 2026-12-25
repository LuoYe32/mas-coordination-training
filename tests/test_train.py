import unittest

from src.training.encoding import encode


class Chat:
    chat_template = "test"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return [1, 2, 3] if add_generation_prompt else [1, 2, 3, 4, 5]


class ChatTest(unittest.TestCase):
    row = dict(prompt="question", completion="answer", state_id="state")

    def test_chat_mask(self):
        result = encode(Chat(), "orchestrator", self.row, 5)
        self.assertEqual(result["labels"], [-100, -100, -100, 4, 5])
        with self.assertRaises(ValueError):
            encode(Chat(), "orchestrator", self.row, 4)

    def test_missing_template(self):
        with self.assertRaises(ValueError):
            encode(object(), "subagent", self.row, 50, "chat")

    def test_diverging_prefix(self):
        tok = Chat()
        tok.apply_chat_template = lambda messages, **kw: [len(messages)]
        with self.assertRaises(ValueError):
            encode(tok, "subagent", self.row, 50)
