"""Optional offline bidirectional entailment judge for short answers."""
from functools import lru_cache
import re
from .accuracy import norm


class EntailmentJudge:
    def __init__(self, path, threshold=0.9):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        if not 0 < threshold <= 1:
            raise ValueError('Expected 0 < threshold <= 1')
        self.threshold = threshold
        self.path = str(path)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True).eval()
        labels = {v.lower(): int(k) for k,v in self.model.config.id2label.items()}
        if 'entailment' not in labels:
            raise ValueError('NLI model needs an explicit entailment label')
        self.index = labels['entailment']
        self.torch = torch

    @lru_cache(maxsize=16384)
    def __call__(self, question, answer, gold):
        if norm(answer) in ('unknown','invalidprobe','noanswer','yes','no'):
            return 0.0
        if norm(gold) in ('yes','no'):
            return 0.0
        if re.findall(r'\d+', answer) != re.findall(r'\d+', gold):
            return 0.0
        texts = [f'Question: {question}\nAnswer: {x}' for x in (answer, gold)]
        batch = self.tokenizer(texts, texts[::-1], padding=True, return_tensors='pt')
        if batch.input_ids.shape[1] > self.model.config.max_position_embeddings:
            raise ValueError('NLI pair too long. Use a longer-context judge.')
        with self.torch.inference_mode():
            return self.model(**batch).logits.softmax(-1)[:,self.index].min().item()
