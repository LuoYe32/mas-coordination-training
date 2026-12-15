import json
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError
from examples.demo import demo
from src.preparation.sft import next_turn, prepare
from src.schemas.trajectory import AnswerStep, AskStep, Trajectory, read_jsonl


class SchemaTests(unittest.TestCase):
    def setUp(self):
        self.row = list(demo())[1]

    def test_metadata_and_types(self):
        doc = self.row['steps'][0]['documents'][0]
        doc.update(id=7, internal_label='HIDDEN')
        obj = Trajectory.model_validate_json(json.dumps(self.row))
        self.assertIsInstance(obj.steps[0], AskStep)
        self.assertIsInstance(obj.steps[-1], AnswerStep)
        self.assertEqual(next_turn([obj]), self.row['steps'][:1])
        self.assertNotIn('HIDDEN', json.dumps(list(prepare([obj])[1].values())))

    def test_strict_counters(self):
        for value in [True, -1, 1.2, '1']:
            self.row['steps'][0]['input_tokens'] = value
            with self.assertRaises(ValidationError) as err:
                Trajectory.model_validate(self.row)
            self.assertEqual(err.exception.errors()[0]['loc'], ('steps',0,'ASK','input_tokens'))

    def test_sequence(self):
        ask, answer = self.row['steps']
        for steps in [[], [ask], [answer,ask], [answer,answer]]:
            with self.assertRaises(ValidationError):
                Trajectory.model_validate(dict(self.row, steps=steps))

    def test_budget_and_prefix(self):
        for change in [dict(prefix_length=2), dict(max_asks=0), dict(resources=[' '])]:
            with self.assertRaises(ValidationError):
                Trajectory.model_validate(self.row | change)

    def test_duplicate(self):
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            prepare([self.row,self.row])

    def test_line_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'rows.jsonl'
            path.write_text('\n{}\n')
            with self.assertRaisesRegex(ValueError,'rows.jsonl:2:'):
                list(read_jsonl(path))

    def test_contract(self):
        path = Path(__file__).resolve().parents[1]/'docs/trajectory.schema.json'
        self.assertEqual(json.loads(path.read_text()),Trajectory.model_json_schema())
