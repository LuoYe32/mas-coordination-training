import unittest
from examples.demo import demo
from src.preparation.sft import prepare
from src.metrics.accuracy import score
from src.metrics.information_gain import entropy
from src.training.encoding import encode


class Tests(unittest.TestCase):
    def test_ablation(self):
        a,x = prepare(demo(),'cost')
        b,y = prepare(demo(),'ig')
        self.assertEqual([r['state_id'] for r in a if r['selected']],
                         [r['state_id'] for r in b if r['selected']])
        for audit,tid in [(a,'short'),(b,'long')]:
            self.assertEqual(next(r['trajectory_id'] for r in audit if r['selected']
                             and r['state_id']==next(z['state_id'] for z in audit
                             if z['trajectory_id']=='solo')),tid)
        self.assertEqual(len(y['orchestrator','train']),8)
        self.assertEqual(len(y['subagent','train']),4)
        self.assertFalse(any('documents' in r['prompt'] or 'ground_truth' in r['prompt']
                             for r in y['orchestrator','train']))

    def test_validation(self):
        rows=list(demo())
        rows[0]['split']='test'
        with self.assertRaises(ValueError):
            prepare(rows)
        rows=list(demo())
        del rows[1]['steps'][-1]['samples']
        with self.assertRaises(ValueError):
            prepare(rows)
        prepare(rows,'cost')

    def test_metrics(self):
        self.assertEqual(score('The North!','North'),(1,1))
        self.assertEqual(entropy(['north','south']),1)
        self.assertEqual(entropy(['north','North!']),0)

    def test_mask(self):
        class Tok:
            bos_token_id=None
            eos_token_id=0
            def encode(self,s,**kw):
                return list(s.encode())
        out=encode(Tok(),'subagent',dict(prompt='question',completion='ok'),500)
        self.assertEqual(out['labels'][-3:],[111,107,0])
        self.assertEqual(set(out['labels'][:-3]),{-100})

    def test_next_turn(self):
        from src.preparation.sft import next_turn
        rows=list(demo())[:4]
        prefix=next_turn(rows)
        self.assertEqual(prefix,rows[2]['steps'][:1])
        self.assertEqual(next_turn([dict(rows[2],prefix_length=1)]),rows[2]['steps'][:2])
        self.assertIsNone(next_turn(rows[:1]))
