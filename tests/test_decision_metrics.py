import json
import unittest

from examples.demo import demo
from src.preparation.sft import prepare, next_turn


class DecisionMetrics(unittest.TestCase):
    def setUp(self):
        self.rows = list(demo())[:4]
        self.long = self.rows[2]

    def test_transitions(self):
        audit,_ = prepare([self.long])
        a,b,c = sorted(audit,key=lambda r:r['step'])
        self.assertIsNone(a['ig_step'])
        self.assertEqual([r['ig_step'] for r in (b,c)], [1,1])
        self.assertEqual([r['ig_action'] for r in (a,b,c)], [1,1,0])
        self.assertEqual([r['ig_remaining'] for r in (a,b,c)], [2,1,0])
        self.assertEqual([r['p_correct'] for r in (a,b,c)], [.25,.5,1])
        self.assertEqual(c['delta_p_total'], .75)
        self.assertEqual(c['delta_p_step'], .5)

    def test_budget(self):
        _,data=prepare([self.long], max_asks=2, resources=['Search'])
        prompts=[json.loads(x['prompt']) for x in data['orchestrator','train']]
        self.assertEqual(sorted(x['remaining_asks'] for x in prompts),[0,1,2])
        for x in prompts:
            self.assertEqual(set(x),{'resources','history','question','remaining_asks'})
            self.assertEqual(x['resources'],['Search'])
        with self.assertRaises(ValueError):
            prepare([self.long],max_asks=1)

    def test_shared_history(self):
        self.rows[1]['max_asks']=3
        with self.assertRaises(ValueError):
            next_turn(self.rows)

    def test_step_vs_total(self):
        self.assertEqual(next_turn(self.rows,'step'),self.rows[1]['steps'][:1])
        self.assertEqual(next_turn(self.rows,'ig'),self.long['steps'][:1])

    def test_gain_without_improvement(self):
        r=self.rows[1]
        r['steps'][-1]['samples']=['South']*4
        self.assertIsNone(next_turn([r],'success_ig'))
        self.assertTrue(next_turn([r],'ig'))

    def test_judge(self):
        class Judge:
            path='mock'
            threshold=.9
            def __call__(self,q,a,g):
                return .95 if a=='N' else .1
        r=self.rows[0]
        r['steps'][0].update(answer='N',samples=['N','North','South','East'])
        audit,_=prepare([r],judge=Judge())
        self.assertEqual(audit[0]['em'],0)
        self.assertEqual(audit[0]['p_correct'],.5)
        self.assertTrue(audit[0]['selected'])
        self.assertFalse(prepare([r])[0][0]['selected'])
