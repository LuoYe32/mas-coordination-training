import unittest
from src.evaluation.browsecomp import replay
from src.preparation.sft import prepare

class ReplayTest(unittest.TestCase):
    def test_shared_probes_and_switch(self):
        t=dict(query_id='q',query='Where was Lin born?',answer='North',
               gold_docs=[dict(text='Lin was born in North.')],evidence_docs=[],negative_docs=[])
        u=dict(prompt=10,completion=3)
        msg=dict(id='q',messages={'H':'North'},usage=[u],n_seen={'H':1})
        raw={'0':['North']*5+['South','North','East']*5,'H':['North']*20}
        states=dict(id='q',raw=raw,usage=[u]*40)
        rows,info=replay(t,msg,states)
        self.assertEqual(len(rows),10)
        self.assertEqual(len(rows[0]['steps'][0]['samples']),15)
        self.assertGreater(info['gain'],1)
        for mode,action in [('cost','ANSWER'),('ig','ASK')]:
            _,data=prepare(rows,mode)
            targets=[r['completion'] for (role,_),items in data.items()
                     if role=='orchestrator' for r in items if '"history": []' in r['prompt']]
            self.assertEqual([s.split(':')[0] for s in targets],[action])
        raw['0'][0]=None
        raw['H'][6]=None
        rows,info=replay(t,msg,states)
        self.assertEqual((len(rows),info['H_invalid']),(9,1))
