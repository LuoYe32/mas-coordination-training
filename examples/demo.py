"""Synthetic alternatives. Run from project root."""
import json
from pathlib import Path

def demo():
    for dataset in ('hotpotqa','browsecomp-plus'):
        for tid in ('solo','short','long','wrong'):
            samples = ['North','South','East','West']
            steps = []
            queries = dict(solo=[], short=['Where is the author from?'],
                           long=['Who wrote Kite?', 'Where was Lin born?'], wrong=['Who published Kite?'])
            for query in queries[tid]:
                reply = {'Who wrote Kite?':'Lin wrote Kite.', 'Who published Kite?':'Sky Press.',
                         'Where was Lin born?':'Lin was born in North.',
                         'Where is the author from?':'The author is from North.'}[query]
                steps.append(dict(action='ASK',query=query,documents=[dict(id=query,text=reply)],
                    subagent_answer=reply,samples=samples,input_tokens=100,output_tokens=20,search_calls=1))
                samples = ['North']*4 if len(steps)==2 else ['North','South']*2
            steps.append(dict(action='ANSWER',answer='North' if tid in ('long','short') else 'South',
                samples=samples,input_tokens=60,output_tokens=5,search_calls=0))
            yield dict(question_id=dataset+':demo', question='Where was the author of Kite born?',
                       ground_truth='North',split='train',trajectory_id=tid,steps=steps)

if __name__ == '__main__':
    Path('examples/demo.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in demo()))
