"""Build visible prompts and score the completed branch at each decision."""
import hashlib
import json
from collections import defaultdict

from src.metrics.accuracy import score
from src.metrics.overhead import overhead
from src.schemas.trajectory import require, validated


def render(q, history):
    return json.dumps({'question': q, 'history': history}, ensure_ascii=False)



def group_candidates(rows):
    states = defaultdict(list)
    for r, part in validated(rows):
        qid, tid, steps = r['question_id'], r['trajectory_id'], r['steps']
        history, cost, calls, path = [], 0, 0, []
        for i, s in enumerate(steps):
            end = i == len(steps)-1
            require(s['action'] == ('ANSWER' if end else 'ASK'), 'Expected ASK* ANSWER')
            tokens, searches = overhead(s)
            cost += tokens
            calls += searches
            value = s['answer' if end else 'query']
            require(isinstance(value,str) and value.strip(), 'Empty decision')
            prompt = render(r['question'], history)
            sub = None
            if not end:
                docs, reply = s['documents'], s['subagent_answer']
                require(isinstance(docs,list) and all(isinstance(d['text'],str) and 'id' in d for d in docs)
                        and isinstance(reply,str) and reply.strip(), 'Invalid subagent turn')
                sub = (json.dumps(dict(question=r['question'], query=value, documents=[
                    dict(id=d['id'], text=d['text']) for d in docs]), ensure_ascii=False), reply)
                history.append(dict(query=value, reply=reply))
            path.append((prompt, s['action'] + ': ' + value, sub, s.get('samples')))
        em, f1 = score(steps[-1]['answer'], r['ground_truth'])
        for i, (prompt, target, sub, samples) in enumerate(path):
            sid = hashlib.sha256(prompt.encode()).hexdigest()
            states[qid,sid].append(dict(question_id=qid, state_id=sid, trajectory_id=tid,
                split=part, em=em, f1=f1, tokens=cost, searches=calls, asks=len(history),
                prompt=prompt, target=target, sub=sub, samples=samples, final=path[-1][-1]))
    require(states, 'No trajectories')
    return states
