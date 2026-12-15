"""Offline selection over completed rollouts from shared decision states."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import string


def norm(s):
    s = s.lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())


def score(answer, gold):
    a, b = norm(answer), norm(gold)
    if not b:
        raise ValueError('Empty normalized gold')
    em = int(a == b)
    if not em and {a, b} & {'yes', 'no', 'noanswer'}:
        return em, 0.
    common = Counter(a.split()) & Counter(b.split())
    return em, 2 * common.total() / (len(a.split()) + len(b.split()))


def entropy(samples):
    if not isinstance(samples, list) or len(samples) < 2 or not all(norm(x) for x in samples):
        raise ValueError('Expected >=2 nonempty answer probes per state')
    return math.log2(len(samples)) - sum(
        n * math.log2(n) for n in Counter(map(norm, samples)).values()) / len(samples)


def split(qid):
    bucket = int(hashlib.sha256(qid.encode()).hexdigest(), 16) % 100
    return 'train' if bucket < 80 else 'validation' if bucket < 90 else 'test'


def render(q, history):
    return json.dumps({'question': q, 'history': history}, ensure_ascii=False)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def prepare(rows, strategy='ig', seed=42):
    states, questions, seen = defaultdict(list), {}, set()
    for r in rows:
        qid, tid, steps = r['question_id'], r['trajectory_id'], r['steps']
        require(all(isinstance(x, str) and x.strip() for x in
                    (qid, tid, r['question'], r['ground_truth'])), 'Invalid metadata')
        part = r.get('split', split(qid))
        meta = (part, r['question'], r['ground_truth'])
        require(part in ('train','validation','test') and questions.setdefault(qid, meta) == meta,
                'Inconsistent question or split')
        require((qid, tid) not in seen and steps, 'Duplicate or empty trajectory')
        seen.add((qid, tid))
        history, cost, calls, path = [], 0, 0, []
        for i, s in enumerate(steps):
            end = i == len(steps)-1
            require(s['action'] == ('ANSWER' if end else 'ASK'), 'Expected ASK* ANSWER')
            for key in ('input_tokens','output_tokens','search_calls'):
                require(type(s[key]) is int and s[key] >= 0, 'Invalid overhead')
            cost += s['input_tokens'] + s['output_tokens']
            calls += s['search_calls']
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
    audit, examples = [], defaultdict(list)
    for (qid,sid), group in sorted(states.items()):
        for c in group:
            require(c['samples'] == group[0]['samples'], 'Reuse probes at shared states')
            if c['samples'] is None or c['final'] is None:
                require(strategy != 'ig', 'Missing probes for IG')
                c['ig'] = None
            else:
                require(len(c['samples']) == len(c['final']), 'Different probe counts')
                c['ig'] = entropy(c['samples']) - entropy(c['final'])
        good = [c for c in group if c['em']]
        def rank(c):
            tie = hashlib.sha256(json.dumps([seed,qid,sid,c['trajectory_id']]).encode()).hexdigest()
            if strategy == 'random':
                return (tie,)
            return (-(c['ig'] if strategy == 'ig' else 0), c['tokens'], c['searches'], tie)
        best = min(good, key=rank, default=None)
        for c in group:
            audit.append({k:v for k,v in c.items() if k not in
                          ('samples','final','prompt','target','sub')} | {'selected':c is best})
        if best:
            for role, pair in [('orchestrator',(best['prompt'],best['target'])),('subagent',best['sub'])]:
                if pair:
                    examples[role,best['split']].append(dict(question_id=qid,state_id=sid,
                        prompt=pair[0],completion=pair[1]))
    return audit, examples


def main():
    p = argparse.ArgumentParser()
    p.add_argument('input', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--strategy', choices=['cost','ig','random'], default='ig')
    args = p.parse_args()
    with args.input.open() as f:
        audit, examples = prepare((json.loads(l) for l in f if l.strip()), args.strategy)
    args.output.mkdir(parents=True, exist_ok=False)
    def write(name, rows):
        with (args.output / (name+'.jsonl')).open('w') as f:
            for row in rows:
                print(json.dumps(row,ensure_ascii=False), file=f)
        print(name,len(rows))
    write('audit',audit)
    for (role,part), rows in examples.items():
        write(role+'_'+part,rows)
    print('selected states',sum(r['selected'] for r in audit))


if __name__ == '__main__':
    main()


def next_turn(rollouts, strategy='ig'):
    """Choose the first action from K completed continuations of one shared history."""
    rows = list(rollouts)
    require(rows and len({r['question_id'] for r in rows}) == 1, 'Expected one question')
    offsets = {r.get('prefix_length',0) for r in rows}
    require(len(offsets)==1, 'Different prefix lengths')
    i = offsets.pop()
    require(all(0 <= i < len(r['steps']) and r['steps'][:i] == rows[0]['steps'][:i]
                for r in rows), 'Inconsistent history')
    audit,_ = prepare(rows,strategy)
    sid = audit[i]['state_id']
    winner = next((c for c in audit if c['state_id']==sid and c['selected']),None)
    if winner is None:
        return None
    row = next(r for r in rows if r['trajectory_id']==winner['trajectory_id'])
    return row['steps'][:i+1]
