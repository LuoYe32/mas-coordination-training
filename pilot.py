"""Replay direct vs one fixed helper call. No network or gold-conditioned generation."""
import argparse
import json
import re
import math
from collections import Counter
from pathlib import Path
from pipeline import norm, prepare, split, entropy, score

# Same passage construction and retrieval as negotiation-agent/tools/ig1.py
WORD = re.compile(r"\w+", re.UNICODE)


def tokens(s):
    return [w for w in WORD.findall(s.lower()) if len(w) > 1]


def chunks(docs, size=1000):
    out = []
    for d in docs:
        text = re.sub(r"\s+", " ", d["text"]).strip()
        for i in range(0, len(text), size):
            out.append(text[i:i + size])
    return out


def bm25(query, passages, k=8, k1=1.2, b=0.75):
    docs = [tokens(p) for p in passages]
    if not docs:
        return []
    avg = sum(map(len, docs)) / len(docs)
    df = Counter(w for d in docs for w in set(d))
    n = len(docs)
    q = set(tokens(query))
    scores = []
    for i, d in enumerate(docs):
        tf = Counter(d)
        s = 0.0
        for w in q:
            if tf[w]:
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / avg))
        scores.append((s, i))
    return [passages[i] for _, i in sorted(scores, reverse=True)[:k]]


def load(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def write(path, rows):
    with path.open('x') as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)


def replay(t, msg, states):
    qid = 'browsecomp-plus:' + str(t['query_id'])
    q = t['query']
    gold = t['answer']
    if list(states['raw'])[:2] != ['0','H'] or states['id'] != msg['id']:
        raise ValueError('Unexpected IG-2 ordering')
    docs = bm25(q,chunks(t['gold_docs']+t['evidence_docs']+t['negative_docs']))
    if len(docs) != msg['n_seen']['H'] or not msg['messages']['H'].strip():
        raise ValueError('Missing helper evidence')
    u = msg['usage'][0]
    probes = {}
    rows = []
    info = dict(question_id=qid, split=split(qid))
    for k in ('0','H'):
        answers = states['raw'][k]
        if len(answers)!=20:
            raise ValueError('Expected 20 draws')
        probes[k] = [a if a and norm(a) else 'INVALIDPROBE' for a in answers[5:]]
        info[k+'_invalid'] = probes[k].count('INVALIDPROBE')
        info[k+'_entropy'] = entropy(probes[k])
        info[k+'_hits'] = sum(score(a or '',gold)[0] for a in answers[:5])
        info[k+'_valid'] = sum(bool(a and norm(a)) for a in answers[:5])
        for i,a in enumerate(answers[:5]):
            if not a or not norm(a):
                continue
            v = states['usage'][i + (20 if k=='H' else 0)]
            steps = []
            if k=='H':
                steps.append(dict(action='ASK',query=q,documents=[
                    dict(id=str(j),text=d) for j,d in enumerate(docs,1)],
                    subagent_answer=msg['messages']['H'],samples=probes['0'],
                    input_tokens=u['prompt'],output_tokens=u['completion'],search_calls=1))
            steps.append(dict(action='ANSWER',answer=a,samples=probes[k],
                              input_tokens=v['prompt'],output_tokens=v['completion'],search_calls=0))
            rows.append(dict(question_id=qid,question=q,ground_truth=gold,split=split(qid),
                             trajectory_id=f'{k}-{i}',steps=steps))
    info['gain']=info['0_entropy']-info['H_entropy']
    return rows,info


def run(source,out):
    cache=source/'outputs/info'
    def main_set(name):
        data={str(r['id']):r for r in load(cache/name) if r['set']=='main'}
        if len(data)!=150:
            raise ValueError('Expected 150 main questions')
        return data
    messages=main_set('ig1_runs.jsonl')
    states=main_set('ig2_states.jsonl')
    out.mkdir(parents=True, exist_ok=False)
    rows, stats = [], {}
    for t in load(source/'external/browsecomp-plus/ig1_tasks.jsonl'):
        if t['set']!='main':
            continue
        key=str(t['query_id'])
        branches,info=replay(t,messages[key],states[key])
        rows.extend(branches)
        stats[info['question_id']]=info
    if len(stats)!=150:
        raise ValueError('Question count mismatch')
    write(out/'trajectories.jsonl',rows)
    summary = dict(questions=len(stats), valid_candidates=len(rows),
                   invalid_probes=sum(x['0_invalid']+x['H_invalid'] for x in stats.values()))
    for mode in ['cost','ig']:
        audit,examples=prepare(rows,mode)
        folder=out/mode
        folder.mkdir()
        write(folder/'audit.jsonl',audit)
        for (role,part),items in examples.items():
            write(folder/f'{role}_{part}.jsonl',items)
        summary[mode]={f'{r}_{p}':len(ex) for (r,p),ex in examples.items()}
        roots={r['question_id']:r['state_id'] for r in reversed(audit)}
        for r in audit:
            key=r['question_id']
            if r['selected'] and r['state_id']==roots[key]:
                stats[key][mode]='ASK' if r['asks'] else 'ANSWER'
                stats[key][mode+'_tokens']=r['tokens']
    values=list(stats.values())
    for x in values:
        for mode in ('cost','ig'):
            expected=x['0_hits'] or x['H_hits']
            if bool(expected)!=(mode in x):
                raise ValueError('Selection mismatch')
    summary['availability']=Counter(('both' if x['0_hits'] else 'helper_only') if x['H_hits']
                                    else ('direct_only' if x['0_hits'] else 'neither') for x in values)
    summary['transitions']=Counter(x.get('cost','skip')+' -> '+x.get('ig','skip') for x in values)
    summary['hits_out_of_750']={k:sum(x[k+'_hits'] for x in values) for k in ('0','H')}
    summary['selected_tokens']={m:sum(x.get(m+'_tokens',0) for x in values) for m in ('cost','ig')}
    write(out/'questions.jsonl',values)
    report=json.dumps(summary,indent=2)
    (out/'summary.json').write_text(report+'\n')
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    run(args.source,args.output)
