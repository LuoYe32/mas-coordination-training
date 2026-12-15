"""Build visible prompts and score the completed branch at each decision."""
import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable

from src.metrics.accuracy import score
from src.metrics.information_gain import changes, state_metrics
from src.metrics.overhead import overhead
from src.schemas.trajectory import AskStep, Row, require, validated


def render(q, history, resources=None, max_asks=None):
    visible = dict(question=q, history=history)
    if resources is not None:
        require(isinstance(resources,list) and all(isinstance(x,str) and x.strip()
                for x in resources), 'resources must be a list of descriptions')
        visible['resources'] = resources
    if max_asks is not None:
        require(type(max_asks) is int and max_asks >= len(history), 'ASK budget exceeded')
        visible['remaining_asks'] = max_asks - len(history)
    return json.dumps(visible, ensure_ascii=False)


def group_candidates(rows: Iterable[Row], *, judge=None, resources=None, max_asks=None):
    states = defaultdict(list)
    for r, part in validated(rows):
        qid, tid, steps = r.question_id, r.trajectory_id, r.steps
        for field, default in [('resources', resources), ('max_asks', max_asks)]:
            if default is not None and getattr(r, field) is not None:
                require(getattr(r, field) == default, f'Conflicting {field} setting')
        available = r.resources if r.resources is not None else resources
        budget = r.max_asks if r.max_asks is not None else max_asks
        gold = r.ground_truth

        def evaluate(answer):
            em, f1 = score(answer, gold)
            confidence = None
            if judge and not em:
                confidence = judge(r.question, answer, gold)
            success = bool(em or (confidence is not None and confidence >= judge.threshold))
            return em, f1, confidence, success

        history, cost, calls, path = [], 0, 0, []
        for s in steps:
            tokens, searches = overhead(s)
            cost += tokens
            calls += searches
            prompt = render(r.question, history, available, budget)
            sub = None
            if isinstance(s, AskStep):
                value = s.query
                docs = [dict(id=d.id, text=d.text) for d in s.documents]
                sub = (json.dumps(dict(question=r.question, query=value, documents=docs),
                                  ensure_ascii=False), s.subagent_answer)
                history.append(dict(query=value, reply=s.subagent_answer))
            else:
                value = s.answer
            path.append((prompt, s.action + ': ' + value, sub, s.samples))
        em, f1, confidence, success = evaluate(r.final_answer)
        metrics = [state_metrics(t[-1], lambda x: evaluate(x)[-1]) for t in path]
        for i, (prompt, target, sub, samples) in enumerate(path):
            sid = hashlib.sha256(prompt.encode()).hexdigest()
            states[qid,sid].append(dict(question_id=qid, state_id=sid, trajectory_id=tid,
                action=steps[i].action, step=i, success=success, semantic_score=confidence,
                judge=getattr(judge, 'path', None), threshold=getattr(judge, 'threshold', None),
                **changes(metrics, i), split=part, em=em, f1=f1, tokens=cost, searches=calls, asks=len(history),
                prompt=prompt, target=target, sub=sub, samples=samples, final=path[-1][-1]))
    require(states, 'No trajectories')
    return states
