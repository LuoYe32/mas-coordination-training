"""Produce role-specific targets without exposing the gold answer."""
from collections import defaultdict
from collections.abc import Iterable

from src.preparation.trajectory import group_candidates
from src.schemas.trajectory import Row, Trajectory, require
from src.selection.strategies import choose


def prepare(rows: Iterable[Row], strategy='ig', seed=42, *, judge=None, resources=None, max_asks=None):
    require(strategy in ('cost','ig','random','step','success_ig'), 'Unknown strategy')
    states = group_candidates(rows, judge=judge, resources=resources, max_asks=max_asks)
    audit, examples = [], defaultdict(list)
    for (qid,sid), group in sorted(states.items()):
        best = choose(group, strategy, seed)
        for c in group:
            audit.append({k:v for k,v in c.items() if k not in
                          ('samples','final','prompt','target','sub')} | {'selected':c is best})
        if best:
            for role, pair in [('orchestrator',(best['prompt'],best['target'])),('subagent',best['sub'])]:
                if pair:
                    examples[role,best['split']].append(dict(question_id=qid,state_id=sid,
                        prompt=pair[0],completion=pair[1]))
    return audit, examples


def next_turn(rollouts: Iterable[Row], strategy='ig', **options):
    """Choose the first action from K completed continuations of one shared history."""
    rows = [Trajectory.model_validate(r) for r in rollouts]
    require(rows and len({r.question_id for r in rows}) == 1, 'Expected one question')
    offsets = {r.prefix_length for r in rows}
    require(len(offsets)==1, 'Different prefix lengths')
    i = offsets.pop()
    require(all(r.steps[:i] == rows[0].steps[:i]
                for r in rows), 'Inconsistent history')
    audit,_ = prepare(rows,strategy,**options)
    current = [c for c in audit if c['step']==i]
    require(len({c['state_id'] for c in current}) == 1, 'Inconsistent resources or budget')
    winner = next((c for c in current if c['selected']),None)
    if winner is None:
        return None
    row = next(r for r in rows if r.trajectory_id==winner['trajectory_id'])
    return [s.model_dump(exclude_unset=True) for s in row.steps[:i+1]]
