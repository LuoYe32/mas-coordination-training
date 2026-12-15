"""Compare successful continuations of the same observable state."""
import hashlib
import json

from src.schemas.trajectory import require


def choose(group, strategy, seed):
    qid, sid = group[0]['question_id'], group[0]['state_id']
    for c in group:
        require(c['samples'] == group[0]['samples'], 'Reuse probes at shared states')
        c['ig'] = c['ig_remaining']
        if strategy in ('ig','step','success_ig'):
            require(c['ig'] is not None, 'Missing probes for IG')
        if strategy == 'step':
            require(c['ig_action'] is not None, 'Missing next-state probes')
    good = [c for c in group if c['success']]
    if strategy == 'success_ig':
        good = [c for c in good if c['action']=='ANSWER' or
                (c['delta_p_remaining'] > 0 and c['ig'] > 0)]
    def rank(c):
        tie = hashlib.sha256(json.dumps([seed,qid,sid,c['trajectory_id']]).encode()).hexdigest()
        if strategy == 'random':
            return (tie,)
        gain = c['ig_action'] if strategy == 'step' else (
            c['ig'] if strategy in ('ig','success_ig') else 0)
        return (-gain, c['tokens'], c['searches'], tie)
    return min(good, key=rank, default=None)
