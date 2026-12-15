"""Compare successful continuations of the same observable state."""
import hashlib
import json

from src.metrics.information_gain import entropy
from src.schemas.trajectory import require


def choose(group, strategy, seed):
    qid, sid = group[0]['question_id'], group[0]['state_id']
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
    return min(good, key=rank, default=None)
