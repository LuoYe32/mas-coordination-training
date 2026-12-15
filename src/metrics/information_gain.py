import math
from collections import Counter
from .accuracy import norm


def entropy(samples):
    if not isinstance(samples, list) or len(samples) < 2 or not all(norm(x) for x in samples):
        raise ValueError('Expected >=2 nonempty answer probes per state')
    return math.log2(len(samples)) - sum(
        n * math.log2(n) for n in Counter(map(norm, samples)).values()) / len(samples)


def state_metrics(samples, correct):
    if samples is None:
        return None, None
    h = entropy(samples)
    return h, sum(correct(x) for x in samples) / len(samples)


def changes(metrics, i):
    """Incoming transition, outgoing transition and remaining branch."""
    h, p = metrics[i]
    result = dict(entropy=h, p_correct=p)
    for label, j in [('step', i-1), ('action', min(i+1,len(metrics)-1)),
                     ('remaining',len(metrics)-1), ('total',len(metrics)-1)]:
        a,b = (j,i) if label=='step' else (0 if label=='total' else i,j)
        ha,pa = metrics[a]
        hb,pb = metrics[b]
        valid = a>=0 and ha is not None and hb is not None
        result['ig_'+label] = ha-hb if valid else None
        result['delta_p_'+label] = pb-pa if valid else None
    return result
