import math
from collections import Counter
from .accuracy import norm


def entropy(samples):
    if not isinstance(samples, list) or len(samples) < 2 or not all(norm(x) for x in samples):
        raise ValueError('Expected >=2 nonempty answer probes per state')
    return math.log2(len(samples)) - sum(
        n * math.log2(n) for n in Counter(map(norm, samples)).values()) / len(samples)
