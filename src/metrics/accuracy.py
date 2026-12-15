import re
import string
from collections import Counter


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
