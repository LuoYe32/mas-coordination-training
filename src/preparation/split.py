import hashlib


def split(qid):
    bucket = int(hashlib.sha256(qid.encode()).hexdigest(), 16) % 100
    return 'train' if bucket < 80 else 'validation' if bucket < 90 else 'test'
