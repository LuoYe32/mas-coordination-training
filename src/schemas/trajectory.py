"""Validate metadata and enforce consistent question-level partitions."""
from src.preparation.split import split

def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def validated(rows):
    questions, seen = {}, set()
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
        yield r, part
