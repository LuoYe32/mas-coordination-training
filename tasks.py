"""Normalize task metadata. Only question is visible to the orchestrator."""
import argparse
import json
from pathlib import Path


def task(row, corpus):
    if corpus == 'browsecomp-plus':
        qid, question = row['query_id'], row['query']
    else:
        qid, question = row['_id'], row['question']
    return dict(question_id=f'{corpus}:{qid}',question=question,ground_truth=row['answer'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('corpus',choices=['browsecomp-plus','hotpotqa'])
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    a = p.parse_args()
    with a.source.open() as f, a.output.open('x') as out:
        rows = json.load(f) if a.source.suffix=='.json' else map(json.loads,f)
        for row in rows:
            print(json.dumps(task(row,a.corpus),ensure_ascii=False),file=out)
