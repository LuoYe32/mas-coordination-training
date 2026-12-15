import argparse
import json
from pathlib import Path

from src.preparation.tasks import task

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
