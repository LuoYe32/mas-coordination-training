import argparse
import json
from pathlib import Path

from src.preparation.sft import prepare


def main():
    p = argparse.ArgumentParser()
    p.add_argument('input', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--strategy', choices=['cost','ig','random'], default='ig')
    args = p.parse_args()
    with args.input.open() as f:
        audit, examples = prepare((json.loads(l) for l in f if l.strip()), args.strategy)
    args.output.mkdir(parents=True, exist_ok=False)
    def write(name, rows):
        with (args.output / (name+'.jsonl')).open('w') as f:
            for row in rows:
                print(json.dumps(row,ensure_ascii=False), file=f)
        print(name,len(rows))
    write('audit',audit)
    for (role,part), rows in examples.items():
        write(role+'_'+part,rows)
    print('selected states',sum(r['selected'] for r in audit))


if __name__ == '__main__':
    main()
