import argparse
from pathlib import Path

from src.evaluation.browsecomp import run

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    run(args.source,args.output)
