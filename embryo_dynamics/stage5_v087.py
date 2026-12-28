"""Seal and evaluate the fixed v0.8.7 nine-arm E10.5 protocol."""
import argparse
import fcntl
import os
from pathlib import Path

from threadpoolctl import threadpool_limits
import torch

from .real_t1 import CODE
from .stage5 import THREADS
from .stage5_v087_predictions import generate
from .stage5_v087_protocol import EARLY, freeze
from .stage5_v087_score import report, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = dict(freeze=freeze, generate=generate, score=score, report=report)
    parser.add_argument('action', choices=actions)
    parser.add_argument('--output', type=Path, default=CODE / 'runs/v0.8.7-eval')
    parser.add_argument('--early-root', type=Path,
                        help=f'Preapproved stage 3 release root. Freeze default: {EARLY}. Later actions use the seal.')
    args = parser.parse_args()
    root = args.output.resolve()
    if args.action == 'freeze':
        root.mkdir(parents=True, exist_ok=True)
    # Lock the directory itself; acquiring the lock does not alter an unrelated output directory.
    fd = os.open(root, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'Another stage 5 action is running in {root}')
        for name in THREADS:
            os.environ[name] = '1'
        torch.set_num_threads(1)
        with threadpool_limits(limits=1):
            actions[args.action](root, args.early_root)
    finally:
        os.close(fd)


if __name__ == '__main__':
    main()
