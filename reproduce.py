import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent


def run(script, *args, threads):
    env = os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        env[key] = str(threads)
    subprocess.run([sys.executable, str(HERE / script), *map(str, args)], check=True, env=env)


def main(args):
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    cache = work / 'cache'
    runs = work / 'runs'
    data = args.data.resolve()
    common = ['--data', data, '--cache', cache]
    run('features.py', *common, threads=3)
    run('neighborhoods.py', *common, threads=2)
    run('agreement.py', '--cache', cache, threads=3)
    plan = HERE / 'ensemble.json'
    for seed in json.loads(plan.read_text())['seeds']:
        opts = [*common, '--output', runs, '--seed', seed]
        run('train.py', *opts, '--variant', 'local', '--threads', 4, threads=2)
        run('selected_trees.py', *opts, '--threads', 4, threads=2)
        run('kernel.py', *opts, '--regularization', 2, threads=3)
        neural = [*opts, '--width', 48, '--batch', 256, '--epochs', 24,
                  '--fixed-epochs', 4, '--threads', 4]
        run('neural.py', *neural, threads=3)
        run('neural.py', *neural, '--two-hop', threads=3)
    run('submission.py', '--config', plan, '--data', data, '--runs', runs,
        '--output', args.output.resolve(), threads=1)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--work', required=True, type=Path)
    p.add_argument('--output', type=Path, default=Path('submission.csv'))
    main(p.parse_args())
