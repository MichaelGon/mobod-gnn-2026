import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.special import expit

from features import load_tasks
from feature_selection import choose, prepare
from train import folds_for, metrics


def run(args):
    tasks = load_tasks(args.data)
    observed = tasks.y.notna().to_numpy()
    train, test = tasks[observed], tasks[~observed]
    y = train.y.to_numpy(np.int8)
    label = pd.factorize(tasks.label_type, sort=True)[0]
    frame = prepare(tasks, args.cache)
    kind = frame.node_f1.to_numpy(np.int8)
    node_columns = np.flatnonzero(frame.columns.str.startswith('node_'))
    graph_columns = np.flatnonzero(~frame.columns.str.startswith('node_'))
    x = frame.to_numpy(dtype=np.float32)
    oof = np.full(len(train), np.nan)
    test_scores = np.full((args.folds, len(test)), np.nan)
    for i, (fit, valid) in enumerate(folds_for(train, args.seed, args.folds)):
        for g in (0, 1):
            keep = fit[kind[fit] == g]
            val = valid[kind[valid] == g]
            query = np.flatnonzero(kind[len(train):] == g) + len(train)
            scores = choose(x, keep, y, label)
            subset = graph_columns[np.argsort(scores[graph_columns])[-args.features:]]
            q = np.r_[node_columns, subset]
            features = np.column_stack([label, np.eye(4)[label], x[:, q]]).astype(np.float32)
            model = LGBMClassifier(n_estimators=650, learning_rate=.027, num_leaves=7,
                                   max_bin=47, min_child_samples=35, reg_lambda=14,
                                   colsample_bytree=.52, subsample=.86, subsample_freq=1,
                                   n_jobs=args.threads, verbosity=-1, random_state=args.seed + i)
            model.fit(features[keep], y[keep])
            oof[val] = model.predict(features[val], raw_score=True)
            test_scores[i, query - len(train)] = model.predict(features[query], raw_score=True)
        print(i, metrics(y[valid], label[valid], oof[valid]), flush=True)
    out = args.output / f'selected_{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'task_id': train.task_id, 'score': expit(oof)}).to_csv(out / 'oof.csv', index=False)
    pd.DataFrame({'task_id': test.task_id, 'score': expit(test_scores.mean(0))}).to_csv(out / 'test.csv', index=False)
    score = metrics(y, train.label_type.to_numpy(), oof)
    (out / 'metrics.json').write_text(json.dumps({'oof': score, 'seed': args.seed,
                                                 'selected_graph': args.features}, indent=2) + '\n')
    print(score, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--cache', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--seed', type=int, default=314)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--features', type=int, default=180)
    p.add_argument('--threads', type=int, default=4)
    run(p.parse_args())
