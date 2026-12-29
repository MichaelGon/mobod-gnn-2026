import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from features import load_tasks


RUNS = {
    'node': ('cat', 5, 550),
    'base': ('cat', 5, 650),
    'deep': ('cat', 7, 650),
    'leaf': ('lgb', 15, 450),
    'local': ('lgb', 9, 400),
    'robust': ('lgb', 9, 400),
    'short': ('cat', 4, 750),
}


def frame_for(tasks, cache, variant):
    data = pd.read_parquet(cache / 'features.parquet')
    if variant == 'node':
        data = data.loc[:, ['index', *data.columns[data.columns.str.startswith('node_')]]]
    if variant in ('local', 'robust', 'short'):
        data = data.loc[:, ~data.columns.str.contains('two_hop|_flag|_type')]
    data = data.loc[:, ~data.columns.str.match(r'(out|in)_node_f\d+_(min|max)$')]
    if variant in ('robust', 'short'):
        extra = pd.read_parquet(cache / 'agreement_features.parquet')
        data = data.merge(extra, on='index', validate='one_to_one')
    data = tasks[['index', 'label_type']].merge(data, on='index', how='left', validate='many_to_one')
    labels = data.pop('label_type').str[-1].astype(np.int32)
    data = data.drop(columns='index')
    columns = {'task': labels.to_numpy(np.float32)}
    for label in sorted(labels.unique()):
        columns[f'task_{label}'] = (labels == label).to_numpy(np.float32)
    return pd.concat([pd.DataFrame(columns), data], axis=1).to_numpy(dtype=np.float32)


def folds_for(train, seed, n_folds):
    strata = train.label_type.astype(str) + '_' + train.y.astype(int).astype(str)
    split = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)
    return list(split.split(train, strata, train['index']))


def make_model(variant, seed, threads):
    family, size, iterations = RUNS[variant]
    if family == 'cat':
        return CatBoostClassifier(iterations=iterations, learning_rate=.035, depth=size,
                                  l2_leaf_reg=6, rsm=.55, random_seed=seed, verbose=False,
                                  thread_count=threads, allow_writing_files=False, border_count=64)
    return LGBMClassifier(n_estimators=iterations, learning_rate=.03, num_leaves=size,
                          max_bin=63, min_child_samples=35, colsample_bytree=.5, subsample=.85,
                          subsample_freq=1, reg_alpha=.1, reg_lambda=6, verbosity=-1,
                          n_jobs=threads, random_state=seed)


def metrics(y, task, pred):
    return {'auc': float(roc_auc_score(y, pred)),
            **{name: float(roc_auc_score(y[task == name], pred[task == name]))
               for name in sorted(set(task))}}


def run(data, cache, output, variant, seed, n_folds, threads):
    tasks = load_tasks(data)
    mask = tasks.y.notna().to_numpy()
    train, test = tasks[mask], tasks[~mask]
    y = train.y.to_numpy(np.int8)
    labels = train.label_type.to_numpy()
    x = frame_for(tasks, cache, variant)
    x_train, x_test = x[mask], x[~mask]
    del x
    oof = np.full(len(train), np.nan)
    predictions = []
    checkpoints = []
    out = output / f'{variant}_{seed}'
    out.mkdir(parents=True, exist_ok=True)
    for fold, (keep, valid) in enumerate(folds_for(train, seed, n_folds)):
        model = make_model(variant, seed + fold, threads)
        model.fit(x_train[keep], y[keep])
        oof[valid] = model.predict_proba(x_train[valid])[:, 1]
        predictions.append(logit(np.clip(model.predict_proba(x_test)[:, 1], 1e-6, 1 - 1e-6)))
        score = metrics(y[valid], labels[valid], oof[valid])
        checkpoints.append(score)
        print(variant, seed, fold, json.dumps(score), flush=True)
    pred = expit(np.mean(predictions, axis=0))
    pd.DataFrame({'task_id': train.task_id, 'score': oof}).to_csv(out / 'oof.csv', index=False)
    pd.DataFrame({'task_id': test.task_id, 'score': pred}).to_csv(out / 'test.csv', index=False)
    summary = {'variant': variant, 'seed': seed, 'folds': checkpoints,
               'oof': metrics(y, labels, oof), 'columns': x_train.shape[1]}
    (out / 'metrics.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary['oof']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--variant', choices=RUNS, default='base')
    parser.add_argument('--seed', type=int, default=314)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    run(args.data, args.cache, args.output, args.variant, args.seed, args.folds, args.threads)
