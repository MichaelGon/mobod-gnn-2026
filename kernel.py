import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.special import expit, logit, ndtri
from scipy.stats import rankdata

from features import load_tasks
from train import folds_for, metrics


PARTS = {
    'node': r'^node_f',
    'topology': r'^(in_degree|out_degree|(?:in|out)_(?:degree|edge))',
    'neighbor': r'^(?:in|out)_node_.*_(mean|std)$',
    'types': r'^(?:in|out)_type.*_(mean|std)$',
    'two_hop': r'^(?:in|out)_two_hop',
    'consensus': r'^(?:in|out)_consensus',
}


def rank_scale(x):
    z = np.zeros(x.shape, dtype=np.float32)
    for i, col in enumerate(x.T):
        keep = np.isfinite(col)
        n = keep.sum()
        if n > 10:
            r = ndtri((rankdata(col[keep]) - .5) / n)
            if r.std() > .06:
                z[keep, i] = r / max(r.std(), .25)
    return z


def kernel_for(x, rows, decay):
    z = rank_scale(x)
    if z.shape[1] == 0:
        return np.zeros((len(z), len(rows)), dtype=np.float32)
    r = z[rows]
    norm_all = np.einsum('ij,ij->i', z, z)
    norm_train = norm_all[rows]
    k = (z @ r.T) * (-2.0)
    k += norm_all[:, None]
    k += norm_train
    k = np.maximum(k, 0.)
    k *= -decay / max(z.shape[1], 1)
    np.exp(k, out=k)
    return k


def run(data, cache, output, seed, folds, regularization):
    tasks = load_tasks(data)
    roots = np.unique(tasks['index'].to_numpy())
    frame = pd.read_parquet(cache / 'features.parquet').set_index('index').loc[roots]
    agreement = pd.read_parquet(cache / 'agreement_features.parquet').set_index('index')
    frame = frame.join(agreement, validate='one_to_one')
    full_group = frame.node_f1.to_numpy(np.int8)
    labels = pd.factorize(tasks.label_type, sort=True)[0]
    ids = np.searchsorted(roots, tasks['index'])
    mask = tasks.y.notna().to_numpy()
    train, test = tasks[mask], tasks[~mask]
    n = len(train)
    y = train.y.to_numpy(np.float64)
    matrices = []
    for kind, pattern in PARTS.items():
        take = frame.filter(regex=pattern)
        matrices.append((kind, take.to_numpy(np.float32)))
    oof_logits = np.full(len(train), np.nan)
    pred = np.full((folds, len(test)), np.nan)
    splits = folds_for(train, seed, folds)
    for t in (0, 1):
        group_nodes = np.flatnonzero(full_group == t)
        subgroup = np.full(len(roots), -1, dtype=np.int32)
        subgroup[group_nodes] = np.arange(len(group_nodes))
        group_tasks = full_group[ids] == t
        for label in np.unique(labels):
            target = group_tasks & (labels == label)
            labeled = np.flatnonzero(target[:n])
            held = np.flatnonzero(target[n:])
            query = subgroup[ids[np.r_[labeled, n + held]]]
            kp = np.zeros((len(query), len(labeled)), dtype=np.float32)
            for key, x in matrices:
                xq = x[group_nodes]
                k = kernel_for(xq, subgroup[ids[labeled]], .65 if key == 'node' else .45)
                kp += k[query] * (2 if key == 'node' else 1)
                del k
            kp /= sum(2 if key == 'node' else 1 for key, _ in matrices)
            for fold, (keep, valid) in enumerate(splits):
                fit = np.flatnonzero(np.isin(labeled, keep))
                val = np.flatnonzero(np.isin(labeled, valid))
                z = y[labeled[fit]]
                prior = (z.sum() + 1.) / (len(z) + 2.)
                logits = logit(prior)
                a = kp[np.ix_(fit, fit)].astype(np.float64)
                a.flat[::len(fit) + 1] += regularization
                beta = solve(a, z - prior, assume_a='pos')
                adjustment = kp[:, fit] @ beta / (prior * (1 - prior))
                oof_logits[labeled[val]] = logits + adjustment[val]
                pred[fold, held] = logits + adjustment[len(labeled):]
        print('Finished node group', t, flush=True)
    oof = expit(oof_logits)
    test_scores = expit(pred.mean(axis=0))
    dst = output / f'kernel_{seed}'
    dst.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'task_id': train.task_id, 'score': oof}).to_csv(dst / 'oof.csv', index=False)
    pd.DataFrame({'task_id': test.task_id, 'score': test_scores}).to_csv(dst / 'test.csv', index=False)
    score = metrics(y, train.label_type.to_numpy(), oof)
    (dst / 'metrics.json').write_text(json.dumps({'oof': score, 'seed': seed,
                                                 'regularization': regularization}, indent=2) + '\n')
    print(score, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--cache', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--seed', type=int, default=314)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--regularization', type=float, default=2.0)
    args = p.parse_args()
    run(args.data, args.cache, args.output, args.seed, args.folds, args.regularization)
