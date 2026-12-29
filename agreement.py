import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from features import groups


def normalized(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def segmented_sum(row, values, n):
    out = np.zeros((n, values.shape[1]), dtype=np.float32)
    np.add.at(out, row, values)
    return out


def compute(graph):
    x = graph['feature'].astype(np.float32)
    kind = graph['type']
    n = len(graph['roots'])
    rng = np.random.default_rng(42)
    vectors = np.zeros((len(x), 2, 24), dtype=np.float32)
    for t in (0, 1):
        indices = np.flatnonzero(kind == t)
        cols = np.flatnonzero(x[indices[:min(len(indices), 4096)]].std(axis=0) > .005)
        sample = rng.choice(indices, min(len(indices), 16000), replace=False)
        for b, columns in enumerate(np.array_split(cols, 2)):
            count = min(vectors.shape[-1], len(columns), len(sample))
            transform = PCA(count, random_state=42, svd_solver='randomized')
            transform.fit(x[np.ix_(sample, columns)])
            vectors[indices, b, :count] = normalized(transform.transform(x[np.ix_(indices, columns)]))
    output = dict(index=graph['roots'])
    for direction in ('in', 'out'):
        iy = graph[direction]
        row, slot = np.where(iy >= 0)
        neighbor = iy[row, slot]
        edge = graph[direction + '_attr'][row, slot].astype(np.float32)
        node_type = kind[neighbor]
        for t in (0, 1):
            keep = node_type == t
            r, j, e = row[keep], neighbor[keep], edge[keep]
            v = vectors[j]
            coef = np.ones(len(j), dtype=np.float32) + .5 * (e[:, 0] + e[:, 1])
            similarity = np.empty((len(j), 2), dtype=np.float32)
            for b in range(2):
                vi = v[:, b, :]
                weighted = coef[:, None] * vi
                other = segmented_sum(r, weighted, n)[r] - weighted
                similarity[:, b] = np.einsum('ij,ij->i', vi, normalized(other))
            weight = np.exp(2.5 * similarity.mean(axis=1)).astype(np.float32)
            denom = np.bincount(r, weights=weight, minlength=n).astype(np.float32)
            center = graph['center'][r]
            affinity = np.einsum('ibk,ibk->ib', vectors[center], v)
            affinity[kind[center] != t] = np.nan
            prefix = f'{direction}_consensus_{t}'
            output.update(groups(np.column_stack([similarity, affinity, weight]), r, n, prefix,
                                 ['peer_a', 'peer_b', 'center_a', 'center_b', 'weight'], True))
            pooled = np.column_stack([x[j], e])
            valid = denom > 0
            total = segmented_sum(r, pooled * weight[:, None], n)
            robust = np.full_like(total, np.nan)
            robust[valid] = total[valid] / denom[valid, None]
            for i, col in enumerate(robust.T):
                if np.nanstd(col) > .001:
                    output[f'{prefix}_avg_{i}'] = col
    return pd.DataFrame(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', required=True, type=Path)
    args = parser.parse_args()
    with np.load(args.cache / 'neighbors.npz') as data:
        frame = compute(data)
    frame.to_parquet(args.cache / 'agreement_features.parquet', index=False)
    print(frame.shape, flush=True)
