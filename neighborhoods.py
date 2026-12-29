import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from features import load_tasks, locations


def pad_edges(row, neighbor, edge, n, limit):
    ordered = np.argsort(row, kind='stable')
    row, neighbor, edge = row[ordered], neighbor[ordered], edge[ordered]
    counts = np.bincount(row, minlength=n)
    offsets = np.cumsum(counts) - counts
    slot = np.arange(len(row)) - offsets[row]
    if np.max(counts, initial=0) > limit:
        rng = np.random.default_rng(814)
        priority = rng.random(len(row))
        ordered = np.lexsort((priority, row))
        neighbor, edge = neighbor[ordered], edge[ordered]
    keep = slot < limit
    indices = np.full((n, min(limit, max(1, counts.max(initial=0)))), -1, np.int32)
    attributes = np.zeros((*indices.shape, edge.shape[1]), np.float16)
    indices[row[keep], slot[keep]] = neighbor[keep]
    attributes[row[keep], slot[keep]] = edge[keep]
    return indices, attributes


def build(data, cache):
    tasks = load_tasks(data)
    roots = np.unique(tasks['index'].to_numpy())
    table = pq.read_table(data / 'df_edges.parquet')
    src = table['index1'].to_numpy().astype(np.int32)
    dst = table['index2'].to_numpy().astype(np.int32)
    incoming, outgoing = locations(dst, roots), locations(src, roots)
    direct = (incoming >= 0) | (outgoing >= 0)
    attr = np.column_stack([table[c].to_numpy()[direct] for c in table.column_names if c.startswith('edge_feature_')])
    src, dst, incoming, outgoing = (v[direct] for v in (src, dst, incoming, outgoing))
    del table
    all_nodes = np.unique(np.concatenate([roots, src, dst]))
    x = np.load(cache / 'nodes.npy', mmap_mode='r')[all_nodes]
    group = x[:, 0].astype(np.int8)
    del x
    x = np.load(cache / 'nodes.npy', mmap_mode='r')[all_nodes, 1:]
    x = np.where(np.isfinite(x), x, np.nan)
    for node_type in (0, 1):
        mask = group == node_type
        part = x[mask]
        keep = np.isfinite(part).any(axis=0)
        values = part[:, keep]
        center = np.nanmedian(values, axis=0)
        scale = np.nanstd(values, axis=0).clip(.05)
        part[:, keep] = np.clip((values - center) / scale, -8, 8)
        x[mask] = part
    attr = np.nan_to_num(attr, nan=0, posinf=0, neginf=0).clip(-12, 12)
    arrays = {'roots': roots, 'center': np.searchsorted(all_nodes, roots),
              'feature': np.nan_to_num(x, nan=0).astype(np.float16), 'type': group}
    for key, row, other, limit in [('in', incoming, src, 32), ('out', outgoing, dst, 40)]:
        keep = (row >= 0) & (src != dst)
        arrays[key], arrays[key + '_attr'] = pad_edges(row[keep], np.searchsorted(all_nodes, other[keep]),
                                                     attr[keep], len(roots), limit)
    np.savez(cache / 'neighbors.npz', **arrays)
    print(len(all_nodes), {k: v.shape for k, v in arrays.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--cache', required=True, type=Path)
    args = parser.parse_args()
    build(args.data, args.cache)
