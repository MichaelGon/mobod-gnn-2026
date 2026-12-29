import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix


def load_tasks(data):
    train = pd.read_csv(data / 'train.csv')
    test = pd.read_csv(data / 'test.csv')
    tasks = pd.concat([train, test], ignore_index=True)
    if tasks.task_id.duplicated().any() or tasks.duplicated(['index', 'label_type']).any():
        raise ValueError('Duplicate task')
    if not train.y.isin([0, 1]).all() or set(test['index']) & set(train['index']):
        raise ValueError('Unexpected label or split')
    return tasks


def load_nodes(path, path_cache):
    file = pq.ParquetFile(path)
    cols = [name for name in file.schema_arrow.names if name.startswith('node_feature_')]
    partial = path_cache.with_suffix('.partial.npy')
    result = np.lib.format.open_memmap(partial, mode='w+', dtype=np.float32,
                                      shape=(file.metadata.num_rows, len(cols)))
    start = 0
    for batch in file.iter_batches(batch_size=32768, columns=['index', *cols]):
        end = start + batch.num_rows
        ids = batch['index'].to_numpy(zero_copy_only=False)
        if not np.array_equal(ids, np.arange(start, end)):
            raise ValueError('Unexpected node order')
        for j, name in enumerate(cols):
            result[start:end, j] = batch[name].to_numpy(zero_copy_only=False)
        start = end
    result.flush()
    del result
    partial.replace(path_cache)
    return np.load(path_cache, mmap_mode='r')


def locations(ids, roots):
    pos = np.searchsorted(roots, ids)
    return np.where(roots[np.minimum(pos, len(roots) - 1)] == ids, pos, -1)


def adjacency(rows, cols, shape, weights=None):
    if weights is None:
        weights = np.ones(len(rows), dtype=np.float32)
    return csr_matrix((weights, (rows, cols)), shape=shape, dtype=np.float32)


def averages(matrix, values):
    count = matrix @ np.isfinite(values).astype(np.float32)
    clean = np.nan_to_num(values, nan=0, posinf=0, neginf=0)
    total = matrix @ clean
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)


def groups(values, row, n, prefix, names, with_extrema=False):
    order = np.argsort(row, kind='stable')
    row = row[order]
    values = values[order]
    ids, starts, counts = np.unique(row, return_index=True, return_counts=True)
    out = {prefix + '_count': np.bincount(row, minlength=n).astype(np.float32)}
    if not len(ids):
        return out
    for name, vector in zip(names, values.T):
        mask = np.isfinite(vector)
        x = np.where(mask, vector, 0).astype(np.float64)
        count = np.add.reduceat(mask.astype(np.int32), starts)
        total = np.add.reduceat(x, starts)
        mean = np.divide(total, count, out=np.full(len(ids), np.nan), where=count > 0)
        variance = np.add.reduceat(x * x, starts) / np.maximum(count, 1) - mean * mean
        results = [('mean', mean), ('std', np.sqrt(np.maximum(variance, 0)))]
        if with_extrema:
            results.extend([('min', np.minimum.reduceat(np.where(mask, vector, np.inf), starts)),
                            ('max', np.maximum.reduceat(np.where(mask, vector, -np.inf), starts))])
        for stat, val in results:
            column = np.full(n, np.nan, dtype=np.float32)
            column[ids] = np.where(count > 0, val, np.nan)
            out[f'{prefix}_{name}_{stat}'] = column
    return out


def spread(roots, src, dst, nodes):
    incoming = locations(dst, roots)
    outgoing = locations(src, roots)
    n = len(roots)
    neighbor_ids = np.unique(np.concatenate([src[incoming >= 0], dst[outgoing >= 0]]))
    idx = np.union1d(roots, neighbor_ids)
    row_layer = locations(dst, idx)
    mask = (row_layer >= 0) & (src != dst)
    layer = adjacency(row_layer[mask], src[mask], (len(idx), len(nodes)))
    hops = {}
    for key, row, other in [('in', incoming, src), ('out', outgoing, dst)]:
        allowed = (row >= 0) & (src != dst)
        r, o = row[allowed], other[allowed]
        a = adjacency(r, np.searchsorted(idx, o), (n, len(idx)))
        hops[key] = a
    second_hop = {key: {} for key in hops}
    for start in range(1, nodes.shape[1], 16):
        end = min(start + 16, nodes.shape[1])
        first = averages(layer, nodes[:, start:end])
        for key, a in hops.items():
            second = averages(a, first)
            for k, s in enumerate(second.T, start + 1):
                second_hop[key][f'{key}_two_hop_{k}'] = s
    return incoming, outgoing, second_hop


def neighbor_features(prefix, row, other, edge, nodes, indegree, outdegree, n):
    node_values = nodes[other]
    node_names = [f'f{i}' for i in range(1, nodes.shape[1] + 1)]
    edge_names = [f'e{i}' for i in range(edge.shape[1])]
    out = groups(edge, row, n, prefix + '_edge', edge_names, True)
    out.update(groups(node_values, row, n, prefix + '_node', node_names, True))
    degrees = np.column_stack([np.log1p(indegree[other]), np.log1p(outdegree[other])])
    out.update(groups(degrees, row, n, prefix + '_degree', ('in', 'out'), True))
    for group in (0, 1):
        take = node_values[:, 0] == group
        out.update(groups(node_values[take, 1:], row[take], n,
                          f'{prefix}_type{group}', node_names[1:]))
    for j in (0, 1):
        take = edge[:, j] > 0
        out.update(groups(node_values[take, 1:], row[take], n,
                          f'{prefix}_flag{j}', node_names[1:]))
    return out


def build(data, cache):
    cache.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(data)
    roots = np.unique(tasks['index'].to_numpy())
    raw_nodes = cache / 'nodes.npy'
    expected_rows = pq.ParquetFile(data / 'df_nodes.parquet').metadata.num_rows
    nodes = (np.load(raw_nodes, mmap_mode='r') if raw_nodes.exists()
             else load_nodes(data / 'df_nodes.parquet', raw_nodes))
    if len(nodes) != expected_rows:
        raise ValueError('Cached node count differs from source')
    print('nodes', nodes.shape, flush=True)
    table = pq.read_table(data / 'df_edges.parquet')
    src = table['index1'].to_numpy().astype(np.int32)
    dst = table['index2'].to_numpy().astype(np.int32)
    if min(src.min(), dst.min()) < 0 or max(src.max(), dst.max()) >= len(nodes):
        raise ValueError('Invalid edge endpoint')
    edges = np.column_stack([table[c].to_numpy() for c in table.column_names if c.startswith('edge_feature_')])
    del table
    indegree, outdegree = (np.bincount(a, minlength=len(nodes)) for a in (dst, src))
    x = {f'node_f{i}': v for i, v in enumerate(nodes[roots].T, 1)}
    x.update(in_degree=indegree[roots], out_degree=outdegree[roots])
    incoming, outgoing, second = spread(roots, src, dst, nodes)
    for key, row, other in [('in', incoming, src), ('out', outgoing, dst)]:
        keep = (row >= 0) & (src != dst)
        print(key, int(keep.sum()), flush=True)
        x.update(neighbor_features(key, row[keep], other[keep], edges[keep], nodes,
                                   indegree, outdegree, len(roots)))
        x.update(second[key])
    frame = pd.DataFrame(x).astype(np.float32)
    frame.insert(0, 'index', roots)
    usable = frame.nunique(dropna=False) > 1
    frame = frame.loc[:, usable]
    output = cache / 'features.parquet'
    frame.to_parquet(output, index=False)
    print('features', frame.shape, output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--cache', required=True, type=Path)
    args = parser.parse_args()
    build(args.data, args.cache)
