import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from torch import nn
from torch.nn import functional as F

from features import load_tasks
from train import folds_for, metrics


class Neighborhood:
    def __init__(self, path, hops=None):
        data = np.load(path)
        self.roots = data['roots']
        self.center = data['center']
        self.feature = data['feature']
        self.node_type = data['type']
        self.edges = [(data[k], data[k + '_attr']) for k in ('in', 'out')]
        self.hops = hops

    def batch(self, roots, device):
        def make(x, dtype):
            return torch.from_numpy(x).to(device=device, dtype=dtype)

        i = self.center[roots]
        x = make(self.feature[i], torch.float32)
        group = make(self.node_type[i], torch.long)
        neighbors = []
        for indices, attr in self.edges:
            j = indices[roots]
            safe = j.clip(min=0)
            neighbors.append((make(self.feature[safe], torch.float32),
                              make(self.node_type[safe], torch.long),
                              make(attr[roots], torch.float32), make(j >= 0, torch.bool)))
        hops = None if self.hops is None else make(self.hops[roots], torch.float32)
        return x, group, neighbors, hops


class Aggregator(nn.Module):
    def __init__(self, width, edge_size, heads):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.edge = nn.Sequential(nn.Linear(edge_size, width // 2), nn.SiLU())
        self.weight = nn.Linear(width // 2, heads)
        self.message = nn.Linear(width // 2, width)

    def forward(self, center, neighbor, edges, mask):
        batch, size, width = neighbor.shape
        head_dim = width // self.heads
        q = self.query(center).reshape(batch, 1, self.heads, head_dim)
        k = self.key(neighbor).reshape(batch, size, self.heads, head_dim)
        context = self.edge(edges)
        affinity = (q * k).sum(-1) / head_dim ** .5 + self.weight(context)
        valid = mask.unsqueeze(-1)
        weight = affinity.masked_fill(~valid, -1e4).softmax(dim=1) * valid
        values = (self.value(neighbor) + self.message(context)).reshape(batch, size, self.heads, head_dim)
        attention = (weight.unsqueeze(-1) * values).sum(1).reshape(batch, width)
        length = mask.sum(1, keepdim=True).clamp(min=1)
        mean = (neighbor * valid).sum(1) / length
        strength = torch.log1p(mask.sum(1, keepdim=True))
        return torch.cat([attention, mean, strength], dim=1)


class Classifier(nn.Module):
    def __init__(self, features, edge_size, width, dropout, labels, hop_features=0):
        super().__init__()
        self.encoder = nn.Linear(features, width)
        self.encoder_alt = nn.Linear(features, width) if hop_features else None
        self.hops = nn.Sequential(nn.Linear(hop_features, width), nn.LayerNorm(width),
                                  nn.SiLU(), nn.Dropout(dropout)) if hop_features else None
        self.type_shift = nn.Embedding(2, width)
        self.norm = nn.LayerNorm(width)
        self.aggregators = nn.ModuleList(Aggregator(width, edge_size, 4) for _ in range(2))
        self.body = nn.Sequential(nn.Linear((5 + bool(hop_features)) * width + 2, width * 2), nn.LayerNorm(width * 2),
                                  nn.SiLU(), nn.Dropout(dropout), nn.Linear(width * 2, width),
                                  nn.SiLU(), nn.Dropout(dropout))
        self.head = nn.Linear(width, labels)
        self.dropout = nn.Dropout(dropout / 2)

    def encode(self, x, node_type):
        encoding = self.encoder(x)
        if self.encoder_alt is not None:
            encoding = torch.where(node_type.unsqueeze(-1) == 1, self.encoder_alt(x), encoding)
        return self.dropout(F.silu(self.norm(encoding + self.type_shift(node_type))))

    def forward(self, x, node_type, neighbors, hops):
        center = self.encode(x, node_type)
        values = [center]
        for aggregation, (other, group, edge, mask) in zip(self.aggregators, neighbors):
            values.append(aggregation(center, self.encode(other, group), edge, mask))
        if self.hops is not None:
            values.append(self.hops(hops))
        return self.head(self.body(torch.cat(values, dim=1)))


def iterate(x, size):
    for i in range(0, len(x), size):
        yield x[i:i + size]


def predict(model, graph, roots, target, device, indices, batch_size):
    model.eval()
    result = []
    with torch.inference_mode():
        for pos in iterate(indices, batch_size):
            batch, inv = np.unique(roots[pos], return_inverse=True)
            score = model(*graph.batch(batch, device)).cpu().numpy()
            result.append(score[inv, target[pos]])
    return np.concatenate(result)


def run(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    tasks = load_tasks(args.data)
    mask = tasks.y.notna().to_numpy()
    train, test = tasks[mask], tasks[~mask]
    y = train.y.to_numpy(np.float32)
    hops = None
    if args.two_hop:
        from kernel import rank_scale
        with np.load(args.cache / 'neighbors.npz') as data:
            graph_ids = data['roots']
        aggregates = pd.read_parquet(args.cache / 'features.parquet').set_index('index')
        aggregates = aggregates.loc[graph_ids].filter(regex='two_hop|edge_.*mean$')
        hops = rank_scale(aggregates.to_numpy(np.float32))
    graph = Neighborhood(args.cache / 'neighbors.npz', hops)
    ids = tasks['index'].to_numpy()
    roots = np.searchsorted(graph.roots, ids)
    if np.any(roots >= len(graph.roots)) or not np.array_equal(graph.roots[roots], ids):
        raise ValueError('Neighborhood cache does not match task nodes')
    codes, label_names = pd.factorize(tasks.label_type, sort=True)
    data = torch.from_numpy(y).to(device)
    train_labels, test_labels = codes[mask], codes[~mask]
    oof = np.full(len(train), np.nan)
    predictions, scores, epochs = [], [], []
    variant = 'attention2' if args.two_hop else 'attention'
    if args.fixed_epochs:
        variant += 'fixed'
    out = args.output / f'{variant}_{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    for fold, (keep, valid) in enumerate(folds_for(train, args.seed, args.folds)):
        rng = np.random.default_rng(args.seed + fold)
        torch.manual_seed(args.seed + fold)
        model = Classifier(graph.feature.shape[1], graph.edges[0][1].shape[-1],
                           args.width, args.dropout, len(label_names), 0 if hops is None else hops.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.015)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00008)
        keep_roots = roots[mask]
        best, best_epoch, saved = -1., 0, None
        prevalence = np.bincount(train_labels[keep], weights=y[keep], minlength=len(label_names))
        count = np.bincount(train_labels[keep], minlength=len(label_names))
        with torch.no_grad():
            model.head.bias.copy_(torch.from_numpy(logit((prevalence + 1) / (count + 2))).to(device))
        for epoch in range(args.fixed_epochs or args.epochs):
            model.train()
            for pos in iterate(rng.permutation(keep), args.batch):
                batch, inv = np.unique(keep_roots[pos], return_inverse=True)
                logits = model(*graph.batch(batch, device))[inv, train_labels[pos]]
                loss = F.binary_cross_entropy_with_logits(logits, data[pos])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.)
                optimizer.step()
            scheduler.step()
            if args.fixed_epochs:
                continue
            p = expit(predict(model, graph, keep_roots, train_labels, device, valid, args.batch))
            auc = metrics(y[valid], train.label_type.to_numpy()[valid], p)['auc']
            if auc > best:
                best, best_epoch, saved = auc, epoch, copy.deepcopy(model.state_dict())
            if epoch % 5 == 0:
                print(fold, epoch + 1, round(auc, 6), round(best, 6), flush=True)
            if epoch - best_epoch >= args.patience:
                break
        if saved is not None:
            model.load_state_dict(saved)
        else:
            best_epoch = args.fixed_epochs - 1
        oof[valid] = expit(predict(model, graph, keep_roots, train_labels, device, valid, args.batch))
        predictions.append(predict(model, graph, roots[~mask], test_labels, device,
                                   np.arange(len(test)), args.batch))
        summary = metrics(y[valid], train.label_type.to_numpy()[valid], oof[valid])
        scores.append(summary)
        epochs.append(best_epoch + 1)
        print(fold, best_epoch + 1, summary, flush=True)
    pd.DataFrame({'task_id': train.task_id, 'score': oof}).to_csv(out / 'oof.csv', index=False)
    pd.DataFrame({'task_id': test.task_id, 'score': expit(np.mean(predictions, axis=0))}).to_csv(out / 'test.csv', index=False)
    summary = {'variant': variant, 'seed': args.seed, 'epochs': epochs, 'folds': scores,
               'oof': metrics(y, train.label_type.to_numpy(), oof)}
    (out / 'metrics.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(summary['oof'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--cache', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--device', default='cpu')
    p.add_argument('--two-hop', action='store_true')
    p.add_argument('--width', type=int, default=64)
    p.add_argument('--batch', type=int, default=160)
    p.add_argument('--dropout', type=float, default=.23)
    p.add_argument('--epochs', type=int, default=32)
    p.add_argument('--patience', type=int, default=7)
    p.add_argument('--fixed-epochs', type=int, default=0)
    p.add_argument('--seed', type=int, default=314)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--threads', type=int, default=4)
    run(p.parse_args())
