import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score


def load_scores(path, key):
    frame = pd.read_csv(path)
    if list(frame.columns) != ['task_id', 'score'] or frame.task_id.duplicated().any():
        raise ValueError(f'Invalid columns or duplicated task_id in {path}')
    if set(frame.task_id) != set(key):
        raise ValueError(f'Task IDs do not match in {path}')
    prob = frame.set_index('task_id').loc[key, 'score'].to_numpy()
    if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise ValueError(f'Invalid probability in {path}')
    return logit(prob.clip(1e-6, 1 - 1e-6))


def combine(plan, data, runs, output):
    sample = pd.read_csv(data / 'sample_submission.csv')
    test = pd.read_csv(data / 'test.csv')
    train = pd.read_csv(data / 'train.csv')
    if list(sample.columns) != ['task_id', 'score'] or not sample.task_id.is_unique:
        raise ValueError('Invalid submission template')
    if len(test) != len(sample) or set(test.task_id) != set(sample.task_id):
        raise ValueError('Test and template IDs differ')
    test_predictions = []
    summary = {}
    for seed in plan['seeds']:
        scores = []
        scores_test = []
        weights = []
        individual = {}
        for variant, weight in plan['weights'].items():
            model = runs / f'{variant}_{seed}'
            scores.append(load_scores(model / 'oof.csv', train.task_id))
            scores_test.append(load_scores(model / 'test.csv', sample.task_id))
            weights.append(weight)
            individual[variant] = float(roc_auc_score(train.y, scores[-1]))
        if not np.isfinite(weights).all() or min(weights) <= 0:
            raise ValueError('Weights must be finite and positive')
        val = np.average(scores, axis=0, weights=weights)
        test_predictions.append(np.average(scores_test, axis=0, weights=weights))
        per_label = {}
        for k, group in train.groupby('label_type'):
            per_label[k] = float(roc_auc_score(group.y, val[group.index]))
        summary[str(seed)] = {'roc_auc': float(roc_auc_score(train.y, val)),
                              'by_label': per_label, 'components': individual}
    sample['score'] = expit(np.mean(test_predictions, axis=0))
    if not np.isfinite(sample.score).all() or not sample.score.between(0, 1).all():
        raise ValueError('Invalid blend predictions')
    output.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(output, index=False, float_format='%.10f')
    result = {'rows': len(sample), 'weights': plan['weights'], 'validation': summary}
    output.with_suffix('.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--runs', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    combine(json.loads(args.config.read_text()), args.data, args.runs, args.output)
