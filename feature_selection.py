import numpy as np
import pandas as pd
from scipy.stats import rankdata


def choose(x, fit, y, labels):
    z = x[fit].astype(np.float64)
    importance = np.zeros(z.shape[1])
    total = np.zeros(z.shape[1])
    for i, col in enumerate(z.T):
        keep = np.isfinite(col)
        if keep.sum() < 25 or np.nanstd(col) < 1e-7:
            continue
        r = (rankdata(col[keep]) - .5) / keep.sum()
        moment = []
        for k in range(4):
            mask = labels[fit][keep] == k
            target = y[fit][keep][mask]
            if target.sum() < 8 or len(target) - target.sum() < 8:
                continue
            a, b = r[mask][target == 1], r[mask][target == 0]
            effect = (a.mean() - b.mean()) / (np.sqrt(.5 * (a.var() + b.var())) + .05)
            result = effect ** 2 * min(len(a), 300) / (min(len(a), 300) + 35)
            moment.append(result)
        if moment:
            importance[i] = max(moment)
            total[i] = np.mean(moment)
    return .6 * importance + .4 * total



def prepare(tasks, cache):
    frame = pd.read_parquet(cache / "features.parquet").set_index("index")
    agreement = pd.read_parquet(cache / "agreement_features.parquet").set_index("index")
    frame = frame.join(agreement, validate="one_to_one")
    frame = frame.loc[:, ~frame.columns.str.match(r"(out|in)_node_f\d+_(min|max)$")]
    return frame.loc[tasks["index"]]
