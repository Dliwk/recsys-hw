import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


def user_edges(pairs, history):
    lists = pairs.groupby("src").indices
    for u, row in enumerate(history):
        edges = [lists[i] for i in np.flatnonzero(row == 1) if i in lists]
        if edges:
            yield u, np.concatenate(edges)


def observed(pairs, history, ratings):
    dst = pairs.dst.to_numpy()
    chunks = []
    for u, edges in user_edges(pairs, history):
        y = ratings[u, dst[edges]]
        mask = y >= 0
        chunks.append(np.column_stack((np.full(mask.sum(), u), edges[mask], y[mask])))
    return pd.DataFrame(np.vstack(chunks), columns=["user", "edge", "y"])


def attractiveness(pairs, examples, seed):
    features = pairs[["rel", "ppr", "cosine", "common", "title", "lead",
                      "likes", "views", "ctr", "src_likes", "src_ctr"]]
    model = HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=15,
                                           l2_regularization=2, early_stopping=False,
                                           random_state=seed)
    model.fit(features.iloc[examples.edge], examples.y)
    return model.predict_proba(features)[:, 1]


def recommend(pairs, known, k, scores):
    dst = pairs.dst.to_numpy()
    weights = {name: pairs[name].to_numpy() for name in scores}
    result = {name: np.full((len(known), k), -1, dtype=int) for name in scores}
    for u, edges in user_edges(pairs, known):
        candidates = dst[edges]
        for name, weight in weights.items():
            total = np.bincount(candidates, weights=weight[edges], minlength=known.shape[1])
            total[known[u] >= 0] = 0
            items = np.flatnonzero(total)
            best = items[np.argsort(-total[items], kind="stable")[:k]]
            result[name][u, :len(best)] = best
    return result


def popular(known, counts, k):
    order = np.argsort(-counts, kind="stable")
    return np.array([order[row[order] < 0][:k] for row in known])


def fill_short(recs, baseline):
    for u in np.flatnonzero(recs[:, -1] == -1):
        extra = [i for i in baseline[u] if i not in recs[u]]
        empty = recs[u] == -1
        recs[u, empty] = extra[:empty.sum()]
