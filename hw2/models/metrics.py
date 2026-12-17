import numpy as np
import pandas as pd


def discounts(k):
    return 1 / np.log2(np.arange(2, k + 2))


def group_ndcg(pairs, observed, scores, k=10):
    rows = pairs.iloc[observed.edge].reset_index(drop=True)
    rows[["user", "y"]] = observed[["user", "y"]]
    rows = rows.sort_values("dst")
    groups = rows.groupby(["user", "src"])
    result = groups.y.agg(n="size", positives="sum")
    ideal = np.r_[0, discounts(k).cumsum()][result.positives.clip(upper=k)]
    for name in scores:
        rank = groups[name].rank(method="first", ascending=False)
        rows["gain"] = rows.y * (rank <= k) / np.log2(rank + 1)
        result[name] = groups.gain.sum() / np.maximum(ideal, 1)
    return result


def eligible(known, heldout, columns):
    truth = (heldout[:, columns].toarray() == 1) & (known < 0)
    has_anchor = (known == 1).any(axis=1)
    valid = has_anchor & truth.any(axis=1)
    audit = pd.DataFrame([
        [len(known), heldout.sum()],
        [has_anchor.sum(), heldout[has_anchor].sum()],
        [valid.sum(), truth[valid].sum()],
    ], columns=["пользователи", "цели"], index=["выборка", "есть опора", "есть доступная цель"])
    return truth, valid, audit


def evaluate(predictions, truth, valid):
    recs = predictions[valid]
    k = recs.shape[1]
    n = truth.sum(axis=1)[valid]
    hit = truth[np.flatnonzero(valid)[:, None], recs] & (recs >= 0)
    ideal = discounts(k).cumsum()[np.minimum(n, k) - 1]
    return {f"NDCG@{k}": (hit @ discounts(k) / ideal).mean(),
            f"Recall@{k}": (hit.sum(axis=1) / n).mean(),
            "длина": (recs >= 0).sum(axis=1).mean()}
