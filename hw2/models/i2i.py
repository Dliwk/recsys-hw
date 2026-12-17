import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import normalize


def top_indices(scores, k):
    indices = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    values = np.take_along_axis(scores, indices, axis=1)
    order = np.argsort(-values, axis=1, kind="stable")
    return np.take_along_axis(indices, order, axis=1)


def graph_pairs(history, degree=50, width=100, restart=0.35, steps=3):
    likes = sparse.csr_matrix(history == 1, dtype=np.float32)
    n = likes.shape[1]
    count = likes.sum(axis=0).A1
    common = (likes.T @ likes).toarray()
    np.fill_diagonal(common, 0)
    weight = common / np.sqrt(count[:, None] * count)
    weight *= common / (common + 5)
    neighbors = top_indices(weight, degree)
    graph = sparse.csr_matrix((np.take_along_axis(weight, neighbors, 1).ravel(),
                               neighbors.ravel(), np.arange(n + 1) * degree), shape=(n, n))
    graph = normalize(graph, norm="l1")
    targets, scores = [], []
    for start in range(0, n, 128):
        sources = np.arange(start, min(start + 128, n))
        row = np.arange(len(sources))
        p = graph[sources].toarray()
        for _ in range(steps - 1):
            p *= 1 - restart
            p[row, sources] += restart
            p = p @ graph
        p[row, sources] = 0
        top = top_indices(p, width)
        targets.append(top)
        scores.append(p[row[:, None], top])
    i, j = np.repeat(np.arange(n), width), np.vstack(targets).ravel()
    views = (history >= 0).sum(axis=0)
    ctr = (count + 50 * count.sum() / views.sum()) / (views + 50)
    return pd.DataFrame(dict(src=i, dst=j, ppr=np.vstack(scores).ravel(),
                             cosine=weight[i, j], common=common[i, j],
                             src_likes=count[i], likes=count[j], views=views[j],
                             ctr=ctr[j], src_ctr=ctr[i]))


def text_similarity(docs, pairs, **kwargs):
    vectors = TfidfVectorizer(min_df=2, max_df=0.25, dtype=np.float32,
                              sublinear_tf=True, **kwargs).fit_transform(docs)
    vectors.sort_indices()
    result = np.empty(len(pairs), dtype=np.float32)
    for start in range(0, len(pairs), 4096):
        sl = slice(start, start + 4096)
        a = vectors[pairs.src.values[sl]]
        b = vectors[pairs.dst.values[sl]]
        result[sl] = a.multiply(b).sum(axis=1).A1
    return result


def add_text(pairs, titles, texts):
    pairs["title"] = text_similarity(titles, pairs, analyzer="char_wb", ngram_range=(3, 4))
    lead = [t[:min(len(t) // 2, 600)] for t in texts]
    body = [t[len(t) // 2:] for t in texts]
    pairs["lead"] = text_similarity(lead, pairs, token_pattern=r"(?u)\b\w{4,}\b")
    pairs["body"] = text_similarity(body, pairs, token_pattern=r"(?u)\b\w{4,}\b")


def relevance(pairs, labels, seed):
    features = pairs[["title", "lead", "cosine", "ppr", "common", "src_likes", "likes"]]
    i, j = pairs.src.values, pairs.dst.values
    groups = np.minimum(i, j) * (i.max() + 1) + np.maximum(i, j)
    folds = GroupKFold(n_splits=3, shuffle=True, random_state=seed)
    model = HistGradientBoostingClassifier(max_iter=45, max_leaf_nodes=12,
                                           early_stopping=False, random_state=seed)
    return cross_val_predict(model, features, labels, groups=groups,
                             cv=folds, method="predict_proba")[:, 1]
