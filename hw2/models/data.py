import csv
import gzip
from array import array
from pathlib import Path

import numpy as np
import orjson
from scipy import sparse


def prepare(root=Path("data")):
    cache = root / "ratings"
    if (cache / "items.npy").exists():
        return cache
    cache.mkdir(exist_ok=True)
    csv.field_size_limit(2**30)
    items = {}
    buffers = [(array("i"), array("b"), [0]) for _ in range(2)]
    with gzip.open(root / "zen_dataset/user_ratings.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for field, (indices, values, offsets) in zip(("trainRatings", "testRatings"), buffers):
                ratings = orjson.loads(row[field].replace("'", '"'))
                indices.extend(items.setdefault(key, len(items)) for key in ratings)
                values.extend(ratings.values())
                offsets.append(len(values))
    for name, (indices, values, offsets) in zip(("train", "test"), buffers):
        matrix = sparse.csr_matrix((values, indices, offsets), shape=(len(offsets)-1, len(items)))
        matrix.sort_indices()
        assert np.isin(matrix.data, [0, 1]).all()
        sparse.save_npz(cache / name, matrix, compressed=False)
    np.save(cache / "items", np.fromiter(items, dtype=np.int64))
    return cache


def metadata(root, ids):
    wanted = set(ids)
    articles = {}
    csv.field_size_limit(2**30)
    with gzip.open(root / "zen_dataset/item_meta.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            i = int(row["itemId"])
            if i in wanted:
                articles[i] = row["title"], row["content"]
    titles, texts = zip(*(articles.get(i, ("", "")) for i in ids))
    return np.array(titles, dtype=object), list(texts)


def split_train(train, seed):
    rng = np.random.default_rng(seed)
    parts = np.empty(train.nnz, dtype=np.int8)
    for start, end in zip(train.indptr[:-1], train.indptr[1:]):
        n = end - start
        k = n // 5
        parts[start:end] = rng.permutation(np.repeat([0, 1, 2], [n - 2*k, k, k]))
    coo = train.tocoo()
    for part in range(3):
        mask = parts == part
        yield sparse.csr_matrix((train.data[mask], (coo.row[mask], coo.col[mask])), shape=train.shape)


def dense(ratings):
    coo = ratings.tocoo()
    result = np.full(ratings.shape, -1, dtype=np.int8)
    result[coo.row, coo.col] = coo.data
    return result
