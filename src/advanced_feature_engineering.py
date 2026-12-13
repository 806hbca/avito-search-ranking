"""Label-free features computed on complete result lists, in bounded memory."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .catboost_ranking_pipeline import BASE, CACHE, KEYS, file_hash

TRAIN = BASE.parent / "train.csv"
VECTORS = [f"title_user2_{i:02d}" for i in range(1, 33)]
INPUT = [
    "pctr", "price", "item_age_days", "query_title_cosine", "user_item_views_7d",
    "price_vs_user_logcat_median_7d", "query_words_in_title_share",
]
CORE = [
    "pctr_z", "pctr_gap", "pctr_ratio", "pctr_rank", "cos_rank", "cos_z", "cos_gap",
    "age_rank", "age_gap", "log_price_ratio", "price_distance", "history_distance",
    "history_distance_rank", "price_repeats", "title_repeats", "price_zeros",
    "title_length", "title_words", "title_digits", "title_caps", "query_length",
    "char_recall", "char_dice", "number_recall", "compact_hit", "starts_query",
    "char_rank", "word_rank",
]
PEERS = [
    "peer_cosine", "nearest_cosine", "near_duplicates", "price_vs_peers",
    "pctr_vs_peers", "age_vs_peers", "history_cosine", "nearest_price_gap",
    "age_nearest_gap", "age_same_hour", "same_title_price_rank", "text_precision",
    "other_digits", "character_overlap", "title_punctuation", "price_last_two",
    "price_vs_best", "cosine_vs_best", "query_title_length_ratio", "char_z",
]
TOKEN = re.compile(r"[^\W_]+")
NUMBERS = re.compile(r"\d+")


@lru_cache(maxsize=4096)
def tokens(text):
    words = TOKEN.findall(text.casefold().replace("ё", "е").replace("[скрыто]", " "))
    compact = "".join(words)
    grams = {compact[i:i + 3] for i in range(len(compact) - 2)}
    if not grams and compact:
        grams.add(compact)
    return compact, len(words), grams, set(NUMBERS.findall(text))


def text_features(queries, titles):
    cols = [
        "title_length", "title_words", "title_digits", "title_caps", "query_length",
        "char_recall", "char_dice", "number_recall", "compact_hit", "starts_query",
        "text_precision", "other_digits", "character_overlap", "title_punctuation",
        "query_title_length_ratio",
    ]
    outputs = np.empty((len(queries), len(cols)), dtype=np.float32)
    normalized = []
    for i, (q, t) in enumerate(zip(queries, titles, strict=True)):
        query, _, qgrams, qnum = tokens(q)
        title, words, tgrams, tnum = tokens(t)
        common = len(qgrams & tgrams)
        normalized.append(title)
        outputs[i] = (
            len(t), words, sum(c.isdigit() for c in t), sum(c.isupper() for c in t), len(query),
            common / max(1, len(qgrams)), 2 * common / max(1, len(qgrams) + len(tgrams)),
            len(qnum & tnum) / len(qnum) if qnum else np.nan,
            bool(query) and query in title, bool(query) and title.startswith(query),
            common / max(1, len(tgrams)), len(tnum - qnum), common,
            len(t) - len(title) - t.count(" "), len(query) / max(1, len(title)),
        )
    return dict(zip(cols, outputs.T, strict=True)), pd.factorize(pd.Series(normalized))[0]


def peer_features(group, title, log_price, log_age, pctr, views):
    """Exclude the current candidate from its own neighborhood and ignore padding."""
    names = PEERS[:8]
    out = np.full((len(group), len(names)), np.nan, np.float32)
    sizes = np.bincount(group)
    ends = np.cumsum(sizes)
    starts = ends - sizes
    title = title / np.maximum(np.linalg.norm(title, axis=1, keepdims=True), 1e-8)
    for start in range(0, len(sizes), 256):
        count = sizes[start:start + 256]
        width = int(count.max())
        columns = np.arange(width)
        valid = columns[None, :] < count[:, None]
        ix = np.where(valid, starts[start:start + 256, None] + columns, 0)
        t = title[ix]
        sim = t @ t.swapaxes(1, 2)
        mask = valid[:, :, None] & valid[:, None, :] & ~np.eye(width, dtype=bool)
        sim[~mask] = -2.0
        # Narrow Gaussian-like weights on cosine distance for price and age comparisons.
        weights = np.exp(15.0 * (sim - sim.max(axis=-1, keepdims=True))) * mask
        weights /= np.maximum(weights.sum(axis=-1, keepdims=True), 1e-9)

        def difference(values):
            values = values[ix]
            known = np.isfinite(values)
            numer = (weights @ np.where(known, values, 0.0)[..., None])[..., 0]
            denom = (weights @ known.astype("float32")[..., None])[..., 0]
            return values - numer / np.where(denom > 0, denom, np.nan)

        history = np.where(mask & (views[ix][:, None, :] > 0), sim, -2.0).max(axis=-1)
        near = np.take_along_axis(log_price[ix], sim.argmax(axis=-1), axis=1)
        values = np.stack([
            (sim * mask).sum(axis=-1) / np.maximum(1, count[:, None] - 1),
            sim.max(axis=-1), (sim > 0.96).sum(axis=-1), difference(log_price),
            difference(pctr), difference(log_age), np.where(history > -2, history, np.nan),
            log_price[ix] - near,
        ], axis=-1)
        values[count == 1] = np.nan
        out[ix[valid]] = values[valid]
    return dict(zip(names, out.T, strict=True))


def engineer(raw, frame, vectors):
    """All arrays must be in the same order and contain whole searches."""
    group, ids = pd.factorize(raw.search_id, sort=False)
    assert len(group) == len(frame) == len(vectors)
    assert (np.diff(group) >= 0).all() and len(ids) == group.max() + 1
    x = {name: frame[name].to_numpy(dtype=np.float32, na_value=np.nan) for name in INPUT}
    pctr, cos, price = x["pctr"], x["query_title_cosine"], x["price"]
    age = x["item_age_days"]
    log_price, log_age = np.log1p(np.maximum(price, 0)), np.log1p(np.maximum(age, 0))
    distance = np.abs(x["price_vs_user_logcat_median_7d"])

    def rank(v, desc=True, pct=True):
        return pd.Series(v).groupby(group, sort=False).rank(ascending=not desc, pct=pct).to_numpy()

    def stat(v, op):
        return pd.Series(v).groupby(group, sort=False).transform(op).to_numpy()

    def z(v):
        return (v - stat(v, "mean")) / np.maximum(stat(v, "std"), 1e-6)

    def repeats(v):
        return pd.Series(group).groupby([group, v], sort=False, dropna=False).transform("size").to_numpy()

    text, title_id = text_features(raw["query"].fillna("").tolist(), raw["title"].fillna("").tolist())
    pmax = stat(pctr, "max")
    log_ratio = log_price - stat(log_price, "median")
    char = text["char_recall"]
    order = np.lexsort((age, group))
    gaps = np.where(np.diff(group[order]) == 0, np.diff(age[order]), np.inf)
    nearest_gap = np.empty_like(age)
    nearest_gap[order] = np.fmin(np.r_[np.inf, gaps], np.r_[gaps, np.inf])
    nearest_gap[~np.isfinite(nearest_gap)] = np.nan
    # Mean over tied best pctr, so this is invariant to item order.
    at_best = lambda v: stat(np.where(pctr == pmax, v, np.nan), "mean")
    price_zeros = sum((price % m == 0).astype("int8") for m in (10, 100, 1000, 10000, 100000))
    features = {
        **text, "pctr_z": z(pctr), "pctr_gap": pmax - pctr,
        "pctr_ratio": pctr / np.maximum(1e-6, stat(pctr, "mean")),
        "pctr_rank": rank(pctr, pct=False), "cos_rank": rank(cos), "cos_z": z(cos),
        "cos_gap": stat(cos, "max") - cos, "age_rank": rank(age, desc=False),
        "age_gap": log_age - stat(log_age, "median"), "log_price_ratio": log_ratio,
        "price_distance": np.abs(log_ratio), "history_distance": distance,
        "history_distance_rank": rank(distance, desc=False), "price_repeats": repeats(price),
        "title_repeats": repeats(title_id), "price_zeros": price_zeros,
        "char_rank": rank(char), "word_rank": rank(x["query_words_in_title_share"]),
        "age_nearest_gap": nearest_gap, "age_same_hour": repeats(np.floor(age * 24)),
        "same_title_price_rank": pd.Series(price).groupby([group, title_id], sort=False).rank(pct=True),
        "price_last_two": price % 100, "price_vs_best": log_price - at_best(log_price),
        "cosine_vs_best": cos - at_best(cos), "char_z": z(char),
        **peer_features(group, vectors, log_price, log_age, pctr, x["user_item_views_7d"]),
    }
    assert set(features) == set(CORE + PEERS)
    results = pd.DataFrame(features, columns=CORE + PEERS, dtype=np.float32)
    if np.isinf(results.to_numpy()).any():
        raise ValueError("Non-finite engineered features")
    return results


def _original_batches(path):
    """The source CSV is ordered by search_id. Carry the last search to the next batch."""
    tail = None
    cols = [*KEYS, "query", "title"]
    for raw in pd.read_csv(path, usecols=cols, dtype="string[pyarrow]", chunksize=49152):
        if tail is not None:
            raw = pd.concat([tail, raw], ignore_index=True)
        last = raw.search_id == raw.search_id.iloc[-1]
        tail = raw.loc[last].copy()
        if not last.all():
            yield raw.loc[~last].reset_index(drop=True)
    if tail is not None:
        yield tail.reset_index(drop=True)


class _Reader:
    def __init__(self, base, part):
        self.base = base
        self.part = part
        self.rows = 0
        self.index = 0
        self.batch = None

    def take(self, n):
        blocks = []
        while n:
            while not self.batch:
                batch = self.base.read_row_group(self.index, columns=[*KEYS, "split", *INPUT, *VECTORS])
                self.index += 1
                self.batch = batch.filter(pa.compute.equal(batch["split"], self.part))
            size = min(n, len(self.batch))
            blocks.append(self.batch.slice(0, size))
            self.batch = self.batch.slice(size)
            n -= size
            self.rows += size
        return pa.concat_tables(blocks)


def _build_extras(source, base_path, dest):
    # The original preprocessing stores train rows first, then test, stably within part.
    train_ids = set(pd.read_parquet(
        base_path, filters=[("split", "=", "train")], columns=["search_id"],
        dtype_backend="pyarrow",
    ).search_id.unique())
    with TemporaryDirectory(dir=dest.parent) as temp, pq.ParquetFile(base_path) as base:
        files = {part: Path(temp) / f"{part}.parquet" for part in ["train", "test"]}
        streams = {part: _Reader(base, part) for part in files}
        writers = {}
        try:
            for i, batch in enumerate(_original_batches(source)):
                in_train = batch.search_id.isin(train_ids).to_numpy()
                for part, mask in (("train", in_train), ("test", ~in_train)):
                    raw = batch[mask].reset_index(drop=True)
                    if raw.empty:
                        continue
                    table = streams[part].take(len(raw))
                    for key in KEYS:
                        if not pa.array(raw[key], type=pa.string()).equals(table[key].combine_chunks()):
                            raise ValueError(f"CSV/Parquet mismatch for {part} and {key}")
                    data = table.select(INPUT).to_pandas()
                    vectors = np.column_stack([table[c].to_numpy() for c in VECTORS])
                    features = engineer(raw, data, vectors)
                    extra = pa.Table.from_pandas(features, preserve_index=False)
                    extra = pa.Table.from_arrays([table[c] for c in KEYS] + extra.columns,
                                                  names=[*KEYS, *features.columns])
                    if part not in writers:
                        writers[part] = pq.ParquetWriter(files[part], extra.schema, compression="zstd")
                    writers[part].write_table(extra)
                if i % 16 == 0:
                    print(f"{sum(s.rows for s in streams.values()):,} / {base.metadata.num_rows:,}", flush=True)
        finally:
            for writer in writers.values():
                writer.close()
        if sum(s.rows for s in streams.values()) != base.metadata.num_rows:
            raise ValueError("Incomplete feature table")
        tmp = Path(temp) / "extra.parquet"
        with pq.ParquetWriter(tmp, pq.read_schema(files["train"]), compression="zstd") as output:
            for path in files.values():
                with pq.ParquetFile(path) as piece:
                    for batch in piece.iter_batches(batch_size=65536):
                        output.write_batch(batch)
        tmp.replace(dest)


def prepare_extras(source=TRAIN, base_path=BASE):
    CACHE.mkdir(exist_ok=True, parents=True)
    key = "-".join(file_hash(p)[:12] for p in (source, base_path, __file__))
    path = CACHE / f"features-{key}.parquet"
    if not path.exists():
        _build_extras(source, base_path, path)
    return path


def with_extras(frame, path):
    add = pd.read_parquet(path, dtype_backend="pyarrow")
    if len(frame) != len(add) or not frame[KEYS].equals(add[KEYS]):
        raise ValueError("Feature alignment failed")
    return pd.concat([frame, add[CORE + PEERS]], axis=1, copy=False)
