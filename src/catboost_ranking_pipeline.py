"""Training, validation and inference for the search ranking experiment."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import catboost
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from sklearn.model_selection import train_test_split

from . import PROJECT_ROOT, SUBMISSION_CSV, TRAIN_FEATURES

BASE = TRAIN_FEATURES
CACHE = PROJECT_ROOT / ".model-cache/ndcg"
CATS = ["category", "location_id"]
KEYS = ["search_id", "item_id"]
BASE_FEATURES = [
    "pctr", "price", "item_age_days", "user_known", "user_history_present",
    "user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
    "user_item_hours_since_view", "user_logcat_view_share_7d",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d", *CATS, "search_size", "pctr_rank_pct",
    "pctr_minus_search_mean", "price_rank_pct", "price_minus_search_median",
    "query_title_common_words", "query_words_in_title_share", "query_title_jaccard",
    "query_phrase_in_title", "query_title_cosine",
]
SEED = 42
THREADS = 8
ORIGINAL = dict(loss_function="YetiRank", iterations=360, depth=6,
                learning_rate=0.1, l2_leaf_reg=3.0, random_seed=SEED,
                thread_count=THREADS, allow_writing_files=False)
DISCOUNTS = 1.0 / np.log2(np.arange(2, 12))


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_base(*, include_validation=False):
    """Keep the saved split. Only model selection needs a validation subset."""
    frame = pd.read_parquet(
        BASE, columns=[*KEYS, "target", "split", *BASE_FEATURES], dtype_backend="pyarrow",
    )
    if frame[KEYS].isna().any().any() or set(frame.target.unique()) != {0, 1, 3}:
        raise ValueError("Check search keys and target")
    codes, ids = pd.factorize(frame.search_id, sort=False)
    starts = np.r_[0, np.flatnonzero(codes[1:] != codes[:-1]) + 1]
    if len(starts) != len(ids):
        raise ValueError("Groups must be contiguous")
    train = frame.split.eq("train").to_numpy()
    test = frame.split.eq("test").to_numpy()
    if not (train ^ test).all() or not (train == train[starts][codes]).all():
        raise ValueError("A search belongs to more than one split")
    masks = dict(train=train, test=test, all=train | test)
    if include_validation:
        inner, validation = train_test_split(
            np.flatnonzero(train[starts]), test_size=0.20, random_state=SEED,
        )
        val = np.isin(codes, validation)
        fit = train & ~val
        assert len(inner) == np.unique(codes[fit]).size and not (val & test).any()
        masks.update(fit=fit, val=val)
    return frame, masks


def ideal_dcg(groups, targets):
    """Sum the top 10 ideal gains for the only possible relevance grades 0, 1, 3."""
    dc = np.r_[0.0, np.cumsum(DISCOUNTS)]
    ones_or_threes = np.bincount(groups, weights=(targets > 0)).astype(int)
    threes = np.bincount(groups, weights=(targets == 3)).astype(int)
    return dc[np.minimum(ones_or_threes, 10)] + 2.0 * dc[np.minimum(threes, 10)]


class Metric:
    """Linear NDCG@10, one output per eligible search, ties broken by string item_id."""
    def __init__(self, labels):
        self.group, self.ids = pd.factorize(labels.search_id, sort=False)
        self.y = labels.target.to_numpy(dtype=np.int8)
        self.ideal = ideal_dcg(self.group, self.y)
        self.eligible = self.ideal > 0
        self.take = np.flatnonzero(self.eligible[self.group])
        # Lexicographic codes are computed once for all evaluated checkpoints.
        self.item = pd.factorize(labels.item_id.iloc[self.take], sort=True)[0]
        self.g = self.group[self.take]
        self.starts = np.cumsum(np.bincount(self.g, minlength=len(self.ids))) - np.bincount(
            self.g, minlength=len(self.ids)
        )

    def by_search(self, scores):
        scores = np.asarray(scores, dtype=float)
        if scores.shape != self.y.shape or not np.isfinite(scores).all():
            raise ValueError("Expected one finite score per row")
        order = np.lexsort((self.item, -scores[self.take], self.g))
        groups = self.g[order]
        pos = np.arange(len(order)) - self.starts[groups]
        top = pos < 10
        dcg = np.bincount(
            groups[top], weights=self.y[self.take[order[top]]] * DISCOUNTS[pos[top]],
            minlength=len(self.ids),
        )
        return dcg[self.eligible] / self.ideal[self.eligible]

    def __call__(self, scores):
        return float(self.by_search(scores).mean())


def _pool(frame, cols, y=None, group=None):
    cat = [c for c in cols if c in CATS]
    data = {
        c: (frame[c].fillna("__MISSING__").to_numpy(dtype=object)
            if c in cat else frame[c].to_numpy(dtype=np.float32, na_value=np.nan))
        for c in cols
    }
    return Pool(pd.DataFrame(data, copy=False), label=y, group_id=group,
                cat_features=cat, thread_count=THREADS)


def fit_model(frame, mask, cols, params, *, positives=False, normalize=False,
              name="model", reuse=True, source_path=BASE):
    """Only training rows determine labels, quantization and model parameters."""
    idx = np.flatnonzero(mask)
    y = frame.target.to_numpy(dtype=np.int8)[idx]
    groups = pd.factorize(frame.search_id.iloc[idx], sort=False)[0]
    ideal = ideal_dcg(groups, y)
    if normalize:
        y = (y / np.where(ideal > 0, ideal, 1.0)[groups]).astype("float32")
    if positives:
        keep = (ideal > 0)[groups]
        y, idx = y[keep], idx[keep]

    is_classifier = params["loss_function"] in ("CrossEntropy", "MultiClass", "Logloss")
    model_type = CatBoostClassifier if is_classifier else CatBoostRanker
    source = source_path.stat()
    config = [catboost.__version__, params, cols, positives, normalize, name,
              source.st_size, source.st_mtime_ns, hashlib.sha256(idx).hexdigest()]
    key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    folder = CACHE / f"{name}-{key}"
    model_path, borders_path = folder / "rank.cbm", folder / "borders.tsv"
    if reuse and model_path.exists() and borders_path.exists():
        model = model_type()
        model.load_model(str(model_path))
        assert model.tree_count_ == params["iterations"] and model.feature_names_ == cols
        return model, borders_path
    folder.mkdir(exist_ok=True, parents=True)
    t = perf_counter()
    print(f"{name} • {len(idx):,} × {len(cols)}", flush=True)
    train = frame[["search_id", *cols]].iloc[idx]
    group_id = None if is_classifier else train.search_id.to_numpy(dtype=object)
    with TemporaryDirectory(dir=folder) as temp:
        file = Path(temp) / "train.tsv"
        ungrouped = _pool(train, cols, y)
        ungrouped.quantize(random_seed=SEED)
        ungrouped.save_quantization_borders(str(file))
        if is_classifier:
            pool = ungrouped
            del ungrouped
        else:
            del ungrouped
            pool = _pool(train, cols, y, group_id)
            pool.quantize(input_borders=str(file))
        del train, group_id
        model = model_type(**params)
        model.fit(pool, verbose=60)
        assert model.tree_count_ == params["iterations"] and model.feature_names_ == cols
        model.save_model(str(Path(temp) / "trained.cbm"))
        file.replace(borders_path)
        (Path(temp) / "trained.cbm").replace(model_path)
    print(f"{name} • {perf_counter() - t:.0f} s", flush=True)
    return model, borders_path


def predict_at(fitted, data, checkpoints):
    model, borders = fitted
    pool = _pool(data, model.feature_names_)
    pool.quantize(input_borders=str(borders))
    for trees in checkpoints:
        options = dict(ntree_end=int(trees), thread_count=THREADS)
        if isinstance(model, CatBoostClassifier):
            probs = model.predict_proba(pool, **options)
            scores = probs @ np.asarray(model.classes_, dtype=float)
        else:
            scores = model.predict(pool, **options)
        assert len(scores) == len(data) and np.isfinite(scores).all()
        yield int(trees), scores


def blend_scores(parts, group_ids, *, probability_models=()):
    """Average standardized scores within each search, with one vote per model family."""
    if len(parts) == 1:
        return next(iter(parts.values()))
    group = pd.factorize(group_ids, sort=False)[0]
    count = np.bincount(group)
    result = np.zeros(len(group))
    for label, scores in parts.items():
        values = np.asarray(scores, dtype=float)
        if label in probability_models:
            proba = values.clip(1e-8, 1 - 1e-8)
            values = np.log(proba / (1 - proba))
        centered = values - (np.bincount(group, weights=values) / count)[group]
        sd = np.sqrt(np.bincount(group, weights=centered ** 2) / count)
        result += centered / np.maximum(sd[group], 1e-8)
    return result / len(parts)


def next_output_path(directory, prefix, suffix):
    """Choose the next number for files matching prefix_N.suffix in this directory."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    numbers = (
        path.stem[len(prefix) + 1:]
        for path in directory.glob(f"{prefix}_*{suffix}") if path.is_file()
    )
    index = max((int(n) for n in numbers if n.isdecimal()), default=0) + 1
    return directory / f"{prefix}_{index}{suffix}"


def _scored_pairs(test_pairs, scores):
    """Keep the original test row order and assign one score per unique pair."""
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(test_pairs),) or not np.isfinite(scores).all():
        raise ValueError("Для каждой пары нужен один конечный score")
    pairs = test_pairs[KEYS].reset_index(drop=True).astype("string[pyarrow]")
    if pairs.empty or pairs.isna().any().any() or pairs.duplicated().any():
        raise ValueError("В тесте нужны уникальные пары search_id и item_id без пропусков")
    return pairs.assign(score=scores)


def write_predictions(test_pairs, scores, directory):
    """Save a numbered experiment without replacing a previous run."""
    predictions = _scored_pairs(test_pairs, scores)
    destination = next_output_path(directory, "submission", ".csv")
    predictions.to_csv(destination, mode="x", index=False, encoding="utf-8")
    return predictions, destination


def write_submission(test_pairs, scores, destination=SUBMISSION_CSV):
    """Validate a staged CSV in test order before replacing the final file."""
    result = _scored_pairs(test_pairs, scores)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / destination.name
        result.to_csv(staged, index=False, encoding="utf-8")
        saved = pd.read_csv(staged, dtype={k: "string[pyarrow]" for k in KEYS},
                            float_precision="round_trip")
        if (list(saved) != [*KEYS, "score"] or not saved[KEYS].equals(result[KEYS])
                or not np.array_equal(saved.score, result.score)):
            raise ValueError("Проверка итогового CSV не пройдена")
        staged.replace(destination)
    return saved
