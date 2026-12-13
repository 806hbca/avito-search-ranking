"""Shared transformations for the labeled rows and the external test set."""
import hashlib
import json
import re
import sys
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import PROJECT_ROOT

RANDOM_STATE = 42
TEST_SIZE = 0.20
THREAD_COUNT = 8
CACHE_ROOT = PROJECT_ROOT / ".model-cache"
LOCAL_USER2 = CACHE_ROOT / "user2-small"
USER2_ID = "deepvk/USER2-small"
USER2_REVISION = "23f65b34cf7632032061f5cc66c14714e6d4cee4"
EMBEDDING_DIM = 32
EMBEDDING_BATCH_SIZE = 96
ENCODE_CHUNK = 8192
TEXT_COLUMNS = ["query", "title"]
PROMPT_NAMES = {"query": "search_query", "title": "search_document"}
COSINE_COLUMN = "query_title_cosine"
PAIR_COLUMNS = ["search_id", "item_id"]
CATEGORICAL_FEATURES = ["category", "location_id"]

NUMERIC_FEATURES = [
    "pctr",
    "price",
    "item_age_days",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
SEARCH_FEATURES = [
    "search_size", "pctr_rank_pct", "pctr_minus_search_mean",
    "price_rank_pct", "price_minus_search_median",
]
LEXICAL_FEATURES = [
    "query_title_common_words", "query_words_in_title_share",
    "query_title_jaccard", "query_phrase_in_title",
]


def build_search_features(part):
    searches = part.groupby("search_id", sort=False)
    mean_pctr = searches["pctr"].transform("mean")
    median_price = searches["price"].transform("median")

    return pd.DataFrame(
        {
            "search_size": searches["pctr"].transform("size"),
            "pctr_rank_pct": searches["pctr"].rank(
                method="average", ascending=False, pct=True
            ),
            "pctr_minus_search_mean": part["pctr"] - mean_pctr,
            "price_rank_pct": searches["price"].rank(method="average", pct=True),
            "price_minus_search_median": part["price"] - median_price,
        },
        index=part.index,
        dtype=np.float32,
    )


TOKEN_PATTERN = re.compile(r"[^\W_]+")


@lru_cache(maxsize=32_768)
def normalized_words(text):
    normalized = text.casefold().replace("ё", "е").replace("[скрыто]", " ")
    tokens = TOKEN_PATTERN.findall(normalized)
    return " ".join(tokens), frozenset(tokens)


def build_query_title_features(part):
    columns = LEXICAL_FEATURES
    values = np.zeros((len(part), len(columns)), dtype=np.float32)
    pairs = zip(part["query"].fillna(""), part["title"].fillna(""), strict=True)
    for row, (query, title) in enumerate(pairs):
        query_phrase, query_words = normalized_words(query)
        title_phrase, title_words = normalized_words(title)
        if not query_words or not title_words:
            continue

        common_words = len(query_words & title_words)
        union_size = len(query_words) + len(title_words) - common_words
        values[row] = (
            common_words,
            common_words / len(query_words),
            common_words / union_size,
            f" {query_phrase} " in f" {title_phrase} ",
        )

    return pd.DataFrame(values, index=part.index, columns=columns)


def load_user2():
    for directory in ("clasif-deps", "clasif-accel"):
        project_dependencies = CACHE_ROOT / directory
        if project_dependencies.is_dir():
            sys.path.insert(0, str(project_dependencies.resolve()))
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(THREAD_COUNT)
    accelerated_dir = CACHE_ROOT / "user2-small-openvino"
    accelerated_revision = accelerated_dir / "source-revision.txt"
    local_revision = LOCAL_USER2 / "source-revision.txt"
    if (
        find_spec("openvino") is not None
        and find_spec("optimum") is not None
        and accelerated_revision.is_file()
        and accelerated_revision.read_text().strip() == USER2_REVISION
        and (accelerated_dir / "openvino_model.xml").is_file()
    ):
        model = SentenceTransformer(
            str(accelerated_dir), truncate_dim=EMBEDDING_DIM, local_files_only=True,
            backend="openvino",
            model_kwargs={"ov_config": {
                "INFERENCE_PRECISION_HINT": "f32",
                "INFERENCE_NUM_THREADS": str(THREAD_COUNT),
                "NUM_STREAMS": "1",
            }},
        )
    elif local_revision.is_file() and local_revision.read_text().strip() == USER2_REVISION:
        model = SentenceTransformer(
            str(LOCAL_USER2), truncate_dim=EMBEDDING_DIM, local_files_only=True,
        )
    else:
        model = SentenceTransformer(
            USER2_ID, revision=USER2_REVISION, truncate_dim=EMBEDDING_DIM,
            cache_folder=str(CACHE_ROOT / "hf"),
        )
    assert all(prompt in model.prompts for prompt in PROMPT_NAMES.values())
    print(f"{USER2_ID} • {EMBEDDING_DIM} координаты • {model.backend}", flush=True)
    return model


def ordered_text_indices(texts, encoder, prompt_name):
    prompt = encoder.prompts[prompt_name]
    lengths = np.empty(len(texts), dtype=np.int16)
    for start in range(0, len(texts), ENCODE_CHUNK):
        end = min(start + ENCODE_CHUNK, len(texts))
        batch = [prompt + text for text in texts[start:end].tolist()]
        lengths[start:end] = encoder.tokenizer(
            batch, return_length=True, truncation=True, max_length=encoder.max_seq_length,
            verbose=False,
        )["length"]
    return np.argsort(lengths, kind="stable")


def save_array(path, values):
    with NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False) as handle:
        staged = Path(handle.name)
        np.save(handle, values, allow_pickle=False)
    try:
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def encode_unique_texts(column, name, encoder, embedding_cache):
    codes, texts = pd.factorize(column.fillna(""), sort=False)
    codes = codes.astype(np.int32, copy=False)
    prompt_name = PROMPT_NAMES[name]
    total = len(texts)
    print(f"{name} • {total:,} уникальных текстов", flush=True)
    order = ordered_text_indices(texts, encoder, prompt_name)
    vectors = np.empty((total, EMBEDDING_DIM), dtype=np.float32)
    started = perf_counter()
    for start in range(0, total, ENCODE_CHUNK):
        stop = min(start + ENCODE_CHUNK, total)
        positions = order[start:stop]
        path = embedding_cache / f"{name}-{start:07d}.npy"
        if path.is_file():
            encoded = np.load(path, allow_pickle=False)
        else:
            encoded = encoder.encode(
                texts.take(positions).tolist(),
                prompt_name=prompt_name,
                batch_size=EMBEDDING_BATCH_SIZE,
                convert_to_numpy=True,
                normalize_embeddings=False,
                show_progress_bar=False,
            )
            encoded = np.asarray(encoded, dtype=np.float32)
            if encoded.shape != (len(positions), EMBEDDING_DIM) or not np.isfinite(encoded).all():
                raise ValueError(f"{name} • некорректный блок векторов на позиции {start}")
            save_array(path, encoded)
        vectors[positions] = encoded
        if start % (16 * ENCODE_CHUNK) == 0 or stop == total:
            print(f"{name} • {stop:,}/{total:,} за {perf_counter() - started:.0f} с", flush=True)
    return codes, vectors


def processed_signature(source_path):
    with source_path.open("rb") as stream:
        source_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "format_version": 1,
        "source_sha256": source_sha,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "user2_model": USER2_ID,
        "user2_revision": USER2_REVISION,
        "embedding_dim": EMBEDDING_DIM,
        "prompts": PROMPT_NAMES,
    }


def matching_processed_file(path, signature):
    if not path.is_file():
        return False
    saved = pq.read_metadata(path).metadata.get(b"clasif_features")
    if saved is None:
        return False
    metadata = json.loads(saved)
    return all(metadata.get(key) == value for key, value in signature.items())


def align_source_texts(source_path, base_path):
    string_types = {
        name: "string[pyarrow]" for name in [*PAIR_COLUMNS, *TEXT_COLUMNS]
    }
    source = pd.read_csv(source_path, usecols=list(string_types), dtype=string_types)
    source_queries = set(source["query"].dropna().unique())
    keys = pd.read_parquet(base_path, columns=PAIR_COLUMNS, dtype_backend="pyarrow").astype(
        {name: string_types[name] for name in PAIR_COLUMNS}
    )
    if len(keys) != len(source) or keys.isna().any().any() or source[PAIR_COLUMNS].isna().any().any():
        raise ValueError("Исходные данные и Parquet должны содержать одинаковое число строк с полными ключами")

    aligned = keys.merge(source, on=PAIR_COLUMNS, how="left", sort=False, validate="one_to_one", indicator=True)
    if not aligned["_merge"].eq("both").all() or not aligned[PAIR_COLUMNS].equals(keys):
        raise ValueError("Не удалось сопоставить все пары search_id и item_id в порядке исходного Parquet")
    return aligned[TEXT_COLUMNS], source_queries


def vector_matrix(table, columns):
    return np.column_stack([table[name].to_numpy() for name in columns]).astype(np.float32, copy=False)


def row_cosine(queries, titles):
    norms = np.linalg.norm(queries, axis=1) * np.linalg.norm(titles, axis=1)
    if (norms <= 0).any() or not np.isfinite(norms).all():
        raise ValueError("Для косинуса требуются конечные ненулевые векторы")
    return np.clip(np.einsum("ij,ij->i", queries, titles) / norms, -1.0, 1.0)
