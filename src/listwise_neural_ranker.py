"""Small listwise neural scorer. A batch contains whole searches."""
from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torch import nn

from .catboost_ranking_pipeline import CACHE, BASE_FEATURES, CATS, ideal_dcg, file_hash
from .advanced_feature_engineering import CORE, PEERS

NUMERIC = [c for c in BASE_FEATURES + CORE + PEERS if c not in CATS]
LOGS = {
    "price", "item_age_days", "user_views_7d", "user_item_views_7d",
    "user_logcat_views_7d", "user_item_hours_since_view", "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d", "price_minus_search_median", "age_nearest_gap",
    "title_repeats", "price_repeats", "age_same_hour", "title_caps", "title_digits",
    "near_duplicates", "query_length", "title_length", "title_words", "pctr_rank",
}
MISSING = [
    "price", "user_item_hours_since_view", "history_distance", "history_cosine",
    "number_recall", "user_logcat_median_view_price_7d",
]


def matrix(part, stats=None):
    """Fit centering, scaling and the category dictionary only on the fitting rows."""
    fit = stats is None
    if fit:
        stats = {"scale": {}, "cats": sorted(part.category.unique().tolist())}
    x = np.empty((len(part), len(NUMERIC) + len(MISSING)), dtype=np.float32)
    for j, name in enumerate(NUMERIC):
        v = part[name].to_numpy(dtype=np.float32, na_value=np.nan)
        if name in LOGS:
            v = np.sign(v) * np.log1p(np.abs(v))
        if fit:
            valid = v[np.isfinite(v)]
            m = float(valid.mean()) if valid.size else 0.0
            sd = float(valid.std()) if valid.size else 1.0
            stats["scale"][name] = m, max(sd, 1e-5)
        mu, sigma = stats["scale"][name]
        x[:, j] = np.nan_to_num(np.clip((v - mu) / sigma, -4, 4))
    for j, name in enumerate(MISSING, len(NUMERIC)):
        x[:, j] = ~np.isfinite(part[name].to_numpy(dtype=np.float32, na_value=np.nan))
    cat = pd.Index(stats["cats"]).get_indexer(part.category) + 1
    return (torch.from_numpy(x), torch.from_numpy(cat)), stats


class ListScorer(nn.Module):
    def __init__(self, n_cats):
        super().__init__()
        self.cat = nn.Embedding(n_cats + 1, 6, padding_idx=0)
        self.net = nn.Sequential(
            nn.Linear(len(NUMERIC) + len(MISSING) + 6, 64), nn.SiLU(),
            nn.Dropout(0.20), nn.Linear(64, 32), nn.SiLU(), nn.Dropout(0.10),
            nn.Linear(32, 1, bias=False),
        )

    def forward(self, x, cat):
        return self.net(torch.cat([x, self.cat(cat)], dim=-1)).squeeze(-1)


def fit_listwise(frame, mask, *, name, version, seed=42, epochs=12, reuse=True):
    """Snapshots after each epoch enable validation and later refitting at a fixed epoch."""
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(mask)
    groups = pd.factorize(frame.search_id.iloc[idx], sort=False)[0]
    target = frame.target.to_numpy(dtype=np.int8)[idx]
    ideal = ideal_dcg(groups, target)
    keep = (ideal > 0)[groups]
    gain = torch.from_numpy((target[keep] / ideal[groups[keep]]).astype("float32"))
    idx = idx[keep]
    token = f"{version}-{file_hash(__file__)[:10]}-{hashlib.sha256(idx).hexdigest()[:12]}-{seed}"
    path = CACHE / f"listwise-{name}-{token}"
    path.mkdir(parents=True, exist_ok=True)
    if reuse and all((path / f"{n}.pt").is_file() for n in range(1, epochs + 1)):
        return path
    print(f"MLP • {len(idx):,} × {len(NUMERIC) + len(MISSING)} • seed={seed}", flush=True)
    (x, cat), stats = matrix(frame[[*NUMERIC, "category"]].iloc[idx])
    sizes = np.bincount(groups[keep])
    sizes = sizes[sizes > 0]
    starts = np.cumsum(sizes) - sizes
    model = ListScorer(len(stats["cats"]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.03)
    # A row index matrix groups all candidates for a masked softmax.
    for epoch in range(1, epochs + 1):
        for params in optimizer.param_groups:
            params["lr"] = 0.003 * 0.90 ** (epoch - 1)
        order = rng.permutation(len(sizes))
        cumulative = 0.0
        for batch in range(0, len(order), 192):
            rows = order[batch:batch + 192]
            pos = np.arange(sizes[rows].max())
            valid = pos[None, :] < sizes[rows, None]
            indices = torch.from_numpy((starts[rows, None] + pos)[valid])
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[indices], cat[indices])
            real = torch.from_numpy(valid)
            padded = torch.full(real.shape, -torch.inf)
            padded[real] = logits
            log_prob = padded.log_softmax(dim=1)[real]
            loss = -(gain[indices] * log_prob).sum() / len(rows)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            cumulative += float(loss.detach()) * len(rows)
        if epoch in (1, 3, 6, 9, 12, epochs):
            print(f"{epoch:2} • loss {cumulative / len(order):.5f}", flush=True)
        with TemporaryDirectory(dir=path) as temp:
            file = Path(temp) / "snapshot.pt"
            torch.save((model.state_dict(), stats), file)
            file.replace(path / f"{epoch}.pt")
    return path


@torch.no_grad()
def predict_listwise(path, data, checkpoints):
    torch.set_num_threads(4)
    tensors = None
    for epoch in checkpoints:
        state, stats = torch.load(path / f"{epoch}.pt", map_location="cpu", weights_only=True)
        if tensors is None:
            tensors, _ = matrix(data, stats)
        x, cat = tensors
        model = ListScorer(len(stats["cats"]))
        model.load_state_dict(state)
        model.eval()
        score = torch.cat([
            model(x[k:k + 32768], cat[k:k + 32768]) for k in range(0, len(x), 32768)
        ]).numpy()
        assert len(score) == len(data) and np.isfinite(score).all()
        yield epoch, score
