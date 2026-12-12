"""Общая часть исследовательских скриптов: те же признаки, что в solution.py, и разбиение по дням."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from solution import (LGB_PARAMS, ROUNDS, SEEDS, TOP_K, VALID_DAYS, feature_cols,  # noqa: E402,F401
                      fit_tfidf, make_features, ndcg_at_10, train_model)

CACHE = Path(__file__).resolve().parent / "cache" / "split.pkl"
IDS = {"search_id": "string", "item_id": "string"}
DISCOUNT = 1.0 / np.log2(np.arange(2, TOP_K + 2))


def read(name: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(ROOT / name, dtype=IDS, **kwargs)


def load_split() -> dict:
    """Train — дни 0–2, valid — дни 3–4. Признаки считаю один раз и кладу в кэш."""
    if CACHE.exists():
        return pickle.loads(CACHE.read_bytes())
    raw = read("train.csv.gz")
    train, valid = raw[~raw.day.isin(VALID_DAYS)], raw[raw.day.isin(VALID_DAYS)]
    corpus = pd.concat([train.title, valid.title, train["query"], valid["query"]]).dropna().drop_duplicates()
    char, word = fit_tfidf(corpus)
    tr, va = make_features(train, char, word), make_features(valid, char, word)
    split = {"tr": tr, "va": va, "cols": feature_cols(tr), "char": char, "word": word}
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_bytes(pickle.dumps(split, protocol=pickle.HIGHEST_PROTOCOL))
    return split


def active(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.groupby("search_id").target.transform("max") > 0]


def rank_in_search(df: pd.DataFrame, pred: np.ndarray) -> np.ndarray:
    return pd.Series(pred, index=df.index).groupby(df["search_id"], sort=False).rank(pct=True).to_numpy()


def within_auc(sid: np.ndarray, score: np.ndarray, target: np.ndarray) -> float:
    """Средний AUC внутри выдачи: насколько выше модель ставит объявления с действием."""
    df = pd.DataFrame({"s": sid, "r": score, "y": target > 0})
    df["rk"] = df.groupby("s").r.rank()
    g = df.groupby("s")
    n_pos, n = g.y.sum(), g.y.size()
    rank_sum = df[df.y].groupby("s").rk.sum()
    ok = (n_pos > 0) & (n_pos < n)
    auc = (rank_sum[ok] - n_pos[ok] * (n_pos[ok] + 1) / 2) / (n_pos[ok] * (n[ok] - n_pos[ok]))
    return float(auc.mean())
