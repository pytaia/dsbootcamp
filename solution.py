import argparse
import logging
import re

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

log = logging.getLogger("solution")

KEY = ["search_id", "item_id"]
VALID_DAYS = (3, 4)
SEEDS = (0, 1, 2)
CONTACT_WEIGHT = 3.0
ROUNDS = {"rank_xendcg": 650, "binary": 700}
# Итерации подобраны на 3 днях; на всех 5 днях данных больше, поэтому деревьев чуть больше
FULL_TRAIN_SCALE = 1.25
TOP_K = 10
LGB_PARAMS = dict(learning_rate=0.03, num_leaves=15, min_data_in_leaf=200, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=8,
                  label_gain=[0, 1, 2, 3])  # вклад в метрике линейный: 0, 1, 3
USER_COLS = [
    "user_known", "user_history_present", "user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
    "user_item_hours_since_view", "user_logcat_view_share_7d", "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d", "price_vs_user_logcat_median_7d",
]
NOT_FEATURES = {"search_id", "item_id", "day", "price", "category", "location_id", "query", "title", "target", "score"}
TOKEN_RE = re.compile(r"\w+")


def group_features(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("search_id", sort=False)
    pctr, size = df["pctr"], g.pctr.transform("size")
    pctr_mean = g.pctr.transform("mean")
    loc_cnt = df.groupby(["search_id", "location_id"], sort=False).pctr.transform("size")
    is_top = loc_cnt == loc_cnt.groupby(df["search_id"]).transform("max")
    mode_loc = df["location_id"].where(is_top).groupby(df["search_id"]).transform("min")
    return pd.DataFrame({
        "pctr_rank": g.pctr.rank(ascending=False),
        "pctr_minus_max": pctr - g.pctr.transform("max"),
        "pctr_minus_mean": pctr - pctr_mean,
        "pctr_z": (pctr - pctr_mean) / (g.pctr.transform("std") + 1e-6),
        "pctr_share": pctr / (g.pctr.transform("sum") + 1e-9),
        "price_rank_pct": g.log_price.rank(pct=True),
        "log_price_minus_median": df["log_price"] - g.log_price.transform("median"),
        "age_rank_pct": g.item_age_days.rank(pct=True),
        "group_size": size,
        "loc_share": loc_cnt / size,
        "same_loc_as_mode": (df["location_id"] == mode_loc).astype(float),
        "item_seen_views_rank": g.user_item_views_7d.rank(ascending=False),
    }, index=df.index)


def token_features(df: pd.DataFrame) -> pd.DataFrame:
    qs, ts = df["query"].fillna("").str.lower(), df["title"].fillna("").str.lower()
    q = [frozenset(TOKEN_RE.findall(s)) for s in qs]
    t = [frozenset(TOKEN_RE.findall(s)) for s in ts]
    n = len(df)
    inter = np.fromiter((len(a & b) for a, b in zip(q, t)), float, n)
    union = np.fromiter((len(a | b) for a, b in zip(q, t)), float, n)
    ql = np.fromiter(map(len, q), float, n)
    return pd.DataFrame({
        "q_len": ql,
        "t_len": np.fromiter(map(len, t), float, n),
        "q_in_t_share": np.where(ql > 0, inter / np.maximum(ql, 1), np.nan),
        "jaccard": np.where(union > 0, inter / np.maximum(union, 1), np.nan),
        "title_missing": df["title"].isna().astype(float).to_numpy(),
        "query_missing": df["query"].isna().astype(float).to_numpy(),
        "q_exact_in_t": np.fromiter((bool(a) and a in b for a, b in zip(qs, ts)), float, n),
    }, index=df.index)


def item_features(df: pd.DataFrame) -> pd.DataFrame:
    gi = df.groupby("item_id", sort=False).pctr
    n, s = gi.transform("size"), gi.transform("sum")
    return pd.DataFrame({
        "item_n_searches": n,
        "item_pctr_mean_other": np.where(n > 1, (s - df["pctr"]) / (n - 1).clip(lower=1), np.nan),
    }, index=df.index)


def fit_tfidf(corpus: pd.Series) -> tuple:
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=3, sublinear_tf=True,
                           max_features=300_000, dtype=np.float32).fit(corpus)
    word = TfidfVectorizer(token_pattern=r"(?u)\w+", min_df=2, sublinear_tf=True, dtype=np.float32).fit(corpus)
    return char, word


def rowwise_cos(vec: TfidfVectorizer, a: pd.Series, b: pd.Series) -> np.ndarray:
    return np.asarray(normalize(vec.transform(a)).multiply(normalize(vec.transform(b))).sum(axis=1)).ravel()


def tfidf_features(df: pd.DataFrame, char: TfidfVectorizer, word: TfidfVectorizer) -> pd.DataFrame:
    text = df[["query", "title"]].fillna("")
    pairs = text.drop_duplicates()
    pairs = pairs.assign(cos_char=rowwise_cos(char, pairs["query"], pairs["title"]),
                         cos_word=rowwise_cos(word, pairs["query"], pairs["title"]))
    res = text.merge(pairs, on=["query", "title"], how="left")[["cos_char", "cos_word"]].set_index(df.index)
    g = res.groupby(df["search_id"], sort=False)
    res["cos_char_rank"] = g.cos_char.rank(ascending=False, pct=True)
    res["cos_char_minus_max"] = res.cos_char - g.cos_char.transform("max")
    res["cos_word_minus_mean"] = res.cos_word - g.cos_word.transform("mean")
    dup = df.groupby(["search_id", "title"], sort=False)
    res["title_dup_cnt"] = dup.item_id.transform("size")
    res["title_dup_price_rank"] = dup.price.rank(method="first")
    return res


def make_features(df: pd.DataFrame, char: TfidfVectorizer, word: TfidfVectorizer) -> pd.DataFrame:
    df = df.sort_values(KEY).reset_index(drop=True)
    df["log_price"] = np.log1p(df["price"].clip(lower=0))
    parts = [group_features(df), token_features(df), item_features(df), tfidf_features(df, char, word)]
    return pd.concat([df, *parts], axis=1)


def feature_cols(df: pd.DataFrame) -> list:
    head = ["pctr", "log_price", "item_age_days", *USER_COLS]
    return head + [c for c in df.columns if c not in NOT_FEATURES and c not in head]


def ndcg_at_10(df: pd.DataFrame) -> float:
    d = df[df.groupby("search_id").target.transform("max") > 0]
    disc = 1.0 / np.log2(np.arange(2, TOP_K + 2))

    def dcg(order: pd.DataFrame) -> pd.Series:
        pos = order.groupby("search_id", sort=False).cumcount().to_numpy()
        top = pos < TOP_K
        gain = order.target.to_numpy()[top] * disc[pos[top]]
        return pd.Series(gain, index=order.search_id.to_numpy()[top]).groupby(level=0).sum()

    ranked = d.sort_values(["search_id", "score", "item_id"], ascending=[True, False, True])
    ideal = d.sort_values(["search_id", "target"], ascending=[True, False])
    return float((dcg(ranked) / dcg(ideal)).mean())


def train_model(tr: pd.DataFrame, cols: list, objective: str, seed: int, rounds: int,
                params: dict | None = None) -> lgb.Booster:
    if objective == "binary":
        data = lgb.Dataset(tr[cols], (tr.target > 0).astype(int),
                           weight=np.where(tr.target == 3, CONTACT_WEIGHT, 1.0))
    else:
        # Выдачи без действий ранкеру ничего не дают: градиент в них нулевой
        tr = tr[tr.groupby("search_id").target.transform("max") > 0]
        data = lgb.Dataset(tr[cols], tr.target, group=tr.groupby("search_id", sort=False).size().to_numpy())
    return lgb.train({**LGB_PARAMS, **(params or {}), "objective": objective, "seed": seed}, data, rounds)


def predict_blend(tr: pd.DataFrame, te: pd.DataFrame, cols: list, scale: float) -> np.ndarray:
    blend = np.zeros(len(te))
    for objective, rounds in ROUNDS.items():
        for seed in SEEDS:
            model = train_model(tr, cols, objective, seed, int(rounds * scale))
            pred = pd.Series(model.predict(te[cols]), index=te.index)
            # Складываю ранги, а не скоры: у xendcg и binary разные шкалы
            blend += pred.groupby(te["search_id"], sort=False).rank(pct=True).to_numpy()
            log.info("обучил %s, сид %d", objective, seed)
    return blend / (len(ROUNDS) * len(SEEDS))


def main() -> None:
    ap = argparse.ArgumentParser(description="Ранжирование объявлений: обучение и ответ для теста")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--output", default="submission.csv")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    ids = {"search_id": "string", "item_id": "string"}
    train = pd.read_csv("train.csv.gz", dtype=ids)
    if args.validate:
        test = train[train.day.isin(VALID_DAYS)]
        train, scale = train[~train.day.isin(VALID_DAYS)], 1.0
    else:
        test, scale = pd.read_csv("test.csv.gz", dtype=ids), FULL_TRAIN_SCALE

    corpus = pd.concat([train.title, test.title, train["query"], test["query"]]).dropna().drop_duplicates()
    char, word = fit_tfidf(corpus)
    tr, te = make_features(train, char, word), make_features(test, char, word)
    cols = feature_cols(tr)
    log.info("построил %d признаков: train %s, test %s", len(cols), tr.shape, te.shape)

    te["score"] = predict_blend(tr, te, cols, scale)
    if args.validate:
        log.info("NDCG@10 на моей валидации: %.5f", ndcg_at_10(te))
        return

    sub = pd.read_csv("sample_submission.csv", dtype=ids)[KEY].merge(
        te[KEY + ["score"]], on=KEY, how="left", validate="one_to_one")
    if sub.score.isna().any():
        raise ValueError(f"не нашёл скор для {sub.score.isna().sum()} пар")
    sub.to_csv(args.output, index=False, float_format="%.8f")
    log.info("записал %s, строк: %d", args.output, len(sub))


if __name__ == "__main__":
    main()
