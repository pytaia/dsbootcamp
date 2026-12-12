"""Предел метрики для моих признаков: кривая обучения, оракул и шум оценки на тесте."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares

from common import DISCOUNT, LGB_PARAMS, TOP_K, active, load_split, ndcg_at_10, within_auc

CUM_DISC = np.r_[0.0, np.cumsum(DISCOUNT)]
TEST_ACTIVE_SEARCHES = 9700
N_MC = 30


def learning_curve(tr: pd.DataFrame, va: pd.DataFrame, cols: list) -> None:
    """Качество на train сверху, на valid снизу; обе кривые сходятся к пределу для этих признаков."""
    sids = np.random.default_rng(0).permutation(tr.search_id.unique().to_numpy(dtype=object))
    vv = active(va)
    dva_group = vv.groupby("search_id", sort=False).size().to_numpy()
    rows = []
    for frac in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0):
        sub = active(tr[tr.search_id.isin(set(sids[: int(len(sids) * frac)]))])
        dtr = lgb.Dataset(sub[cols], sub.target, group=sub.groupby("search_id", sort=False).size().to_numpy())
        dva = lgb.Dataset(vv[cols], vv.target, group=dva_group, reference=dtr)
        params = {**LGB_PARAMS, "objective": "rank_xendcg", "seed": 0, "metric": "ndcg", "eval_at": [TOP_K]}
        m = lgb.train(params, dtr, 4000, valid_sets=[dva], callbacks=[lgb.early_stopping(150, verbose=False)])
        it = m.best_iteration
        rows.append((sub.search_id.nunique(), ndcg_at_10(sub.assign(score=m.predict(sub[cols], num_iteration=it))),
                     ndcg_at_10(va.assign(score=m.predict(va[cols], num_iteration=it)))))
        print(f"активных выдач {rows[-1][0]:6d}: train {rows[-1][1]:.4f}, valid {rows[-1][2]:.4f}", flush=True)

    n, m_tr, m_va = map(np.array, zip(*rows))
    x = np.log(n / n[0])

    def resid(t):
        lim, a, c, b = t
        return np.r_[m_tr - (lim + a * np.exp(-b * x)), m_va - (lim - c * np.exp(-b * x))]

    fit = min((least_squares(resid, (0.32, 0.04, 0.03, b0), bounds=([0.29, 0, 0, 0.01], [0.4, 1, 1, 3]))
               for b0 in (0.2, 0.5, 1.0)), key=lambda f: f.cost)
    cov = np.linalg.pinv(fit.jac.T @ fit.jac) * (2 * fit.cost / (len(fit.fun) - 4))
    print(f"предел для этих признаков: {fit.x[0]:.4f} ± {np.sqrt(cov[0, 0]):.4f}")
    print(f"прирост на valid за удвоение данных: +{np.polyfit(np.log2(n), m_va, 1)[0]:.4f}")


def class_probs(tr: pd.DataFrame, va: pd.DataFrame, cols: list) -> tuple:
    """Откалиброванные P(открытие без контакта) и P(контакт)."""
    params = {k: v for k, v in LGB_PARAMS.items() if k != "label_gain"}
    params.update(objective="multiclass", num_class=3, seed=0)
    m = lgb.train(params, lgb.Dataset(tr[cols], tr.target.map({0: 0, 1: 1, 3: 2})), 700)
    p = m.predict(va[cols])
    return p[:, 1], p[:, 2]


def positions(sid: np.ndarray, score: np.ndarray, item: np.ndarray) -> np.ndarray:
    order = np.lexsort((item, -score, sid))
    s = sid[order]
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    pos = np.empty(len(score), int)
    pos[order] = np.arange(len(s)) - np.repeat(starts, np.diff(np.r_[starts, len(s)]))
    return pos


def sharpen(q: np.ndarray, k: float) -> np.ndarray:
    """Делаю вероятности резче в k раз в логитах, сохраняя среднюю частоту действий."""
    lg = np.log(q / (1 - q))
    c = brentq(lambda c: (1 / (1 + np.exp(-(k * lg + c)))).mean() - q.mean(), -50, 50)
    return 1 / (1 + np.exp(-(k * lg + c)))


def oracle(sid, item, q, r3, n_pos, n3, rng) -> tuple:
    """Ожидаемый NDCG ранжировщика, который знает истинные q.

    Число действий в каждой выдаче беру фактическое, а какие именно объявления «выстрелят»,
    разыгрываю пропорционально шансам (Gumbel-top-k).
    """
    pos = positions(sid, q * (1 + 2 * r3), item)
    disc = np.where(pos < TOP_K, DISCOUNT[np.minimum(pos, TOP_K - 1)], 0.0)
    lo = np.log(q / (1 - q))
    lr = np.log(np.clip(r3, 1e-9, 1 - 1e-9) / np.clip(1 - r3, 1e-9, 1))
    act = n_pos > 0
    idcg = 3 * CUM_DISC[np.minimum(n3, TOP_K)] + CUM_DISC[np.minimum(n_pos, TOP_K)] - CUM_DISC[np.minimum(n3, TOP_K)]
    vals, label = [], None
    for _ in range(N_MC):
        rk = pd.Series(-(lo + rng.gumbel(size=len(q)))).groupby(sid).rank(method="first").to_numpy()
        hit = rk <= n_pos[sid]
        rk3 = pd.Series(-np.where(hit, lr + rng.gumbel(size=len(q)), -np.inf)).groupby(sid).rank(method="first")
        label = np.where(hit, np.where(rk3.to_numpy() <= n3[sid], 3.0, 1.0), 0.0)
        dcg = np.bincount(sid, label * disc, sid.max() + 1)
        vals.append((dcg[act] / idcg[act]).mean())
    return float(np.mean(vals)), within_auc(sid, q * (1 + 2 * r3), label)


def ladder(va: pd.DataFrame, p1: np.ndarray, p3: np.ndarray) -> None:
    sid = pd.factorize(va.search_id)[0]
    item = pd.factorize(va.item_id, sort=True)[0]
    t = va.target.to_numpy()
    n_pos, n3 = np.bincount(sid, t > 0).astype(int), np.bincount(sid, t == 3).astype(int)
    q, r3 = np.clip(p1 + p3, 1e-6, 1 - 1e-6), p3 / np.maximum(p1 + p3, 1e-12)
    print(f"реальная модель: NDCG {ndcg_at_10(va.assign(score=p1 + 3 * p3)):.4f}, "
          f"AUC внутри выдачи {within_auc(sid, p1 + 3 * p3, t):.4f}")
    rng = np.random.default_rng(0)
    for k in (1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0):
        m, auc = oracle(sid, item, sharpen(q, k), r3, n_pos, n3, rng)
        print(f"оракул k={k:<5}: NDCG {m:.4f}, AUC {auc:.4f}", flush=True)


def sampling_error(va: pd.DataFrame, pred: np.ndarray) -> None:
    per_search = [ndcg_at_10(g) for _, g in active(va.assign(score=pred)).groupby("search_id")][:4000]
    se = np.std(per_search) / np.sqrt(TEST_ACTIVE_SEARCHES)
    print(f"разброс NDCG по выдаче {np.std(per_search):.3f}; ошибка оценки на тесте ±{se:.4f} (95%: ±{2 * se:.4f})")


def main() -> None:
    s = load_split()
    tr, va, cols = s["tr"], s["va"], s["cols"]
    learning_curve(tr, va, cols)
    p1, p3 = class_probs(tr, va, cols)
    ladder(va, p1, p3)
    sampling_error(va, p1 + 3 * p3)


if __name__ == "__main__":
    main()
