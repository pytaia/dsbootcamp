"""Предел для любого метода: сколько «своей» привлекательности у объявления модель не видит.

Если ошибки модели на двух показах одного объявления в разных выдачах связаны,
их ковариация равна дисперсии неучтённого эффекта объявления. Повторы
«пользователь–объявление» для этого не нужны.
"""
import numpy as np
import pandas as pd

from ceiling_features import class_probs, oracle
from common import load_split, read


def pair_sums(key: pd.Series, r: np.ndarray, q: np.ndarray, sid: pd.Series) -> tuple:
    d = pd.DataFrame({"k": key.to_numpy(), "r": r, "q": q, "s": sid.to_numpy()}).drop_duplicates(["k", "s"])
    g = d.groupby("k")
    m = g.r.size()
    return ((g.r.sum() ** 2 - (d.r ** 2).groupby(d.k).sum()).sum(),
            (g.q.sum() ** 2 - (d.q ** 2).groupby(d.k).sum()).sum(),
            (m * (m - 1)).sum())


def residual_cov(outer: pd.Series, r, q, sid, exclude: pd.Series | None = None) -> tuple:
    """Средняя ковариация ошибок по парам показов с общим `outer` (кроме пар с общим `exclude`)."""
    so, qo, po = pair_sums(outer, r, q, sid)
    if exclude is not None:
        se, qe, pe = pair_sums(exclude, r, q, sid)
        so, qo, po = so - se, qo - qe, po - pe
    return so / po, qo / po, int(po // 2)


def tau2(cov: float, qq: float) -> float:
    """Эффект мультипликативный: p = q·exp(η − τ²/2), отсюда Cov = E[q_a q_b]·(e^τ² − 1)."""
    return float(np.log1p(max(cov, 0.0) / qq))


def history_reliability(t2: float) -> None:
    """Какую долю эффекта можно восстановить по истории показов объявления в train."""
    tr, te = read("train.csv.gz", usecols=["search_id", "item_id", "target"]), read("test.csv.gz", usecols=["item_id"])
    m = te.item_id.map(tr.groupby("item_id").search_id.nunique()).fillna(0).to_numpy()
    snr = m * (tr.target > 0).mean() * np.expm1(t2)
    rel = snr / (1 + snr)
    print(f"в тесте с историей {np.mean(m > 0):.3f} объявлений, медиана показов {np.median(m[m > 0]):.0f}; "
          f"восстановимо по истории {rel.mean():.4f} дисперсии эффекта")


def main() -> None:
    s = load_split()
    tr, va, cols = s["tr"], s["va"], s["cols"]
    p1, p3 = class_probs(tr, va, cols)
    q = p1 + p3
    r = (va.target.to_numpy() > 0) - q
    item, day = va.item_id.astype(str), va.day.astype(str)
    effects = {
        "объявление": residual_cov(item, r, q, va.search_id),
        "объявление, разные дни": residual_cov(item, r, q, va.search_id, exclude=item + "|" + day),
        "одинаковый заголовок": residual_cov(va.title.fillna("<нет>"), r, q, va.search_id),
    }
    for name, (cov, qq, pairs) in effects.items():
        print(f"{name:24s}: пар {pairs:8d}, ковариация {cov:.2e}, τ² = {tau2(cov, qq):.3f}")
    history_reliability(tau2(*effects["объявление"][:2]))

    sid = pd.factorize(va.search_id)[0]
    item_code = pd.factorize(va.item_id, sort=True)[0]
    title_code = pd.factorize(va.title.fillna("<нет>"))[0]
    t = va.target.to_numpy()
    n_pos, n3 = np.bincount(sid, t > 0).astype(int), np.bincount(sid, t == 3).astype(int)
    r3 = p3 / np.maximum(q, 1e-12)
    rng = np.random.default_rng(1)

    def with_effect(codes: np.ndarray, t2: float) -> float:
        """Оракул, который вдобавок знает эффект силы τ² на уровне `codes`."""
        eta = rng.normal(0, np.sqrt(t2), codes.max() + 1)[codes] if t2 > 0 else 0.0
        p = np.clip(q * np.exp(eta - t2 / 2), 1e-6, 0.999)
        return oracle(sid, item_code, p, r3, n_pos, n3, rng)[0]

    base = with_effect(item_code, 0.0)
    print(f"оракул только на моих признаках: NDCG {base:.4f}")
    for t2 in (0.05, 0.1, 0.2, 0.4, 0.6):
        print(f"  + эффект объявления τ²={t2:<4}: NDCG {with_effect(item_code, t2):.4f}", flush=True)
    for name, codes in (("одинаковый заголовок", title_code), ("объявление", item_code)):
        t2 = tau2(*effects[name][:2])
        print(f"  + идеальное знание «{name}» (τ²={t2:.2f}): NDCG {with_effect(codes, t2):.4f}", flush=True)


if __name__ == "__main__":
    main()
