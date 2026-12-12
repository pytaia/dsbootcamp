"""Факты о данных, на которые я опираюсь в решении, и проверка устаревшей истории пользователя."""
import numpy as np
import pandas as pd

from common import load_split, ndcg_at_10, read, train_model

HOURS = ["user_item_hours_since_view", "user_logcat_hours_since_view"]
STALE = HOURS + ["user_views_7d", "user_logcat_views_7d", "user_history_present"]


def describe_data() -> None:
    tr, te = read("train.csv.gz"), read("test.csv.gz")
    sizes = tr.groupby("search_id").size()
    top = tr.groupby("search_id").target.max()
    pos = (tr.target > 0).groupby(tr.search_id).sum()[top > 0]
    print(f"train {tr.shape}, дни {sorted(tr.day.unique().tolist())}; test {te.shape}, дни {sorted(te.day.unique().tolist())}")
    print("доли target:", tr.target.value_counts(normalize=True).round(4).to_dict())
    print(f"выдач с действием {(top > 0).mean():.3f}, с контактом {(top == 3).mean():.3f}; "
          f"объявлений с действием в активной выдаче: медиана {pos.median():.0f}, среднее {pos.mean():.2f}")
    print("размер выдачи (10/50/90%):", sizes.quantile([.1, .5, .9]).to_dict())
    print(f"в тесте знакомых объявлений {te.item_id.isin(set(tr.item_id)).mean():.3f}, "
          f"запросов {te['query'].isin(set(tr['query'])).mean():.3f}, "
          f"общих выдач {len(set(tr.search_id) & set(te.search_id))}")
    sorted_ids = tr.groupby("search_id", sort=False).item_id.apply(lambda s: s.is_monotonic_increasing).all()
    print("строки внутри выдачи отсортированы по item_id:", bool(sorted_ids))
    print("средний pctr по target:", tr.groupby("target").pctr.mean().round(4).to_dict())
    for name, d in (("train", tr), ("test", te)):
        by_day = d.groupby("day").agg(history=("user_history_present", "mean"),
                                      views=("user_views_7d", "mean"),
                                      hours=("user_logcat_hours_since_view", "median"))
        print(f"история пользователя по дням ({name}):\n{by_day.round(3).to_string()}")


def make_stale(va: pd.DataFrame, lag_days: int, rng: np.random.Generator) -> pd.DataFrame:
    """Делаю валидацию похожей на тест: часы с просмотра растут, часть свежей истории пропадает."""
    v = va.copy()
    v[HOURS] = v[HOURS] + 24 * lag_days
    lost = rng.random(len(v)) < min(0.6, 0.15 * lag_days)
    v.loc[lost, "user_item_views_7d"] = 0
    v.loc[lost, "user_item_hours_since_view"] = np.nan
    v[["user_views_7d", "user_logcat_views_7d"]] *= max(0.4, 1 - 0.12 * lag_days)
    return v


def check_staleness() -> None:
    s = load_split()
    variants = [("все признаки", s["cols"]), ("без устаревающих", [c for c in s["cols"] if c not in STALE])]
    for name, cols in variants:
        model = train_model(s["tr"], cols, "rank_xendcg", seed=0, rounds=650)
        scores = []
        for lag in (0, 2, 4):
            v = make_stale(s["va"], lag, np.random.default_rng(lag))
            scores.append(f"{lag} дн. {ndcg_at_10(v.assign(score=model.predict(v[cols]))):.4f}")
        print(f"{name:18s} история устарела на " + ", ".join(scores), flush=True)


if __name__ == "__main__":
    describe_data()
    check_staleness()
