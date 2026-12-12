"""Сколько финальный пайплайн тратит на один запрос теста: признаки и шесть моделей, один поток CPU."""
import time

import numpy as np

from common import ROUNDS, SEEDS, load_split, make_features, rank_in_search, read, train_model
from solution import FULL_TRAIN_SCALE

N_REQUESTS = 500


def percentiles(seconds: list) -> str:
    ms = np.asarray(seconds) * 1000
    return "  ".join(f"p{p}={np.percentile(ms, p):6.2f} мс" for p in (50, 95, 99))


def main() -> None:
    s = load_split()
    cols, char, word = s["cols"], s["char"], s["word"]
    # Деревьев столько же, сколько в финале на всём train
    models = [train_model(s["tr"], cols, objective, seed, int(rounds * FULL_TRAIN_SCALE))
              for objective, rounds in ROUNDS.items() for seed in SEEDS]
    print("деревьев в моделях:", [m.num_trees() for m in models], flush=True)

    raw = read("test.csv.gz")
    sids = raw.search_id.drop_duplicates().sample(N_REQUESTS, random_state=0)
    groups = dict(tuple(raw[raw.search_id.isin(set(sids))].groupby("search_id")))
    t_feat, t_pred, t_total, sizes = [], [], [], []
    for sid in sids:
        request = groups[sid]
        t0 = time.perf_counter()
        f = make_features(request, char, word)
        t1 = time.perf_counter()
        score = sum(rank_in_search(f, m.predict(f[cols], num_threads=1)) for m in models)
        np.lexsort((f.item_id.to_numpy(), -score))[:10]
        t2 = time.perf_counter()
        t_feat.append(t1 - t0)
        t_pred.append(t2 - t1)
        t_total.append(t2 - t0)
        sizes.append(len(request))
    print(f"объявлений в запросе: медиана {np.median(sizes):.0f}, максимум {max(sizes)}")
    print("признаки (pandas + TF-IDF):", percentiles(t_feat))
    print("шесть моделей            :", percentiles(t_pred))
    print("всего                    :", percentiles(t_total))


if __name__ == "__main__":
    main()
