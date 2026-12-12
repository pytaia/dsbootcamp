"""Сравнение, на котором держится выбор решения: бейзлайны, лоссы и вклад групп признаков."""
import numpy as np

from common import ROUNDS, SEEDS, load_split, ndcg_at_10, rank_in_search, train_model

TFIDF = ["cos_char", "cos_word", "cos_char_rank", "cos_char_minus_max", "cos_word_minus_mean"]
RELATIVE = ["pctr_rank", "pctr_minus_max", "pctr_minus_mean", "pctr_z", "pctr_share", "price_rank_pct",
            "log_price_minus_median", "age_rank_pct", "item_seen_views_rank"]


def main() -> None:
    s = load_split()
    tr, va, cols = s["tr"], s["va"], s["cols"]

    def report(name: str, pred: np.ndarray) -> None:
        print(f"{name:38s} {ndcg_at_10(va.assign(score=pred)):.4f}", flush=True)

    report("случайный порядок", np.random.default_rng(0).random(len(va)))
    report("сортировка по pctr", va.pctr.to_numpy())

    runs = [
        ("binary, вес контакта 3", "binary", cols, None),
        ("rank_xendcg", "rank_xendcg", cols, None),
        ("lambdarank", "lambdarank", cols, None),
        ("xendcg без TF-IDF", "rank_xendcg", [c for c in cols if c not in TFIDF], None),
        ("xendcg без признаков внутри выдачи", "rank_xendcg", [c for c in cols if c not in RELATIVE], None),
        ("xendcg с category", "rank_xendcg", cols + ["category"], None),
        ("xendcg, 31 лист вместо 15", "rank_xendcg", cols, {"num_leaves": 31}),
    ]
    for name, objective, use, params in runs:
        model = train_model(tr, use, objective, seed=0, rounds=ROUNDS.get(objective, 650), params=params)
        report(name, model.predict(va[use]))

    blend = sum(rank_in_search(va, train_model(tr, cols, objective, seed, rounds).predict(va[cols]))
                for objective, rounds in ROUNDS.items() for seed in SEEDS)
    report("финальный бленд (6 моделей)", blend)


if __name__ == "__main__":
    main()
