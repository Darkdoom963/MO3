"""Генерация данных варианта (seed = 10000 + 100*Q + N). Данные -> data/points.csv"""
import json, os
import numpy as np
import pandas as pd


def get_seed(cfg):
    return 10000 + 100 * cfg["Q"] + cfg["N"]


def make_points(n, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "id": np.arange(n),
        "name": [f"P{k + 1:02d}" for k in range(n)],
        "x_km": rng.uniform(0, 100, n).round(1),
        "y_km": rng.uniform(0, 100, n).round(1),
        "demand": rng.integers(10, 101, n),   # заказов/сутки
    })


def main():
    cfg = json.load(open("config.json"))
    os.makedirs("data", exist_ok=True)
    df = make_points(cfg["n_points"], get_seed(cfg))
    df.to_csv("data/points.csv", index=False)
    json.dump({"seed": get_seed(cfg)}, open("data/meta.json", "w"))
    print("data/points.csv создан, seed =", get_seed(cfg))


if __name__ == "__main__":
    main()