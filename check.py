"""Независимая проверка на NumPy (без обращения к объекту солвера)."""
import numpy as np


def check_solution(xy, w, p, y, X, obj_solver, forbidden=(), tol=1e-7, int_tol=1e-6):
    n = len(w)
    D = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)   # своё вычисление расстояний
    checks = []

    def add(name, ok, val):
        checks.append((name, bool(ok), float(val)))

    add("границы 0<=x,y<=1", min(X.min(), y.min()) >= -tol and max(X.max(), y.max()) <= 1 + tol,
        max(X.max(), y.max()))
    add("y целочисленны", np.abs(y - np.round(y)).max() <= int_tol, np.abs(y - np.round(y)).max())
    add("каждый клиент обслужен: sum_j x_ij = 1", np.abs(X.sum(1) - 1).max() <= tol,
        np.abs(X.sum(1) - 1).max())
    add("связка x_ij <= y_j", (X - y[None, :]).max() <= tol, (X - y[None, :]).max())
    add("ровно p пунктов: sum y = p", abs(y.sum() - p) <= tol, abs(y.sum() - p))
    add("закрытые кандидаты не используются",
        all(y[j] <= tol for j in forbidden), max([y[j] for j in forbidden], default=0))
    obj = float((w[:, None] * D * X).sum())
    add("цель пересчитана = цель солвера", abs(obj - obj_solver) <= 1e-6 * max(1, abs(obj)),
        abs(obj - obj_solver))
    open_ = np.where(y > 0.5)[0]
    true_obj = float((w * D[:, open_].min(1)).sum()) if len(open_) else float("nan")
    return dict(checks=checks, all_ok=all(c[1] for c in checks),
                obj_recomputed=obj, obj_true_nearest=true_obj)