"""Построение и решение MILP (p-медиана) через scipy.optimize.milp (HiGHS)."""
import time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix


def dist_matrix(xy):
    return np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))  # км


def build(w, D, p, forbidden=(), form="strong", M=None):
    """
    Переменные: y_j in {0,1} (индексы 0..n-1) - открыть пункт j;
                x_ij in [0,1] (индекс n+i*n+j) - доля спроса i, обслуживаемая j.
    form="strong": x_ij <= y_j  (n^2 ограничений)
    form="agg":    sum_i x_ij <= M*y_j  (big-M, n ограничений)
    """
    n = len(w)
    nv = n + n * n
    c = np.zeros(nv)
    c[n:] = (w[:, None] * D).ravel()          # заказы/сут * км
    nrows = n + 1 + (n * n if form == "strong" else n)
    A = lil_matrix((nrows, nv))
    lb = np.full(nrows, -np.inf)
    ub = np.zeros(nrows)
    r = 0
    for i in range(n):                         # каждый клиент обслужен полностью
        for j in range(n):
            A[r, n + i * n + j] = 1
        lb[r] = ub[r] = 1
        r += 1
    A[r, :n] = 1                               # ровно p пунктов
    lb[r] = ub[r] = p
    r += 1
    if form == "strong":
        for i in range(n):
            for j in range(n):
                A[r, n + i * n + j] = 1
                A[r, j] = -1
                r += 1
    else:
        M = n if M is None else M
        for j in range(n):
            for i in range(n):
                A[r, n + i * n + j] = 1
            A[r, j] = -M
            r += 1
    lo = np.zeros(nv)
    hi = np.ones(nv)
    for j in forbidden:                        # закрытые кандидаты
        hi[j] = 0
    integ = np.zeros(nv)
    integ[:n] = 1
    return dict(c=c, A=A.tocsr(), lb=lb, ub=ub, lo=lo, hi=hi, integrality=integ, n=n)

def solve(m, relax=False, time_limit=60, disp=False):
    integ = np.zeros_like(m["integrality"]) if relax else m["integrality"]
    t = time.perf_counter()
    res = milp(m["c"], constraints=LinearConstraint(m["A"], m["lb"], m["ub"]),
               bounds=Bounds(m["lo"], m["hi"]), integrality=integ,
               options={"time_limit": time_limit, "presolve": True,
                        "mip_rel_gap": 1e-9, "disp": disp})
    dt = time.perf_counter() - t
    return dict(status=res.status, message=res.message,
                obj=float(res.fun) if res.x is not None else np.nan,
                x=res.x, time=dt,
                nodes=getattr(res, "mip_node_count", None),
                gap=getattr(res, "mip_gap", None),
                bound=getattr(res, "mip_dual_bound", None))


def interpret(status):
    return {
        0: "optimal: найден оптимум, доказанный солвером (в пределах mip_rel_gap)",
        1: "лимит времени/итераций: решение может быть неоптимальным, смотреть gap",
        2: "infeasible: ограничения несовместны (напр. p больше числа открытых кандидатов)",
        3: "unbounded: цель неограничена (для этой модели невозможно, цель >= 0)",
        4: "иная ошибка солвера / численные проблемы",
    }.get(status, "неизвестный статус")