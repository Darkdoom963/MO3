"""Жадная эвристика: p раз добавляем пункт, дающий наибольшее снижение стоимости."""
import time
import numpy as np


def greedy_pmedian(w, D, p, forbidden=()):
    t = time.perf_counter()
    n = len(w)
    cur = np.full(n, np.inf)
    opened = []
    for _ in range(p):
        best, bj = np.inf, None
        for j in range(n):
            if j in opened or j in forbidden:
                continue
            cost = (w * np.minimum(cur, D[:, j])).sum()
            if cost < best:
                best, bj = cost, j
        opened.append(bj)
        cur = np.minimum(cur, D[:, bj])
    return sorted(opened), float((w * cur).sum()), time.perf_counter() - t