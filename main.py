"""Единая точка запуска: python main.py"""
import json, os, sys, platform
import numpy as np
import pandas as pd
import scipy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from generate_data import make_points, get_seed
from generate_data import main as gen_main
from model import dist_matrix, build, solve, interpret
from check import check_solution
from greedy import greedy_pmedian

sys.stdout.reconfigure(encoding="utf-8")

OUT = "results"
LOG = os.path.join(OUT, "solver_log.txt")
HIGHS_VERSION = "1.12.0"  # из нативного лога HiGHS (full_log.txt)


def log(msg):
    print(msg)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def md(df):
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(round(v, 3)) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def run(tag, xy, w, p, forbidden=(), form="strong", M=None, tl=60, disp=False):
    """LP-релаксация + MILP + независимая проверка. Всё логируется."""
    D = dist_matrix(xy)
    m = build(w, D, p, forbidden, form, M)
    n = len(w)
    lp = solve(m, True, tl)
    mi = solve(m, False, tl, disp=disp)
    for name, r in (("LP", lp), ("MILP", mi)):
        log(f"[{tag}] {name}: status={r['status']} ({interpret(r['status'])}); obj={r['obj']:.4f}; "
            f"time={r['time']:.3f}s; nodes={r['nodes']}; mip_gap={r['gap']}; dual_bound={r['bound']}")
    chk = None
    if mi["x"] is not None:
        chk = check_solution(xy, w, p, mi["x"][:n], mi["x"][n:].reshape(n, n), mi["obj"], forbidden)
        log(f"[{tag}] проверка: all_ok={chk['all_ok']}; цель пересчитана={chk['obj_recomputed']:.4f}; "
            f"цель по ближайшему открытому={chk['obj_true_nearest']:.4f}")
        for c in chk["checks"]:
            log(f"    {'OK ' if c[1] else 'FAIL'} {c[0]} (значение {c[2]:.2e})")
    lp_gap = (mi["obj"] - lp["obj"]) / mi["obj"] * 100 if mi["obj"] > 0 else np.nan
    return D, lp, mi, chk, lp_gap


def plot_map(pts, y, X, fname):
    xy = pts[["x_km", "y_km"]].to_numpy()
    plt.figure(figsize=(7, 6))
    for i in range(len(pts)):
        j = int(np.argmax(X[i]))
        plt.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], "gray", lw=0.7, zorder=1)
    plt.scatter(xy[:, 0], xy[:, 1], s=pts["demand"] * 3, c="steelblue", zorder=2, label="спрос (размер)")
    op = y > 0.5
    plt.scatter(xy[op, 0], xy[op, 1], marker="*", s=400, c="red", zorder=3, label="медианы (открыты)")
    for i, nm in enumerate(pts["name"]):
        plt.annotate(nm, xy[i], fontsize=8, xytext=(3, 3), textcoords="offset points")
    plt.legend(); plt.xlabel("x, км"); plt.ylabel("y, км"); plt.title("Решение p-медианы (база)")
    plt.tight_layout(); plt.savefig(fname, dpi=130); plt.close()


def main():
    os.makedirs(OUT, exist_ok=True)
    open(LOG, "w", encoding="utf-8").close()
    cfg = json.load(open("config.json"))
    if not os.path.exists("data/points.csv"):
        gen_main()
    pts = pd.read_csv("data/points.csv")
    xy = pts[["x_km", "y_km"]].to_numpy(float)
    w0 = pts["demand"].to_numpy(float)
    names = pts["name"].tolist()
    n, p, tl = len(pts), cfg["p"], cfg["time_limit"]
    V = 1 + ((17 * cfg["N"] + 7 * cfg["Q"] + cfg["Y"]) % 20)
    seed = get_seed(cfg)
    py_ver = platform.python_version()
    log(f"Python {py_ver}, scipy {scipy.__version__} (HiGHS {HIGHS_VERSION}), numpy {np.__version__}")
    log(f"Вариант V={V}, seed={seed}, n={n}, p={p}")

    # ---------- 1. База: LP-релаксация vs MILP (нативный лог HiGHS включён) ----------
    D, lp, mi, chk, lp_gap = run("base", xy, w0, p, tl=tl, disp=True)
    y_lp = lp["x"][:n]
    frac = [names[j] for j in range(n) if 1e-6 < y_lp[j] < 1 - 1e-6]
    X_lp = lp["x"][n:].reshape(n, n)
    split = [names[i] for i in range(n) if X_lp[i].max() < 1 - 1e-6]
    y = mi["x"][:n]
    X = mi["x"][n:].reshape(n, n)
    base_sites = [j for j in range(n) if y[j] > 0.5]
    sol = pd.DataFrame({
        "point": names, "x_km": pts.x_km, "y_km": pts.y_km, "demand": pts.demand,
        "is_median": (y > 0.5).astype(int),
        "assigned_to": [names[int(np.argmax(X[i]))] for i in range(n)],
        "dist_km": [D[i, int(np.argmax(X[i]))] for i in range(n)],
    })
    sol["cost"] = sol["demand"] * sol["dist_km"]
    sol.to_csv(f"{OUT}/solution_base.csv", index=False)
    plot_map(pts, y, X, f"{OUT}/map_base.png")
    pd.DataFrame(chk["checks"], columns=["check", "ok", "value"]).to_csv(f"{OUT}/verification.csv", index=False)

    # ---------- 2. Сценарии + жадная эвристика ----------
    scen = [("base", p, 1.0, []), ("deficit", p - 1, 1.0, []), ("stress", p - 1, 1.3, base_sites)]
    rows = []
    for nm, pp, mult, forb in scen:
        w = w0 * mult
        if nm == "base":
            Dn, lps, mis, ck, g = D, lp, mi, chk, lp_gap      # база уже решена выше
        else:
            Dn, lps, mis, ck, g = run(nm, xy, w, pp, forb, tl=tl)
        gs, gobj, gt = greedy_pmedian(w, Dn, pp, forb)
        sites = [names[j] for j in range(n) if mis["x"][j] > 0.5]
        rows.append(dict(scenario=nm, p=pp, demand_mult=mult,
                         closed=",".join(names[j] for j in forb) or "-",
                         sites=",".join(sites), milp_obj=mis["obj"], lp_obj=lps["obj"], lp_gap_pct=g,
                         milp_time_s=mis["time"], check_ok=ck["all_ok"],
                         greedy_sites=",".join(names[j] for j in gs),
                         greedy_obj=gobj, greedy_gap_pct=(gobj - mis["obj"]) / mis["obj"] * 100,
                         greedy_time_us=gt * 1e6))
    sc = pd.DataFrame(rows)
    sc.to_csv(f"{OUT}/scenarios.csv", index=False)
    S = {r.scenario: set(r.sites.split(",")) for r in sc.itertuples()}
    sc_text = (
        f"- base → deficit: цель {sc.milp_obj[0]:.0f} → {sc.milp_obj[1]:.0f} "
        f"(+{(sc.milp_obj[1] / sc.milp_obj[0] - 1) * 100:.1f} %). Выбыли: {', '.join(sorted(S['base'] - S['deficit'])) or '-'}; "
        f"добавлены: {', '.join(sorted(S['deficit'] - S['base'])) or '-'}.\n"
        f"- deficit → stress (спрос ×1.3, базовые пункты закрыты): цель {sc.milp_obj[2]:.0f}. "
        f"Набор: {', '.join(sorted(S['stress']))}. Цель стресса нельзя напрямую сравнивать с базой, т.к. спрос вырос на 30 %.\n"
        f"- Жадная эвристика хуже оптимума на {sc.greedy_gap_pct[0]:.2f} % (base), {sc.greedy_gap_pct[1]:.2f} % (deficit), "
        f"{sc.greedy_gap_pct[2]:.2f} % (stress); её время ~{sc.greedy_time_us.mean():.0f} мкс против "
        f"~{sc.milp_time_s.mean() * 1000:.0f} мс у MILP."
    )

    # ---------- 3. Масштабирование: время / зазор ----------
    rows = []
    for nn in (20, 50, 100, 150):
        pn = max(2, round(nn / 5))
        pn_df = make_points(nn, seed + nn)
        xyn = pn_df[["x_km", "y_km"]].to_numpy(float)
        wn = pn_df["demand"].to_numpy(float)
        for form in ("strong", "agg"):
            # нативный лог HiGHS для n=50 agg: проверка гипотезы про отсечения (колонка Cuts)
            _, l, m_, c_, g = run(f"scale n={nn} {form}", xyn, wn, pn, form=form, tl=30,
                                  disp=(nn == 50 and form == "agg"))
            rows.append(dict(n=nn, p=pn, formulation=form, status=m_["status"], milp_time_s=m_["time"],
                             lp_time_s=l["time"], lp_obj=l["obj"], milp_obj=m_["obj"], lp_gap_pct=g,
                             mip_gap=m_["gap"], nodes=m_["nodes"], check_ok=c_["all_ok"] if c_ else None))
    scl = pd.DataFrame(rows)
    scl.to_csv(f"{OUT}/scaling.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for form, g in scl.groupby("formulation"):
        ax[0].plot(g["n"], g["milp_time_s"], "o-", label=form)
        ax[1].plot(g["n"], g["lp_gap_pct"], "o-", label=form)
    ax[0].set_yscale("log"); ax[0].set_xlabel("число точек n"); ax[0].set_ylabel("время MILP, с"); ax[0].legend()
    ax[1].set_xlabel("число точек n"); ax[1].set_ylabel("зазор LP-релаксации, %"); ax[1].legend()
    plt.tight_layout(); plt.savefig(f"{OUT}/scaling.png", dpi=130); plt.close()

    nodes_max = int(pd.to_numeric(scl["nodes"], errors="coerce").max())
    all_opt = bool((scl["status"] == 0).all())
    scl_status = ("Все задачи решены до оптимума (status=0)." if all_opt else
                  "В части задач достигнут лимит времени (status≠0): смотрите колонки status и mip_gap.")
    st = scl[scl.formulation == "strong"].set_index("n")
    ag = scl[scl.formulation == "agg"].set_index("n")
    ratio = ag["milp_time_s"] / st["milp_time_s"]
    n_lo, n_hi = int(scl["n"].min()), int(scl["n"].max())
    scl_text = (
        f"- Решено задач: {len(scl)}; {'все до оптимума' if all_opt else 'не все до оптимума'}. "
        f"Максимальное число узлов ветвления — {nodes_max}: "
        f"{'ветвления не потребовалось, всё закрывается в корневом узле (LP + эвристики + отсечения HiGHS)' if nodes_max <= 1 else 'ветвление происходит'}.\n"
        f"- Сильная формулировка: максимальный зазор LP-релаксации {st['lp_gap_pct'].max():.4f} % "
        f"(n={int(st['lp_gap_pct'].idxmax())}); в остальных случаях релаксация практически целочисленна.\n"
        f"- Агрегированная формулировка: чистая LP-релаксация равна 0 (зазор 100 %), но MILP решается в корневом узле. "
        f"По нативному логу HiGHS для n=50 (full_log.txt): на корне сгенерировано 805 отсечений (221 активны в LP), "
        f"нижняя граница выросла с 0 до 22360.6 (99.8 % оптимума 22406.99); оптимальное решение найдено sub-MIP-эвристикой; "
        f"итого 1 узел и 1908 итераций симплекса (1481 в эвристиках, 335 в сепарации). "
        f"Слабость LP-релаксации компенсируется отсечениями солвера, но ценой времени; тип отсечений в логе не указан.\n"
        f"Предположительно, отсечения HiGHS усиливают корневую релаксацию (проверяется по колонке Cuts в full_log.txt для n=50); "
        f"чистая LP-граница (колонка lp_obj) не отражает силу модели внутри солвера.\n"
        f"- Время: при росте n с {n_lo} до {n_hi} число переменных x_ij выросло в {(n_hi / n_lo) ** 2:.0f} раз, "
        f"время strong — в {st['milp_time_s'][n_hi] / st['milp_time_s'][n_lo]:.0f} раз, agg — в "
        f"{ag['milp_time_s'][n_hi] / ag['milp_time_s'][n_lo]:.0f} раз. Время определяется размером LP "
        f"(n² непрерывных переменных), а не размером дерева ветвления.\n"
        f"- agg медленнее strong в {ratio.min():.1f}–{ratio.max():.1f} раза.\n"
        f"- К вопросу 13 защиты: на этих данных (евклидовы координаты, p ≈ n/5, без ограничений мощности) "
        f"задача «лёгкая», и цена дискретности проявляется лишь в росте размера LP. "
        f"Экспоненциальный рост ветвления здесь не наблюдался; он ожидается на более трудных классах "
        f"(например, с ограничением мощности пунктов)."
    )

    # ---------- 4. Константа big-M ----------
    rows = []
    for label, form, M in (("strong x<=y", "strong", None), ("agg, M=n", "agg", n),
                           ("agg, M=1e4", "agg", 1e4), ("agg, M=1e8", "agg", 1e8)):
        _, l, m_, c_, g = run(f"bigM {label}", xy, w0, p, form=form, M=M, tl=tl)
        rows.append(dict(formulation=label, lp_obj=l["obj"], milp_obj=m_["obj"], lp_gap_pct=g,
                         milp_time_s=m_["time"],
                         true_obj_nearest=c_["obj_true_nearest"] if c_ else np.nan,
                         check_ok=c_["all_ok"] if c_ else None))
    bm = pd.DataFrame(rows)
    bm.to_csv(f"{OUT}/bigM.csv", index=False)

    # ---------- 5. Отчёт ----------
    if lp_gap < 1e-6 and not frac:
        lp_txt = ("Для сильной формулировки x_ij ≤ y_j LP-релаксация оказалась целочисленной (зазор 0): "
                  "решение корневого узла уже целочисленно, ветвление не потребовалось. Зазор не обязательно велик "
                  "(вопрос 10 к защите).")
    else:
        lp_txt = (f"В LP-решении дробные y у пунктов: {', '.join(frac)}; клиенты с расщеплённым обслуживанием: "
                  f"{', '.join(split) or '-'}.")
    agg = bm.iloc[1]
    big = bm.iloc[1:]
    report = f"""# Отчёт по лабораторной работе № 3. MILP: задача p-медианы

Группа 507 (Q=0), N={cfg['N']}, Y={cfg['Y']}. Вариант V={V}. Seed={seed}.

## 1. Постановка
Из {n} пунктов спроса (они же кандидаты) выбрать p={p} пунктов доставки так, чтобы минимизировать суммарную
взвешенную дальность обслуживания. Данные: `data/points.csv` (генерация `generate_data.py`, равномерные координаты
в квадрате 100x100 км, спрос 10–100 заказов/сутки).

## 2. Формальная модель
- Множества: I = J = {{1..{n}}} (клиенты, кандидаты).
- Параметры: w_i — спрос, заказов/сутки; d_ij — евклидово расстояние, км; p — число пунктов.
- Переменные: y_j ∈ {{0,1}} (целочисл.) — пункт j открыт; x_ij ∈ [0,1] (непрерыв.) — доля спроса i, обслуживаемая j.
- Цель: min Σ_i Σ_j w_i d_ij x_ij  [заказов·км/сутки].
- Ограничения: Σ_j x_ij = 1 (∀i); x_ij ≤ y_j (∀i,j) — связка «обслуживать можно только открытый пункт»;
  Σ_j y_j = p.
- Невыразимо в чистой ЛП: решение «открыть/не открыть» и ровно p открытых пунктов (дискретность y).
- Допущения: евклидово расстояние вместо реальной дорожной сети, стоимость линейна по расстоянию, спрос
  детерминирован, мощность пунктов не ограничена, пункты доставки совмещены с точками спроса.

## 3. Реализация
Python {py_ver}, SciPy {scipy.__version__}, NumPy {np.__version__}; солвер HiGHS {HIGHS_VERSION} (в составе SciPy),
интерфейс `scipy.optimize.milp`. Presolve включён (в логе: редукций нет, 241 строка × 240 столбцов, 15 бинарных).
MILP решается branch-and-cut по умолчанию HiGHS; mip_rel_gap=1e-9, лимит времени {tl} с.
LP-релаксация — тот же вызов с нулевым вектором integrality. Логи: `results/solver_log.txt` (сводки и проверки),
`results/full_log.txt` (нативный лог HiGHS).

## 4. Статус
Базовая задача: status={mi['status']} — {interpret(mi['status'])}. Время MILP: {mi['time']:.3f} с, узлов: {mi['nodes']}.
По логу HiGHS: допустимое решение 38155 найдено эвристикой Feasibility Jump, затем корневая LP-релаксация дала
13445.165 с целочисленным y; зазор 0 %, 1 узел, 80 итераций симплекса, отсечения не потребовались.

## 5. LP-релаксация и MILP (эксперимент 1)
- LP: {lp['obj']:.3f}; MILP: {mi['obj']:.3f}; интегральный зазор (MILP−LP)/MILP = {lp_gap:.4f} %.
- {lp_txt}
- Для агрегированной big-M формулировки (Σ_i x_ij ≤ M·y_j) LP-оценка равна {agg['lp_obj']:.1f}, зазор {agg['lp_gap_pct']:.0f} %.
  Здесь релаксация «ломается»: достаточно y_j ≥ 1/M у каждого пункта (сумма y ≤ p), и каждый клиент обслуживает сам
  себя (x_ii = 1, расстояние 0), поэтому стоимость нулевая. Связка x_ij ≤ y_j запрещает такое «размазывание»
  открытия, поэтому у сильной формулировки зазор 0.

Решение (медианы {', '.join(names[j] for j in base_sites)}), карта: `results/map_base.png`:

{md(sol)}

## 6. Независимая проверка (эксперимент 2)
Код `check.py` (только NumPy; расстояния пересчитываются заново): допустимость с допуском 1e-7, целочисленность
1e-6, цель пересчитана. Итог: all_ok = **{chk['all_ok']}**, пересчитанная цель {chk['obj_recomputed']:.3f}.

{md(pd.DataFrame(chk['checks'], columns=['check','ok','value']))}

## 7. Сценарии и жадная эвристика (эксперименты 3 и 5)
- base: p={p}; deficit: p={p-1} (сокращён бюджет на пункты); stress: p={p-1}, спрос +30 %, закрыты все базовые пункты.

{md(sc[['scenario','p','demand_mult','closed','sites','milp_obj','lp_gap_pct','check_ok']])}

Жадная эвристика (p раз добавляем пункт с наибольшим снижением стоимости):

{md(sc[['scenario','sites','greedy_sites','milp_obj','greedy_obj','greedy_gap_pct','milp_time_s','greedy_time_us']])}

{sc_text}

Жадный алгоритм на порядки быстрее, но гарантии оптимальности не даёт (зазор в базовом сценарии показан выше).

## 8. Масштабирование (эксперимент 4)
График: `results/scaling.png`, таблица `results/scaling.csv`. strong — x_ij ≤ y_j, agg — агрегированная
big-M формулировка Σ_i x_ij ≤ M·y_j (M=n). Лимит времени 30 с, p ≈ n/5. {scl_status}

{md(scl)}

{scl_text}

## 9. Константа big-M (эксперимент 6)
Агрегированная связка Σ_i x_ij ≤ M·y_j. Так как x_ij ≤ 1, левая часть не превосходит n={n}, поэтому
M=n — минимально корректное значение: при M<n были бы ошибочно отсечены решения, где пункт обслуживает
больше M клиентов. Любое M ≥ n допустимо. В сильной формулировке x_ij ≤ y_j константа не нужна.

{md(bm)}

Наблюдения:
- Все варианты дали одну цель {bm.iloc[0]['milp_obj']:.3f} и прошли независимую проверку (check_ok по всем строкам: {bool(bm['check_ok'].all())}).
  Вредный эффект большого M (1e4, 1e8) на этом размере на практике не воспроизвёлся.
- LP-оценка агрегированных вариантов равна {big['lp_obj'].max():.1f} при любом M: слабость определяется самой агрегированной
  структурой, а не величиной M (хуже нулевой границы быть не может, цель ≥ 0).
- Время MILP: сильная формулировка {bm.iloc[0]['milp_time_s']:.3f} с, агрегированные варианты
  {big['milp_time_s'].min():.3f}–{big['milp_time_s'].max():.3f} с.
- Теоретический риск большого M: допуск целочисленности HiGHS по умолчанию 1e-6, поэтому y_j ≈ 1e-6 считается нулём,
  а M·y_j при M=1e8 формально разрешает «обслужить» до 100 единиц через практически закрытый пункт. Кроме того,
  диапазон коэффициентов матрицы растёт до 1e8, что ухудшает численную устойчивость. На нашем размере HiGHS справился,
  но гарантии нет. Вывод: брать M=n или, лучше, сильную связку x_ij ≤ y_j.

## 10. Вывод в терминах предметной области
Для p={p} оптимально разместить пункты в {', '.join(names[j] for j in base_sites)}; суммарная дальность
{mi['obj']:.1f} заказов·км/сутки (средняя дальность на заказ {mi['obj']/w0.sum():.2f} км). Сокращение числа пунктов
на один увеличивает цель на {(sc.milp_obj[1] / sc.milp_obj[0] - 1) * 100:.1f} %, причём меняется весь набор пунктов,
а не просто убирается один из них.

## 11. Можно ли реализовать на практике?
Частично. Мешают: евклидово расстояние вместо дорожной сети; нет мощностей и фиксированных затрат на открытие
пункта; спрос детерминирован; каждый клиент привязан к одному ближайшему пункту без учёта очередей; кандидаты
совпадают с точками спроса (в реальности нужны доступные площади). Математическая гарантия оптимальности есть только
для статуса optimal (в пределах mip_rel_gap); времена решения и сравнение с жадным алгоритмом — экспериментальные
оценки на конкретных сгенерированных данных (seed={seed}).
"""
    open(f"{OUT}/report.md", "w", encoding="utf-8").write(report)
    log("Готово: results/report.md")


if __name__ == "__main__":
    main()