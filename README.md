# ЛР №3. MILP: p-медиана (вариант 17, группа 507, N=30, seed=10030)

## Установка
python -m venv .venv
.venv\Scripts\activate        (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt

## Запуск (одна команда)
python main.py

Данные создаются автоматически (`generate_data.py` -> `data/points.csv`).
Результаты в `results/`: report.md, solver_log.txt, solution_base.csv, verification.csv,
scenarios.csv, scaling.csv, bigM.csv, map_base.png, scaling.png, full_log.txt
Нативный лог HiGHS можно включить, поставив "disp": True в options в model.py.