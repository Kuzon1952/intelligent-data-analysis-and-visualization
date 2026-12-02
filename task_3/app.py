"""Задание 3 · Дашборд Taipy «Почему модель решила так» — SHAP-объяснения на трёх уровнях.

Запуск из корня репозитория:
    poetry run python task_3/app.py              # набор карточек № 11 (наша команда)
    poetry run python task_3/app.py --team 7     # любой другой набор
и откройте http://127.0.0.1:5013
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

from taipy.gui import Gui  # noqa: E402

from data import load  # noqa: E402
from metrics import CHECKS  # noqa: E402
from src.palette import PLOT_CONFIG  # noqa: E402,F401
from views import SCOPES, TILES, compute, team_cards  # noqa: E402

parser = argparse.ArgumentParser(description="Задание 3: SHAP-объяснения")
parser.add_argument("--team", type=int, default=11, help="номер набора карточек команды (1–40); у нашей команды — 11")
parser.add_argument("--port", type=int, default=5013)
args, _ = parser.parse_known_args()

DATA = load()
TEAM_LOV = [str(t) for t in sorted(DATA.meta["team"].dropna().astype(int).unique())]
CHECK_LOV = list(CHECKS)
SCOPE_LOV = SCOPES

# ---------------------------------------------------------------- состояние по умолчанию
team = str(args.team) if str(args.team) in TEAM_LOV else TEAM_LOV[0]
CARD_LOV = team_cards(DATA, int(team))
card_lov = CARD_LOV
card = CARD_LOV[0]  # первой разбираем FN — так советуют методические рекомендации 3.7
check = CHECK_LOV[0]
scope = SCOPE_LOV[0]
globals().update(compute(DATA, int(team), card, check, scope))


def refresh(state):
    values = compute(DATA, int(state.team), state.card, state.check, state.scope)
    with state:
        for name, item in values.items():
            setattr(state, name, item)


def on_team(state, var_name=None, value=None):
    with state:
        state.card_lov = team_cards(DATA, int(state.team))
        state.card = state.card_lov[0]
    refresh(state)


def on_change_any(state, var_name=None, value=None):
    refresh(state)


def kpi_row() -> str:
    cells = [
        f"<|part|class_name={{{key}_c}}|\n<|{label}|text|class_name=kpi-label|>\n"
        f"<|{{{key}_v}}|text|class_name=kpi-value|>\n<|{{{key}_n}}|text|class_name=kpi-note|>\n|>"
        for key, label in TILES.items()
    ]
    return f"<|layout|columns={' '.join(['1'] * len(cells))}|gap=10px|class_name=kpis|\n" + "\n".join(cells) + "\n|>"


page = f"""
<|part|class_name=shell|
<|part|class_name=header|
<|Почему модель решила так? SHAP-объяснения для аналитика SOC|text|class_name=title|>
<|Модель lgbm_gate1 v001, порог τ = 0,0193 · 320 карточек сентября 2025 (модель их не видела) · вклады — в логарифме шансов · объяснение описывает модель, а не причину инцидента|text|class_name=caption|>
|>

<|layout|columns=140px 1fr|gap=10px|class_name=filters|
<|{{team}}|selector|lov={{TEAM_LOV}}|dropdown|label=Набор (команда)|on_change=on_team|>

<|{{card}}|selector|lov={{card_lov}}|dropdown|label=Карточка набора: № · исход · EntityId|on_change=on_change_any|>
|>

{kpi_row()}

<|part|class_name=section|
<|Уровень 1 · Одна карточка: из чего сложилось решение|text|class_name=section-title|>
<|{{card_caption}}|text|class_name=card-hint|>
<|layout|columns=1 1|gap=14px|class_name=row|
<|part|class_name=card|
<|Водопад: от базы модели к итогу карточки|text|class_name=card-title|>
<|Оранжевое — вклад к «инциденту», синее — к «ложному»; красный пунктир — порог; * — сконструированный признак (такого поля в карточке нет)|text|class_name=card-hint|>
<|chart|figure={{fig_waterfall}}|plot_config={{PLOT_CONFIG}}|height=420px|>
|>
<|part|class_name=card|
<|Проверяем глазами: что стоит за каждым вкладом|text|class_name=card-title|>
<|Значение признака в этой карточке — чтобы сверить объяснение с данными|text|class_name=card-hint|>
<|{{contrib}}|table|show_all|page_size=11|width=100%|class_name=contrib-table|>
|>
|>
|>

<|layout|columns=1 1|gap=14px|class_name=row|
<|part|class_name=card|
<|Уровень 2 · Группа похожих: на кого похожа эта карточка?|text|class_name=card-title|>
<|Средний вклад 12 главных признаков в каждой группе исходов (по 80 карточек) рядом со вкладами выбранной карточки|text|class_name=card-hint|>
<|chart|figure={{fig_group}}|plot_config={{PLOT_CONFIG}}|height=420px|>
|>
<|part|class_name=card|
<|Уровень 3 · Весь поток: на что модель смотрит чаще всего?|text|class_name=card-title|>
<|Средний модуль вклада по выборке; переключатель — по каким карточкам считать|text|class_name=card-hint|>
<|{{scope}}|toggle|lov={{SCOPE_LOV}}|on_change=on_change_any|class_name=small-toggle|>
<|chart|figure={{fig_importance}}|plot_config={{PLOT_CONFIG}}|height=380px|>
|>
|>

<|part|class_name=card|
<|Проверка: подтверждается ли объяснение данными?|text|class_name=card-title|>
<|{{check}}|toggle|lov={{CHECK_LOV}}|on_change=on_change_any|class_name=small-toggle|>
<|{{check_question}}|text|class_name=card-hint|>
<|chart|figure={{fig_verify}}|plot_config={{PLOT_CONFIG}}|height=320px|>
<|{{check_text}}|text|class_name=verdict|>
|>
|>
"""

STYLEKIT = {
    "color_primary": "#3b7dd8",
    "color_secondary": "#e8710a",
    "color_background_light": "#f5f5f2",
    "color_paper_light": "#ffffff",
    "font_family": "system-ui, -apple-system, 'Segoe UI', Roboto, Arial, sans-serif",
    "border_radius": 8,
    "root_margin": "0",
}

gui = Gui(page=page, css_file="styles.css")

if __name__ == "__main__":
    gui.run(title="Задание 3 · SHAP-объяснения", host="127.0.0.1", port=args.port, dark_mode=False,
            stylekit=STYLEKIT, watermark="", use_reloader=False, run_browser=False)
