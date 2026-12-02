"""Плитки, таблица и фигуры задания 3 для выбранных набора, карточки, проверки и выборки."""

from __future__ import annotations

import numpy as np
import pandas as pd

import charts
import metrics
from data import OUTCOME_TEXT, OUTCOMES, THRESHOLD, ShapData, card_value, kind
from src.fmt import ru_int, ru_num, ru_pct

SCOPES = ["Все 320", "Набор (8)", "Только FN", "Только TP", "Только FP"]
TILES = {
    "k_out": "Исход карточки",
    "k_p": "Оценка модели",
    "k_raw": "Итог в логарифме шансов",
    "k_add": "Проверка аддитивности",
    "k_check": "Проверка объяснения",
}


def tile(key: str, value: str, note: str = "", alert: bool = False) -> dict:
    return {f"{key}_v": value, f"{key}_n": note, f"{key}_c": "kpi alert" if alert else "kpi"}


def team_cards(data: ShapData, team: int) -> list[str]:
    """Подписи восьми карточек набора: «1 · FN · 524107»."""
    m = data.meta[data.meta["team"] == team].sort_values("rank_in_team")
    return [f"{int(r)} · {o} · {eid}" for eid, r, o in zip(m.index, m["rank_in_team"], m["outcome"])]


def entity_of(label: str) -> int:
    return int(label.split("·")[-1].strip())


def scope_ids(data: ShapData, scope: str, team: int) -> pd.Index:
    m = data.meta
    if scope == SCOPES[1]:
        return m.index[m["team"] == team]
    for code, name in (("FN", SCOPES[2]), ("TP", SCOPES[3]), ("FP", SCOPES[4])):
        if scope == name:
            return m.index[m["outcome"] == code]
    return m.index


def contributions_table(data: ShapData, entity: int, top: int = 10) -> pd.DataFrame:
    table = metrics.card_contributions(data, entity, top)
    rows = []
    for feature, value, k in zip(table["feature"], table["shap"], table["kind"]):
        rows.append({
            "Признак": feature,
            "Тип": k,
            "Значение в карточке": card_value(data, entity, feature) if k != "—" else "",
            "Вклад": ("+" if value > 0 else "") + f"{value:.3f}".replace(".", ","),
            "Куда тянет": "к инциденту" if value > 0 else "к ложному",
        })
    return pd.DataFrame(rows)


def check_summary(table: pd.DataFrame, result: dict) -> str:
    parts = [f"Вывод: {result['verdict']}."]
    for name, row in result["confirmed"].iterrows():
        parts.append(f"✓ «{name}»: модель тянет {'к инциденту' if row['mean_shap'] > 0 else 'к ложному'} "
                     f"({ru_num(row['mean_shap'], 2)}), и инцидентов там {ru_pct(row['incident_share'], 0)} "
                     f"при общей доле {ru_pct(result['base_share'], 0)}.")
    for name, row in result["doubtful"].iterrows():
        parts.append(f"✗ «{name}»: модель тянет {'к инциденту' if row['mean_shap'] > 0 else 'к ложному'} "
                     f"({ru_num(row['mean_shap'], 2)}), а инцидентов там {ru_pct(row['incident_share'], 0)} — "
                     "данные этого не подтверждают.")
    return " ".join(parts)


def compute(data: ShapData, team: int, card_label: str, check_name: str, scope: str) -> dict:
    entity = entity_of(card_label)
    meta = data.meta.loc[entity]
    add = metrics.additivity(data, entity)
    out: dict = {}

    outcome = meta["outcome"]
    out.update(tile("k_out", outcome, OUTCOME_TEXT[outcome], alert=outcome in ("FN", "FP")))
    out.update(tile("k_p", ru_pct(meta["proba"], 2),
                    f"порог τ = {ru_pct(THRESHOLD, 2)} → модель: «{meta['decision']}»"))
    out.update(tile("k_raw", ru_num(add["raw"], 2), f"база {ru_num(add['base'], 2)} + сумма вкладов {ru_num(add['sum'], 2)}"))
    ok = add["error"] <= 1e-6
    out.update(tile("k_add", "сходится" if ok else "не сходится",
                    f"|σ(база + Σ) − proba| = {add['error']:.1e}".replace(".", ","), alert=not ok))

    # Уровень 1 — карточка
    table = metrics.card_contributions(data, entity)
    out["fig_waterfall"] = charts.waterfall(table, add["base"], add["raw"])
    out["contrib"] = contributions_table(data, entity)
    card = data.cards.loc[entity]
    out["card_caption"] = (f"Карточка {entity} · создана {card['created']} МСК · {card['Наименование']} · "
                           f"{card['Пиктограмма IRP']} · критичность: {card['Критичность']} · вердикт аналитика: "
                           f"{card['Вердикт']}")

    # Уровень 2 — группа похожих (по исходу)
    top = metrics.importance(data, top=12).index.tolist()
    out["fig_group"] = charts.group_heatmap(metrics.group_profile(data, top, entity))

    # Уровень 3 — весь поток (или выбранная выборка)
    out["fig_importance"] = charts.importance(metrics.importance(data, scope_ids(data, scope, team)))

    # Проверка объяснения данными
    check = metrics.CHECKS[check_name]
    vtable, result = metrics.verify(data, check)
    out["fig_verify"] = charts.verification(vtable, result["base_share"], result["confirmed"].index,
                                            result["doubtful"].index)
    out["check_question"] = check.question + " Признаки: " + ", ".join(check.features) + "."
    out["check_text"] = check_summary(vtable, result)
    alert = result["verdict"] != "подтверждается"
    out.update(tile("k_check", result["verdict"].split(":")[0], check.title, alert=alert))
    return out


def summary(data: ShapData, team: int) -> dict:
    """Числа для отчёта по набору команды."""
    ids = data.meta.index[data.meta["team"] == team]
    return {
        "team": data.meta.loc[ids].sort_values("rank_in_team"),
        "cards": {eid: contributions_table(data, eid) for eid in ids},
        "additivity": {eid: metrics.additivity(data, eid) for eid in ids},
        "importance_all": metrics.importance(data),
        "importance_fn": metrics.importance(data, scope_ids(data, SCOPES[2], team)),
        "profile": metrics.group_profile(data, metrics.importance(data, top=12).index.tolist()),
        "checks": {name: metrics.verify(data, check) for name, check in metrics.CHECKS.items()},
        "blind_rules": metrics.blind_rules(data),
        "outcomes": OUTCOMES,
    }


__all__ = ["SCOPES", "TILES", "compute", "summary", "team_cards", "entity_of", "kind", "np"]
