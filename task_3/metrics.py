"""Расчёты задания 3: объяснения на трёх уровнях и проверка объяснений данными."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from data import OUTCOMES, ShapData, kind, sigmoid

MIN_GROUP = 8  # группы меньше — не участвуют в вердикте проверки


# ---------------------------------------------------------------- уровень 1: одна карточка
def card_contributions(data: ShapData, entity: int, top: int = 10) -> pd.DataFrame:
    """Топ-вклады карточки по модулю и строка «остальные признаки», чтобы сумма сходилась."""
    row = data.shap.loc[entity]
    order = row.abs().sort_values(ascending=False).index
    head = row[order[:top]]
    rest = row[order[top:]].sum()
    table = pd.DataFrame({"feature": head.index, "shap": head.values})
    table["kind"] = table["feature"].map(kind)
    table = pd.concat([table, pd.DataFrame([{"feature": f"остальные {len(order) - top} признаков",
                                             "shap": rest, "kind": "—"}])], ignore_index=True)
    return table


def additivity(data: ShapData, entity: int) -> dict:
    """base + Σ вкладов = raw_score, σ(raw_score) = proba — проверка, что смотрим те же данные, что и модель."""
    m = data.meta.loc[entity]
    return {"base": m["base"], "sum": data.shap.loc[entity].sum(), "raw": m["raw_score"],
            "proba": m["proba"], "proba_check": sigmoid(m["raw_score"]),
            "error": abs(sigmoid(m["raw_score"]) - m["proba"])}


# ---------------------------------------------------------------- уровень 2: группа похожих карточек
def group_profile(data: ShapData, features: list[str], entity: int | None = None) -> pd.DataFrame:
    """Средний вклад признаков в каждой группе исходов (TP/FP/FN/TN) по всем 320 карточкам
    и, для сравнения, вклады выбранной карточки."""
    joined = data.shap[features].join(data.meta["outcome"])
    profile = joined.groupby("outcome")[features].mean().reindex(OUTCOMES).T
    profile.columns = [f"все {c}" for c in profile.columns]
    if entity is not None:
        profile.insert(0, "эта карточка", data.shap.loc[entity, features])
    return profile


# ---------------------------------------------------------------- уровень 3: весь поток
def importance(data: ShapData, ids: pd.Index | None = None, top: int = 15) -> pd.DataFrame:
    """Глобальная важность: средний модуль вклада. Плюс средний знак — куда в среднем тянет признак."""
    shap = data.shap if ids is None else data.shap.loc[ids]
    if shap.empty:
        return pd.DataFrame(columns=["mean_abs", "share", "mean", "kind"])
    mean_abs = shap.abs().mean()
    table = pd.DataFrame({"mean_abs": mean_abs, "share": mean_abs / mean_abs.sum(), "mean": shap.mean()})
    table["kind"] = [kind(f) for f in table.index]
    return table.sort_values("mean_abs", ascending=False).head(top)


# ---------------------------------------------------------------- проверка объяснения данными
@dataclass(frozen=True)
class Check:
    title: str
    features: tuple[str, ...]                 # вклады этих признаков суммируются
    grouper: Callable[[pd.DataFrame], pd.Series]
    question: str


def _ip_kind(cards: pd.DataFrame) -> pd.Series:
    v = cards["src_is_private"]
    return pd.Series(np.select([v.isna(), v == 0, v == 1], ["нет IP в src", "внешний IP", "внутренний IP"],
                               default="смешанный"), index=cards.index)


def _filled(column: str) -> Callable[[pd.DataFrame], pd.Series]:
    def grouper(cards: pd.DataFrame) -> pd.Series:
        return pd.Series(np.where(cards[column].fillna(0) > 0, "заполнено", "пусто"), index=cards.index)
    return grouper


def _rule(cards: pd.DataFrame, top: int = 6) -> pd.Series:
    names = cards["Наименование"].fillna("(нет)")
    keep = names.value_counts().head(top).index
    return names.where(names.isin(keep), "другие правила")


def _vendor(cards: pd.DataFrame) -> pd.Series:
    v = cards["Вендор из сием"].fillna("")
    return pd.Series(np.where(v.eq(""), "вендор не указан", "вендор указан"), index=cards.index)


def _time(cards: pd.DataFrame) -> pd.Series:
    return pd.Series(np.select([cards["is_night"] == 1, cards["is_business_hours"] == 1],
                               ["ночь (0–6 ч)", "рабочие часы"], default="вечер и выходные"), index=cards.index)


CHECKS: dict[str, Check] = {
    "IP источника": Check("Внешний или внутренний IP источника", ("src_is_private",), _ip_kind,
                          "Модель считает внешний источник признаком атаки. Так ли это в данных?"),
    "Обогащение «Значение Инцидента»": Check(
        "Заполнено ли обогащение «Значение Инцидента»", ("len_Значение Инцидента (группировка)",),
        _filled("len_Значение Инцидента (группировка)"),
        "С сентября 2025 обогащение ломается. Как модель реагирует на пустое поле?"),
    "Поле «Алерт»": Check("Заполнен ли «Алерт»", ("Алерт", "len_Алерт"), _filled("len_Алерт"),
                          "Текст алерта — один из сильных признаков. Помогает ли он, когда пуст?"),
    "Правило корреляции": Check("Правило корреляции (Наименование)", ("Наименование", "freq_Наименование"), _rule,
                                "Модель доверяет частым правилам. Совпадает ли это с долей инцидентов?"),
    "Вендор": Check("Указан ли вендор события", ("Вендор из сием", "freq_Вендор"), _vendor,
                    "Вендор тоже приходит из обогащения. Влияет ли его отсутствие?"),
    "Время создания": Check("Когда создана карточка", ("Создан",), _time,
                            "Время создания — признак модели. Связано ли оно с инцидентами в этих данных?"),
}


def verify(data: ShapData, check: Check) -> tuple[pd.DataFrame, dict]:
    """Для каждой группы значений: средний вклад признаков (что думает модель) и доля инцидентов (что в данных).

    Практический набор сбалансирован: по 2 карточки TP/FP/FN/TN на команду, поэтому общая доля
    инцидентов = 50 %. Объяснение подтверждается, если группы, куда модель тянет «к инциденту»,
    действительно чаще оказываются инцидентами, — то есть знак вклада совпадает со знаком
    отклонения доли инцидентов от общей."""
    features = [f for f in check.features if f in data.shap.columns]
    contrib = data.shap[features].sum(axis=1)
    groups = check.grouper(data.cards.loc[data.shap.index])
    frame = pd.DataFrame({"group": groups, "shap": contrib, "y": data.meta["y_true"],
                          "fn": data.meta["outcome"].eq("FN"), "fp": data.meta["outcome"].eq("FP")})
    table = frame.groupby("group").agg(cards=("y", "size"), incident_share=("y", "mean"), mean_shap=("shap", "mean"),
                                       fn=("fn", "sum"), fp=("fp", "sum"))
    base_share = frame["y"].mean()
    table["deviation"] = table["incident_share"] - base_share
    table = table.sort_values("mean_shap", ascending=False)

    big = table[table["cards"] >= MIN_GROUP]
    strong = big["mean_shap"].abs() >= 0.3
    same_sign = np.sign(big["mean_shap"]) == np.sign(big["deviation"])
    visible = big["deviation"].abs() >= 0.05
    # Подтверждение: модель заметно тянет в сторону, и доля инцидентов в группе сдвинута туда же.
    confirmed = big[strong & same_sign & visible]
    # Сомнение: модель тянет в одну сторону, а данные — в другую, или модель тянет сильно (≥ 0,5),
    # а доля инцидентов в группе не отличается от общей.
    doubtful = big[(strong & ~same_sign & visible) | ((big["mean_shap"].abs() >= 0.5) & ~visible)]
    if len(doubtful) and len(confirmed):
        verdict = "частично: есть и подтверждения, и сомнения"
    elif len(doubtful):
        verdict = "сомнительно"
    elif len(confirmed):
        verdict = "подтверждается"
    else:
        verdict = "слабый сигнал"
    return table, {"verdict": verdict, "base_share": base_share, "doubtful": doubtful, "confirmed": confirmed}


def blind_rules(data: ShapData, min_cards: int = 5) -> pd.DataFrame:
    """Правила, где модель ошиблась на всех реальных инцидентах, — кандидаты в «слепые зоны»."""
    frame = data.meta[["y_true", "outcome"]].join(data.cards[["Наименование"]])
    g = frame.groupby("Наименование").agg(cards=("y_true", "size"), incidents=("y_true", "sum"),
                                          fn=("outcome", lambda o: int((o == "FN").sum())))
    g = g[(g["cards"] >= min_cards) & (g["incidents"] > 0)]
    g["miss_share"] = g["fn"] / g["incidents"]
    return g.sort_values(["miss_share", "incidents"], ascending=False)
