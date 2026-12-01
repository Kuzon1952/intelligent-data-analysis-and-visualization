"""Загрузка SHAP-датасета практики 3.7: 320 карточек × 73 признака, базовое значение и оценка модели."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import paths
from src.fmt import ru_duration, ru_num

THRESHOLD = 0.0193  # рабочий порог модели lgbm_gate1 v001 (выбран по максимуму F2); менять нельзя
META = ["EntityId", "y_true", "proba", "outcome", "base"]
OUTCOMES = ["TP", "FP", "FN", "TN"]
OUTCOME_TEXT = {
    "TP": "инцидент, модель подняла тревогу",
    "FP": "ложное срабатывание, но модель подняла тревогу",
    "FN": "инцидент, но модель промолчала",
    "TN": "ложное срабатывание, модель промолчала",
}

# Сконструированные признаки: такого поля в карточке нет, модель считает его сама
ENGINEERED_PREFIXES = ("len_", "freq_", "cmd_", "is_", "has_", "ip_count_", "path_", "host_", "alert_")
ENGINEERED_NAMES = {"n_rules", "src_is_private", "dst_is_private", "dst_external_count", "create_lag_s",
                    "event_age_days", "event_duration_s"}

# Признак модели → столбец сокращённой карточки, откуда показываем значение
VALUE_COLUMN = {"Создан": "created"}

HINT = {
    "src_is_private": "доля внутренних IP в src (1 — все внутренние, 0 — все внешние)",
    "dst_is_private": "доля внутренних IP в dst",
    "freq_Наименование": "как часто правило встречалось при обучении",
    "freq_Вендор": "как часто вендор встречался при обучении",
    "create_lag_s": "секунд от последнего события до карточки",
    "event_age_days": "дней от первого события до карточки",
    "event_duration_s": "длительность событий, с",
    "n_rules": "число правил корреляции",
    "is_night": "создана ночью (0–6 ч)",
    "is_business_hours": "создана в рабочие часы",
    "has_malicious": "есть вредоносные команды",
}


def kind(feature: str) -> str:
    if feature in ENGINEERED_NAMES or feature.startswith(ENGINEERED_PREFIXES):
        return "сконструирован"
    return "поле карточки"


@dataclass
class ShapData:
    shap: pd.DataFrame      # индекс EntityId; столбцы — 73 признака (вклады в логарифме шансов)
    meta: pd.DataFrame      # индекс EntityId: y_true, proba, outcome, base, team, rank_in_team, raw_score
    cards: pd.DataFrame     # индекс EntityId: поля карточки и значения сконструированных признаков
    features: list[str]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def prepare(shap_raw: pd.DataFrame, practice: pd.DataFrame, cards: pd.DataFrame) -> ShapData:
    features = [c for c in shap_raw.columns if c not in META]
    shap = shap_raw.set_index("EntityId")[features].astype(float)
    meta = shap_raw.set_index("EntityId")[["y_true", "proba", "outcome", "base"]].copy()
    meta = meta.join(practice.set_index("EntityId")[["team", "rank_in_team"]], how="left")
    meta["raw_score"] = meta["base"] + shap.sum(axis=1)
    meta["proba_check"] = sigmoid(meta["raw_score"])
    meta["decision"] = np.where(meta["proba"] >= THRESHOLD, "тревога", "спокойно")
    cards = cards.set_index("EntityId")
    return ShapData(shap=shap, meta=meta, cards=cards, features=features)


def load() -> ShapData:
    hint = "Файлы задания 3 лежат в data/task3/; если их нет — запустите task_3/prepare_data.py."
    shap_raw = pd.read_csv(paths.require(paths.SHAP_CARDS, hint), sep=";", encoding="utf-8-sig")
    practice = pd.read_csv(paths.require(paths.CARDS_PRACTICE, hint), sep=";", encoding="utf-8-sig")
    cards = pd.read_csv(paths.require(paths.CARDS_RAW_SLIM, hint), sep=";", encoding="utf-8-sig")
    return prepare(shap_raw, practice, cards)


def card_value(data: ShapData, entity: int, feature: str) -> str:
    """Значение признака в карточке — чтобы объяснение можно было проверить глазами."""
    column = VALUE_COLUMN.get(feature, feature)
    if column not in data.cards.columns:
        return "— (текстовое поле, в выгрузке нет)" if kind(feature) == "поле карточки" else "—"
    value = data.cards.at[entity, column]
    if value is None or (isinstance(value, float) and np.isnan(value)) or value == "":
        return "нет IP" if feature.endswith("_is_private") else "пусто"
    if feature == "src_is_private" or feature == "dst_is_private":
        return {0.0: "0 — внешние IP", 1.0: "1 — внутренние IP"}.get(float(value), f"{float(value):.2f}".replace(".", ","))
    if isinstance(value, (int, float, np.integer, np.floating)):
        value = float(value)
        if feature.endswith("_s"):
            return ru_duration(value)
        if feature.endswith("_days"):
            return f"{ru_num(value, 2)} дн"
        if value.is_integer():
            return str(int(value))
        return f"{value:.3g}".replace(".", ",")
    return str(value)
