"""Готовит data/task3/ из учебного комплекта практики 3.7 (IAVD_3.7_ML_team.zip → course_pack/).

Результат уже лежит в репозитории; скрипт нужен, чтобы его можно было воспроизвести:

    poetry run python task_3/prepare_data.py --pack путь/к/IAVD_3.7_ML_team/course_pack

* shap_cards.csv, cards_practice.csv — копируются как есть;
* cards_raw_slim.csv — для 320 практических карточек: поля, которые нужны, чтобы сверить объяснение
  с самой карточкой, и сконструированные признаки модели, посчитанные так же, как в course_ml/data.py.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from src import paths  # noqa: E402

IP_RE = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
PRIVATE_RE = re.compile(r"^(10\.|127\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)")

TEXT_FIELDS = ["Вердикт", "Наименование", "Пиктограмма IRP", "Критичность", "Вендор из сием", "Hostname атакующего",
               "Hostname Цели", "src", "dst", "Алерт", "Команда", "Значение Инцидента (группировка)"]


def parse_list(value) -> list[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    text = str(value).strip()
    if text.startswith("["):
        try:
            items = json.loads(text)
            return [str(x) for x in items] if isinstance(items, list) else [str(items)]
        except ValueError:
            return [text]
    return [] if not text else [text]


def as_text(value, limit: int = 160) -> str:
    items = parse_list(value)
    text = " ; ".join(items)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def private_share(value) -> float:
    found = IP_RE.findall(" ".join(parse_list(value)))
    return float(np.mean([bool(PRIVATE_RE.match(ip)) for ip in found])) if found else np.nan


def build_slim(raw: pd.DataFrame, practice: pd.DataFrame, freq_maps: dict | None) -> pd.DataFrame:
    raw = raw.copy()
    raw["EntityId"] = raw["EntityId"].astype("int64")
    df = practice.merge(raw, on="EntityId", how="left", suffixes=("", "_raw"))
    created = pd.to_datetime(df["Создан"], format="ISO8601", utc=True)
    first = pd.to_datetime(df["Время первого события"], format="ISO8601", utc=True)
    last = pd.to_datetime(df["Время последнего события"], format="ISO8601", utc=True)
    hour, dow = created.dt.hour, created.dt.dayofweek

    out = df[["team", "rank_in_team", "EntityId", "y_true", "proba", "outcome"]].copy()
    out["created"] = created.dt.tz_convert("Europe/Moscow").dt.strftime("%Y-%m-%d %H:%M")
    for field in TEXT_FIELDS:
        out[field] = df[field].map(as_text)
    # Сконструированные признаки (как в course_ml/data.py)
    out["src_is_private"] = df["src"].map(private_share)
    out["dst_is_private"] = df["dst"].map(private_share)
    for field in ("src", "dst", "Алерт", "Значение Инцидента (группировка)", "Команда", "CMDLINE"):
        out[f"len_{field}"] = df[field].map(lambda v: len(parse_list(v)))
    out["create_lag_s"] = (created - last).dt.total_seconds()
    out["event_age_days"] = (created - first).dt.total_seconds() / 86400
    out["event_duration_s"] = (last - first).dt.total_seconds()
    out["is_night"] = (hour < 6).astype(int)
    out["is_business_hours"] = ((hour >= 8) & (hour < 20) & (dow < 5)).astype(int)
    out["n_rules"] = df["Правило корреляции SIEM"].map(lambda v: len(parse_list(v)))
    out["has_malicious"] = df["Список вредоносных команд"].map(lambda v: int(len(parse_list(v)) > 0))
    if freq_maps:
        out["freq_Наименование"] = df["Наименование"].map(as_text).map(freq_maps.get("Наименование", {})).fillna(0.0)
        out["freq_Вендор"] = df["Вендор из сием"].map(as_text).map(freq_maps.get("Вендор из сием", {})).fillna(0.0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pack", type=Path, required=True, help="папка course_pack из IAVD_3.7_ML_team.zip")
    args = parser.parse_args()
    pack = args.pack
    paths.TASK3.mkdir(parents=True, exist_ok=True)
    for name in ("shap_cards.csv", "cards_practice.csv"):
        shutil.copyfile(pack / name, paths.TASK3 / name)
    practice = pd.read_csv(pack / "cards_practice.csv", sep=";", encoding="utf-8-sig")
    raw = pd.read_parquet(pack / "cards_raw.parquet")
    freq_file = pack.parent / "models" / "lgbm_gate1__v001" / "freq_maps.json"
    freq_maps = json.loads(freq_file.read_text(encoding="utf-8")) if freq_file.exists() else None
    slim = build_slim(raw, practice, freq_maps)
    slim.to_csv(paths.CARDS_RAW_SLIM, sep=";", index=False, encoding="utf-8-sig")
    print(f"Готово: {paths.TASK3} ({len(slim)} карточек)")


if __name__ == "__main__":
    main()
