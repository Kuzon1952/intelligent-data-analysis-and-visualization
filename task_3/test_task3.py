"""Проверки задания 3: синтетика для логики и контрольные числа учебного комплекта (CSV лежат в репозитории).

    poetry run python -m unittest discover -s task_3
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import metrics  # noqa: E402
import views  # noqa: E402
from data import THRESHOLD, card_value, kind, load, prepare, sigmoid  # noqa: E402
from src import paths  # noqa: E402


def synthetic():
    """4 карточки, 3 признака. Внешний IP толкает к инциденту и в данных действительно инцидент."""
    base = -2.0
    shap = pd.DataFrame({
        "src_is_private": [1.5, 1.4, -0.6, -0.5],
        "len_Значение Инцидента (группировка)": [0.8, 0.0, 0.9, 0.0],
        "Команда": [0.1, -0.2, 0.0, 0.3],
    })
    raw = base + shap.sum(axis=1)
    frame = shap.assign(EntityId=[1, 2, 3, 4], y_true=[1, 1, 0, 0], proba=sigmoid(raw),
                        outcome=["TP", "TP", "TN", "FN"], base=base)
    practice = pd.DataFrame({"team": [1] * 4, "rank_in_team": [1, 2, 3, 4], "EntityId": [1, 2, 3, 4]})
    cards = pd.DataFrame({
        "EntityId": [1, 2, 3, 4], "created": ["2025-09-01 10:00"] * 4, "src_is_private": [0.0, 0.0, 1.0, 1.0],
        "len_Значение Инцидента (группировка)": [0, 2, 0, 3], "len_Алерт": [0, 1, 0, 1],
        "Наименование": ["R1", "R1", "R2", "R2"], "Вендор из сием": ["", "MS", "", "MS"],
        "is_night": [0, 0, 1, 0], "is_business_hours": [1, 1, 0, 0], "create_lag_s": [90.0, 30.0, 5.0, 4000.0],
        "Команда": ["cmd", "", "", ""],
    })
    return prepare(frame, practice, cards)


class LogicTest(unittest.TestCase):
    def setUp(self):
        self.data = synthetic()

    def test_additivity(self):
        for eid in self.data.meta.index:
            self.assertLess(metrics.additivity(self.data, eid)["error"], 1e-12)

    def test_contributions_sum_to_total(self):
        table = metrics.card_contributions(self.data, 1, top=2)
        self.assertAlmostEqual(table["shap"].sum(), self.data.shap.loc[1].sum())
        self.assertTrue(table["feature"].iloc[-1].startswith("остальные"))

    def test_kind(self):
        self.assertEqual(kind("len_Алерт"), "сконструирован")
        self.assertEqual(kind("src_is_private"), "сконструирован")
        self.assertEqual(kind("Hostname Цели"), "поле карточки")

    def test_card_value_formatting(self):
        self.assertEqual(card_value(self.data, 1, "src_is_private"), "0 — внешние IP")
        self.assertEqual(card_value(self.data, 1, "create_lag_s"), "1,5 мин")
        self.assertIn("нет", card_value(self.data, 1, "Путь родителя процесса"))

    def test_verify_confirms_ip(self):
        old = metrics.MIN_GROUP
        metrics.MIN_GROUP = 1
        try:
            table, result = metrics.verify(self.data, metrics.CHECKS["IP источника"])
        finally:
            metrics.MIN_GROUP = old
        self.assertEqual(result["verdict"], "подтверждается")
        self.assertAlmostEqual(table.loc["внешний IP", "incident_share"], 1.0)

    def test_verify_flags_empty_enrichment(self):
        old = metrics.MIN_GROUP
        metrics.MIN_GROUP = 1
        try:
            _, result = metrics.verify(self.data, metrics.CHECKS["Обогащение «Значение Инцидента»"])
        finally:
            metrics.MIN_GROUP = old
        # пустое поле тянет к инциденту (+0,85), а инцидентов среди пустых 50 % — как в среднем
        self.assertEqual(result["verdict"], "сомнительно")

    def test_group_profile(self):
        profile = metrics.group_profile(self.data, ["src_is_private"], entity=1)
        self.assertEqual(profile.columns[0], "эта карточка")
        self.assertAlmostEqual(profile.loc["src_is_private", "все TP"], 1.45)


@unittest.skipUnless(paths.SHAP_CARDS.exists(), "нет data/task3/shap_cards.csv")
class CoursePackTest(unittest.TestCase):
    """Контрольные числа из методических рекомендаций 3.7, § 4."""

    @classmethod
    def setUpClass(cls):
        cls.data = load()

    def test_counts(self):
        self.assertEqual(len(self.data.meta), 320)
        self.assertEqual(len(self.data.features), 73)
        self.assertEqual(self.data.meta["outcome"].value_counts().to_dict(), {"TP": 80, "FP": 80, "FN": 80, "TN": 80})

    def test_each_team_has_two_of_each_outcome(self):
        counts = self.data.meta.groupby("team")["outcome"].value_counts().unstack()
        self.assertTrue((counts == 2).all().all())

    def test_additivity_all_cards(self):
        err = (self.data.meta["proba_check"] - self.data.meta["proba"]).abs().max()
        self.assertLessEqual(err, 1e-6)

    def test_decision_matches_outcome(self):
        m = self.data.meta
        alarm = m["proba"] >= THRESHOLD
        self.assertTrue((alarm == m["outcome"].isin(["TP", "FP"])).all())

    def test_compute_every_check(self):
        label = views.team_cards(self.data, 1)[0]
        for check in metrics.CHECKS:
            out = views.compute(self.data, 1, label, check, views.SCOPES[0])
            self.assertIn(out["k_add_v"], ("сходится",))
        self.assertTrue(np.isfinite(len(out["contrib"])))


if __name__ == "__main__":
    unittest.main()
