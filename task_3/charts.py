"""Plotly-фигуры задания 3. Вклады — в логарифме шансов (так их считает TreeSHAP для LightGBM)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data import THRESHOLD, sigmoid
from src import palette as P
from src.fmt import ru_int, ru_num, ru_pct

TO_INCIDENT = P.INCIDENT   # вклад «к инциденту»
TO_LEGIT = P.FALSE_POS     # вклад «к ложному срабатыванию»


def empty(message: str = "Нет данных") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font=dict(color=P.MUTED, size=14), x=0.5, y=0.5,
                       xref="paper", yref="paper")
    fig.update_layout(**P.base_layout(xaxis=dict(visible=False), yaxis=dict(visible=False)))
    return fig


def _short(name: str, n: int = 34) -> str:
    return name if len(name) <= n else name[: n - 1] + "…"


# ---------------------------------------------------------------- 1. Водопад одной карточки
def waterfall(table: pd.DataFrame, base: float, raw: float) -> go.Figure:
    """База → вклады признаков (по убыванию модуля) → итоговая оценка. Горизонтально: длинные имена полей
    читаются, а путь от базы к итогу виден как лестница. Пунктир — порог модели в тех же единицах."""
    labels = ["база модели"] + [_short(f) + (" *" if k == "сконструирован" else "") for f, k in
                                 zip(table["feature"], table["kind"])] + ["итог карточки"]
    values = [base] + list(table["shap"]) + [raw]
    measure = ["absolute"] + ["relative"] * len(table) + ["total"]
    text = [ru_num(base, 2)] + [("+" if v > 0 else "") + ru_num(v, 2) for v in table["shap"]] + [ru_num(raw, 2)]
    fig = go.Figure(go.Waterfall(
        orientation="h", y=labels, x=values, measure=measure, text=text, textposition="outside",
        increasing=dict(marker=dict(color=TO_INCIDENT)), decreasing=dict(marker=dict(color=TO_LEGIT)),
        totals=dict(marker=dict(color=P.INK)), connector=dict(line=dict(color=P.GREY, width=1)),
        hovertemplate="%{y}: %{text}<extra></extra>",
    ))
    tau = float(np.log(THRESHOLD / (1 - THRESHOLD)))
    fig.add_vline(x=tau, line=dict(color=P.ALERT, dash="dot", width=1.5))
    fig.add_annotation(x=tau, y=1.0, yref="paper", yanchor="bottom", showarrow=False,
                       text=f"порог τ = {ru_num(THRESHOLD, 4)} (≈ {ru_num(tau, 2)})", font=dict(size=11, color=P.ALERT))
    lo = min(np.cumsum(values[:-1]).min(), raw, tau, base) - 1.5
    hi = max(np.cumsum(values[:-1]).max(), raw, tau, 0.0) + 1.0
    fig.update_layout(**P.base_layout(
        xaxis=dict(title="логарифм шансов (правее — ближе к «инциденту»)", gridcolor=P.GRID, range=[lo, hi]),
        yaxis=dict(autorange="reversed", title=None, tickfont=dict(size=11)),
        margin=dict(l=8, r=16, t=24, b=8), showlegend=False,
    ))
    fig.update_layout(separators=", ")
    return fig


# ---------------------------------------------------------------- 2. Группа похожих карточек
def group_heatmap(profile: pd.DataFrame) -> go.Figure:
    """Строки — самые важные признаки, столбцы — эта карточка и средние по группам исходов.

    Расходящаяся шкала: оранжевый — тянет к инциденту, синий — к ложному срабатыванию, белый — ноль.
    Видно, на какую группу похожа карточка и чем FN отличаются от TP."""
    if profile.empty:
        return empty()
    z = profile.to_numpy()
    lim = float(np.nanmax(np.abs(z))) or 1.0
    text = np.vectorize(lambda v: ("+" if v > 0 else "") + f"{v:.2f}".replace(".", ","))(z)
    fig = go.Figure(go.Heatmap(
        z=z, x=list(profile.columns), y=[_short(f, 30) for f in profile.index],
        colorscale=[[0, TO_LEGIT], [0.5, "#ffffff"], [1, TO_INCIDENT]], zmin=-lim, zmax=lim, zmid=0,
        text=text, texttemplate="%{text}", textfont=dict(size=10), showscale=False, xgap=2, ygap=1,
        hovertemplate="%{y} · %{x}: %{text}<extra></extra>",
    ))
    fig.add_vline(x=0.5, line=dict(color=P.INK, width=1.5))
    fig.update_layout(**P.base_layout(xaxis=dict(side="top", title=None), yaxis=dict(autorange="reversed", title=None,
                                                                                   tickfont=dict(size=11))))
    return fig


# ---------------------------------------------------------------- 3. Весь поток
def importance(table: pd.DataFrame) -> go.Figure:
    """Средний модуль вклада по выборке — какие признаки модель использует чаще всего.
    Цвет — тип: поле карточки или сконструированный признак, которого в карточке нет."""
    if table.empty:
        return empty()
    t = table.iloc[::-1]
    colors = [P.INK if k == "поле карточки" else P.GREY for k in t["kind"]]
    fig = go.Figure(go.Bar(
        y=[_short(f) for f in t.index], x=t["mean_abs"], orientation="h", marker_color=colors,
        text=[ru_pct(s, 1) for s in t["share"]], textposition="outside", cliponaxis=False,
        customdata=np.c_[t["kind"], t["mean"]],
        hovertemplate="%{y} (%{customdata[0]})<br>средний |вклад|: %{x:.2f}<br>средний вклад со знаком: "
                      "%{customdata[1]:+.2f}<extra></extra>",
    ))
    fig.add_annotation(x=1, xref="paper", y=1.0, yref="paper", xanchor="right", yanchor="bottom", showarrow=False,
                       text="■ поле карточки   <span style='color:#b8b8b8'>■</span> сконструированный признак",
                       font=dict(size=11, color=P.INK))
    fig.update_layout(**P.base_layout(
        xaxis=dict(title="средний |вклад|, логарифм шансов (подпись — доля от суммы)", gridcolor=P.GRID),
        yaxis=dict(title=None, tickfont=dict(size=11)), margin=dict(l=8, r=48, t=24, b=8), bargap=0.3,
    ))
    fig.update_layout(separators=", ")
    return fig


# ---------------------------------------------------------------- 4. Проверка объяснения
def verification(table: pd.DataFrame, base_share: float, confirmed: pd.Index, doubtful: pd.Index) -> go.Figure:
    """Слева — что думает модель (средний вклад признака в группе), справа — что в данных (доля инцидентов).

    Если объяснение верно, группы, куда модель тянет «к инциденту», справа должны быть правее пунктира."""
    if table.empty:
        return empty()
    names = [_short(str(g), 30) + f" ({ru_int(n)})" for g, n in zip(table.index, table["cards"])]
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=("что думает модель: средний вклад", "что в данных: доля инцидентов"))
    fig.add_bar(row=1, col=1, y=names, x=table["mean_shap"], orientation="h",
                marker_color=[TO_INCIDENT if v > 0 else TO_LEGIT for v in table["mean_shap"]],
                text=[("+" if v > 0 else "") + ru_num(v, 2) for v in table["mean_shap"]], textposition="outside",
                cliponaxis=False, hovertemplate="%{y}: средний вклад %{x:+.2f}<extra></extra>")
    mark = [P.OK if g in confirmed else (P.ALERT if g in doubtful else P.GREY) for g in table.index]
    fig.add_bar(row=1, col=2, y=names, x=table["incident_share"] * 100, orientation="h", marker_color=mark,
                text=[ru_pct(v, 0) for v in table["incident_share"]], textposition="outside", cliponaxis=False,
                customdata=np.c_[table["fn"], table["fp"]],
                hovertemplate="%{y}: инцидентов %{x:.0f} %<br>FN: %{customdata[0]}, FP: %{customdata[1]}<extra></extra>")
    fig.add_vline(x=0, row=1, col=1, line=dict(color=P.INK, width=1))
    fig.add_vline(x=base_share * 100, row=1, col=2, line=dict(color=P.INK, dash="dot", width=1))
    lim = max(0.5, float(table["mean_shap"].abs().max()) * 1.35)
    fig.update_xaxes(range=[-lim, lim], gridcolor=P.GRID, row=1, col=1, zeroline=False)
    fig.update_xaxes(range=[0, 115], gridcolor=P.GRID, row=1, col=2, ticksuffix=" %")
    fig.update_layout(**P.base_layout(showlegend=False, bargap=0.3, margin=dict(l=8, r=24, t=28, b=8)))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=11))
    fig.update_annotations(font=dict(size=12, color=P.MUTED))
    fig.update_layout(separators=", ")
    return fig


def proba_text(raw: float) -> str:
    return ru_pct(float(sigmoid(raw)), 2)
