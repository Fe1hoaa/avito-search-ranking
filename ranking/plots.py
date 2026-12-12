"""Графики Plotly для EDA."""

import pandas as pd
import plotly.express as px
from plotly.graph_objects import Figure


SPLIT_COLORS = {"train": "#225EA8", "test": "#007F5F"}
TEMPLATE = "plotly_white"



def plot_search_sizes(train: pd.DataFrame, test: pd.DataFrame) -> Figure:
    distributions = pd.concat([
        frame["impressions"].value_counts(normalize=True).sort_index()
        .rename_axis("size").rename("share").reset_index().assign(split=name)
        for name, frame in {"train": train, "test": test}.items()
    ])
    figure = px.line(
        distributions, x="size", y="share", color="split", markers=True,
        color_discrete_map=SPLIT_COLORS, template=TEMPLATE,
        title="Распределение размера выдач",
        labels={"size": "Объявлений в выдаче", "share": "Доля выдач", "split": "Выборка"},
    )
    return figure.update_yaxes(tickformat=".0%")


def plot_history_by_day(daily: pd.DataFrame) -> Figure:
    figure = px.line(
        daily, x="day", y="user_history_share", color="split", markers=True,
        color_discrete_map=SPLIT_COLORS, template=TEMPLATE,
        title="Доступность истории просмотров по дням",
        labels={"day": "День", "user_history_share": "Доля показов с историей", "split": "Выборка"},
    )
    return figure.update_yaxes(tickformat=".0%", range=[0, 1]).update_xaxes(dtick=1)


def plot_missing_rates(rates: pd.DataFrame) -> Figure:
    columns = ["train", "test"]
    plotted = rates.loc[rates[columns].gt(0).any(axis=1), columns].iloc[::-1]
    figure = px.bar(
        plotted, x=columns, y=plotted.index, orientation="h", barmode="group",
        color_discrete_map=SPLIT_COLORS, template=TEMPLATE, height=440,
        title="Пропуски в признаках",
        labels={"index": "Признак", "value": "Доля пропусков", "variable": "Выборка"},
    )
    return figure.update_xaxes(tickformat=".0%")


def plot_label_distribution(labels: pd.DataFrame) -> Figure:
    figure = px.bar(
        labels, x="action", y="impressions", color="action", log_y=True,
        custom_data=["share"], template=TEMPLATE,
        color_discrete_sequence=["#718096", "#225EA8", "#AF491C"],
        title="Действия по показам в train",
        labels={"action": "Действие", "impressions": "Показы (логарифмическая шкала)"},
    )
    return figure.update_layout(showlegend=False).update_traces(
        hovertemplate="%{x}<br>Показы: %{y:,}<br>Доля: %{customdata[0]:.3%}<extra></extra>"
    )


def plot_pctr_calibration(calibration: pd.DataFrame) -> Figure:
    series = {
        "mean_pctr": "Средний pctr",
        "action_share": "Любое действие",
        "contact_share": "Контакт",
    }
    data = calibration.rename(columns=series)
    figure = px.line(
        data, x="pctr_range", y=list(series.values()), markers=True, log_y=True,
        template=TEMPLATE, color_discrete_sequence=["#718096", "#225EA8", "#AF491C"],
        title="pctr и доли действий по квантильным корзинам",
        labels={
            "pctr_range": "Интервал pctr",
            "value": "Доля или средний скор (логарифмическая шкала)",
            "variable": "Показатель",
        },
    )
    return figure.update_yaxes(tickformat=".2%")


def plot_baseline_by_day(daily: pd.DataFrame) -> Figure:
    labels = {"pctr": "Сортировка по pctr", "constant": "Сортировка по item_id"}
    figure = px.line(
        daily.rename(columns=labels), x="day", y=list(labels.values()), markers=True,
        template=TEMPLATE, color_discrete_sequence=["#225EA8", "#718096"],
        title="Качество базовых ранжирований по дням",
        labels={"day": "День", "value": "NDCG@10", "variable": "Ранжирование"},
    )
    return figure.update_xaxes(dtick=1).update_yaxes(tickformat=".3f")
