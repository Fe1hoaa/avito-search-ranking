"""Таблицы для исследовательского анализа показов и выдач."""

import pandas as pd

from ranking.data.dataset import KEY_COLUMNS


NUMERIC_PROFILE_COLUMNS = [
    "pctr", "price", "item_age_days", "user_views_7d", "user_item_views_7d",
    "price_vs_user_logcat_median_7d",
]


def build_search_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Свернуть показы в одну строку на выдачу."""
    data = frame[["search_id", "item_id", "day", "category"]]
    if "target" in frame:
        data = data.assign(
            target=frame["target"],
            contact=frame["target"].eq(3),
        )
    grouped = data.groupby("search_id", sort=False)
    searches = grouped.agg(
        impressions=("item_id", "size"),
        day=("day", "first"),
        category=("category", "first"),
        day_values=("day", "nunique"),
        category_values=("category", "nunique"),
    )
    if "target" in frame:
        searches["has_action"] = grouped["target"].max().gt(0)
        searches["has_contact"] = grouped["contact"].any()
    return searches


def dataset_overview(frame: pd.DataFrame, searches: pd.DataFrame) -> pd.Series:
    pctr = frame["pctr"]
    return pd.Series({
        "Показы": len(frame),
        "Выдачи": len(searches),
        "Уникальные объявления": frame["item_id"].nunique(),
        "Категории": frame["category"].nunique(),
        "Первый день": frame["day"].min(),
        "Последний день": frame["day"].max(),
        "Пустые ключи": int(frame[KEY_COLUMNS].isna().any(axis=1).sum()),
        "Дубликаты пар": int(frame.duplicated(KEY_COLUMNS).sum()),
        "Выдачи с несколькими днями": int(searches["day_values"].gt(1).sum()),
        "Выдачи с несколькими категориями": int(searches["category_values"].gt(1).sum()),
        "Пустой или некорректный pctr": int((~pctr.between(0, 1)).sum()),
    })


def split_overlap(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Оценить пересечение ключей и покрытие тестовых показов по item_id."""
    seen_items = pd.Index(train["item_id"].unique())
    seen_test_rows = test["item_id"].isin(seen_items)
    shared_searches = pd.Index(train["search_id"].unique()).intersection(test["search_id"].unique())
    known_items = test.loc[seen_test_rows, "item_id"].nunique()
    return pd.DataFrame.from_dict({
        "Выдачи": (len(shared_searches), test["search_id"].nunique()),
        "Уникальные объявления": (known_items, test["item_id"].nunique()),
        "Показы объявлений": (int(seen_test_rows.sum()), len(test)),
    }, orient="index", columns=["Присутствуют в train", "Всего в test"]).assign(
        **{"Доля от test": lambda data: data["Присутствуют в train"] / data["Всего в test"]}
    )


def missing_rates(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    common = test.columns.intersection(train.columns)
    rates = pd.DataFrame({
        "train": train[common].isna().mean(),
        "test": test[common].isna().mean(),
    })
    rates["Дельта test − train"] = rates["test"] - rates["train"]
    return rates.sort_values("test", ascending=False)


def numeric_profile(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    percentiles = [0.01, 0.1, 0.5, 0.9, 0.99]
    return pd.concat({
        name: frame[NUMERIC_PROFILE_COLUMNS].quantile(percentiles).T
        for name, frame in {"train": train, "test": test}.items()
    }, names=["Выборка", "Признак"]).rename(columns=lambda value: f"p{round(value * 100):02}")


def label_distribution(train: pd.DataFrame) -> pd.DataFrame:
    counts = train["target"].value_counts().reindex([0, 1, 3], fill_value=0)
    result = counts.rename_axis("target").rename("impressions").reset_index()
    result["action"] = ["Без действия", "Открытие без контакта", "Контакт"]
    result["share"] = result["impressions"] / len(train)
    return result


def overview_by_day(frame: pd.DataFrame, searches: pd.DataFrame, split: str) -> pd.DataFrame:
    shown = frame.groupby("day").agg(
        impressions=("item_id", "size"),
        median_pctr=("pctr", "median"),
        user_history_share=("user_history_present", "mean"),
    )
    groups = searches.groupby("day").agg(
        searches=("impressions", "size"),
        median_size=("impressions", "median"),
    )
    if "target" in frame:
        groups["action_search_share"] = searches.groupby("day")["has_action"].mean()
        groups["contact_search_share"] = searches.groupby("day")["has_contact"].mean()
    return shown.join(groups).assign(split=split).reset_index()


def pctr_calibration(train: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Сравнить pctr с наблюдаемыми действиями по квантильным корзинам."""
    data = train[["pctr", "target"]].assign(
        action=train["target"].gt(0),
        contact=train["target"].eq(3),
    )
    bucket = pd.qcut(data["pctr"], bins, duplicates="drop")
    summary = data.groupby(bucket, observed=True).agg(
        min_pctr=("pctr", "min"),
        max_pctr=("pctr", "max"),
        impressions=("target", "size"),
        mean_pctr=("pctr", "mean"),
        action_share=("action", "mean"),
        contact_share=("contact", "mean"),
        mean_gain=("target", "mean"),
    )
    lower = summary.pop("min_pctr").map("{:.5f}".format)
    upper = summary.pop("max_pctr").map("{:.5f}".format)
    summary.insert(0, "pctr_range", lower + " – " + upper)
    return summary.reset_index(drop=True)


def baseline_by_day(searches: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Агрегировать NDCG с одинаковым весом каждой оцениваемой выдачи."""
    by_day = scores.join(searches["day"], how="left")
    daily = by_day.groupby("day").mean()
    daily["scored_searches"] = by_day.groupby("day").size()
    return daily.reset_index()
