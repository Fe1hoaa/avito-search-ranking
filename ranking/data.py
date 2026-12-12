"""Загрузка кандидатов и проверка ключей датасета."""

from pathlib import Path

import pandas as pd


KEY_COLUMNS = ["search_id", "item_id"]
STRING_COLUMNS = [*KEY_COLUMNS, "query", "title"]
INTEGER_COLUMNS = [
    "day", "category", "location_id", "user_known", "user_history_present",
    "user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
]
FLOAT_COLUMNS = [
    "pctr", "price", "item_age_days", "user_item_hours_since_view",
    "user_logcat_view_share_7d", "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d", "price_vs_user_logcat_median_7d",
]
FEATURE_DTYPES = {
    **dict.fromkeys(STRING_COLUMNS, "string[pyarrow]"),
    **dict.fromkeys(INTEGER_COLUMNS, "Int32"),
    **dict.fromkeys(FLOAT_COLUMNS, "float64"),
}
KEY_DTYPES = {column: FEATURE_DTYPES[column] for column in KEY_COLUMNS}


def load_candidates(data_dir: Path, split: str, *, include_text: bool = True) -> pd.DataFrame:
    """Прочитать архив для указанной выборки, сохранив идентификаторы строками."""
    if split not in {"train", "test"}:
        raise ValueError(f"Неизвестная выборка: {split}")

    canonical_path = data_dir / f"{split}.csv.gz"
    local_path = data_dir / f"{split}.gz"
    path = canonical_path if canonical_path.exists() else local_path
    columns = FEATURE_DTYPES.copy()
    if split == "train":
        columns["target"] = "Int8"

    text_columns = {"query", "title"} if not include_text else set()
    for column in text_columns:
        columns.pop(column)
    frame = pd.read_csv(
        path, dtype=columns, keep_default_na=False, na_values=[""],
        usecols=lambda column: column not in text_columns,
    )
    if set(frame.columns) != set(columns):
        raise ValueError(f"Схема {path.name} отличается от ожидаемой")
    return frame


def load_sample_keys(data_dir: Path) -> pd.DataFrame:
    """Прочитать только ключи из шаблона ответа."""
    return pd.read_csv(
        data_dir / "sample_submission.csv",
        usecols=KEY_COLUMNS,
        dtype=KEY_DTYPES,
        keep_default_na=False,
        na_values=[""],
    )[KEY_COLUMNS]


def compare_candidate_keys(candidates: pd.DataFrame, sample_keys: pd.DataFrame) -> pd.Series:
    """Проверить набор пар и их порядок независимо друг от друга."""
    keys = candidates[KEY_COLUMNS].reset_index(drop=True)
    sample_keys = sample_keys[KEY_COLUMNS].reset_index(drop=True)
    same_order = keys.equals(sample_keys)
    same_pairs = same_order or keys.sort_values(KEY_COLUMNS, ignore_index=True).equals(
        sample_keys.sort_values(KEY_COLUMNS, ignore_index=True)
    )
    return pd.Series({
        "Строк в тесте": len(keys),
        "Строк в шаблоне": len(sample_keys),
        "Дубликаты пар в шаблоне": int(sample_keys.duplicated().sum()),
        "Пустые ключи в шаблоне": int(sample_keys.isna().any(axis=1).sum()),
        "Пары совпадают": same_pairs,
        "Порядок совпадает": same_order,
    }, name="Проверка")
