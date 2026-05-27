"""Bitext customer support dataset loader and helpers.

The dataset is downloaded from Hugging Face Hub on first use and cached
locally under ``DATA_DIR``. The parsed DataFrame is held in a module-level
variable, so subsequent calls return the same in-memory object.

Helpers (``get_categories``, ``get_intents``, ``filter_df``) are
case-insensitive: categories are upper-cased and intents lower-cased
before comparison to match the dataset's own casing convention.
"""

import pandas as pd
from huggingface_hub import hf_hub_download

from src.common.constants import (
    BITEXT_HF_FILENAME,
    BITEXT_HF_REPO_ID,
    DATA_DIR,
)

# Required columns; validated once at load time so failures surface early.
_REQUIRED_COLUMNS: set[str] = {"category", "intent", "instruction", "response"}

# Module-level cache: populated on first call to ``load_dataset``.
_df: pd.DataFrame | None = None


def load_dataset() -> pd.DataFrame:
    """Load the Bitext dataset, downloading it from HF Hub if needed.

    On first call, downloads the CSV to ``DATA_DIR`` (if not already
    present), parses it into a DataFrame, and validates required columns.
    Subsequent calls return the cached DataFrame without re-reading from disk.

    Returns:
        The full dataset as a pandas DataFrame.

    Raises:
        ValueError: If the loaded CSV is missing required columns.
    """
    global _df
    if _df is not None:
        return _df

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = hf_hub_download(
        repo_id=BITEXT_HF_REPO_ID,
        filename=BITEXT_HF_FILENAME,
        repo_type="dataset",
        local_dir=str(DATA_DIR),
    )

    df = pd.read_csv(csv_path)

    missing = _REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"Bitext CSV is missing required columns: {sorted(missing)}. Got columns: {sorted(df.columns)}"
        )

    _df = df
    return _df


def get_categories() -> list[str]:
    """Return all unique categories in the dataset, sorted alphabetically."""
    df = load_dataset()
    return sorted(df["category"].dropna().unique().tolist())


def get_intents(category: str | None = None) -> list[str]:
    """Return all unique intents, optionally restricted to a category.

    Args:
        category: If provided, only intents within this category are
            returned. Matching is case-insensitive.

    Returns:
        Sorted list of unique intent names.
    """
    df = load_dataset()
    if category is not None:
        df = df[df["category"].str.upper() == category.upper()]
    return sorted(df["intent"].dropna().unique().tolist())


def filter_df(
    category: str | None = None,
    intent: str | None = None,
) -> pd.DataFrame:
    """Return a subset of the dataset filtered by category and/or intent.

    Both filters are case-insensitive. If both are ``None``, the full
    dataset is returned (as a copy, to keep the cached DataFrame
    immutable from the caller's perspective).

    Args:
        category: Optional category name (case-insensitive).
        intent: Optional intent name (case-insensitive).

    Returns:
        Filtered DataFrame copy.
    """
    df = load_dataset()
    mask = pd.Series(True, index=df.index)
    if category is not None:
        mask &= df["category"].str.upper() == category.upper()
    if intent is not None:
        mask &= df["intent"].str.lower() == intent.lower()
    return df[mask].copy()
