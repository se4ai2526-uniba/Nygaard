"""Dataset acquisition and deterministic cleansing utilities.

Overview
--------
This module downloads the Nygaard code comment classification dataset from
Hugging Face and applies a reproducible sequence of cleaning transformations
to each language/split pair (`java`, `python`, `pharo` x `train`, `test`). Raw
parquet files are written to `data/raw/`; cleaned artifacts live in
`data/interim/`.

Cleaning Pipeline (Ordered)
--------------------------
1. `squash_conflicting_labels`: Merge multi-label targets for duplicated
     `combo` values using elementwise logical OR.
2. `remove_duplicate_combos`: Drop remaining duplicate `combo` rows.
3. `remove_short_comments`: Enforce a minimum character length (default=5).
4. `clean_whitespace_in_combo`: Normalize whitespace/newlines in `combo`.
5. `remove_java_extension`: Strip trailing `.java` for Java only.
6. `remove_duplicate_combos`: Run again to catch duplicates produced by prior steps.

CLI Usage
---------
Download raw splits:
        python -m nygaardcodecommentclassification.dataset download
Clean existing raw parquet files:
        python -m nygaardcodecommentclassification.dataset clean

Functions
---------
- `load_dataset_from_hf()`: Download and save raw splits.
- `clean_dataset(datasets)`: Apply all cleaning steps to provided splits.
- `clean_command()`: CLI entry point for cleaning.
- `remove_duplicate_combos`: Remove duplicate rows based on the `combo` column.
- `remove_short_comments`: Filter out comments below a minimum length.
- `squash_conflicting_labels`: Merge conflicting multi-label targets for duplicates.
- `clean_whitespace_in_combo`: Normalize whitespace and newlines in `combo`.
- `remove_java_extension`: Strip trailing `.java` extensions for Java only.

Raises:
------
`RuntimeError`: Propagated errors during Hugging Face dataset download.
`FileNotFoundError`: Missing expected parquet files during CLI operations.
"""

import argparse
import logging
import os
from typing import Any, List, Sequence

from datasets import load_dataset
import pandas as pd

from nygaardcodecommentclassification import config

logger = logging.getLogger(__name__)

log_fmt = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
logging.basicConfig(level=logging.INFO, format=log_fmt)


def save_dataset(dataset: pd.DataFrame, split_name: str) -> None:
    """Save a cleaned dataset split to the interim data directory.

    Args:
        dataset: A pandas DataFrame containing the cleaned split.
        split_name: The split identifier, e.g., `"java_train"`.

    Returns:
        None. Writes a parquet file under `data/interim/`.
    """
    os.makedirs(config.INTERIM_DATA_DIR, exist_ok=True)
    out_name = f"{split_name}-cleaned-00000-of-00001.parquet"
    out_path = config.INTERIM_DATA_DIR / out_name

    logger.info(f"Saving cleaned split '{split_name}' to: {out_path}")

    dataset.to_parquet(out_path, index=False)


def squash_conflicting_labels(
    dataset: pd.DataFrame,
    split_name: str,
    color: str,
    reset_color: str,
) -> pd.DataFrame:
    """Merge entries with the same `combo` but conflicting multi-label targets.

    For duplicated `combo` values with differing `labels`, this function
    merges labels elementwise using a logical OR (clip of the sum) and keeps a
    single representative row.

    Args:
        dataset: Input pandas DataFrame with `combo` and `labels` columns.
        split_name: Language/split identifier used for logging.
        color: ANSI color string for log output.
        reset_color: ANSI reset code for log output.

    Returns:
        A pandas DataFrame with conflicts resolved and duplicates merged.
    """
    import numpy as np

    if "combo" not in dataset.columns or "labels" not in dataset.columns:
        return dataset

    before_count = len(dataset)

    # Convert labels array to string for comparison
    dataset["labels_str"] = dataset["labels"].apply(
        lambda x: str(x.tolist()) if hasattr(x, "tolist") else str(x)
    )

    # Find duplicated combo values
    duplicated_combos = dataset[dataset["combo"].duplicated(keep=False)]["combo"].unique()

    rows_to_squash = []
    for combo_value in duplicated_combos:
        matching_rows = dataset[dataset["combo"] == combo_value]
        unique_labels = matching_rows["labels_str"].unique()

        # Only process if there are conflicting labels (more than one unique label)
        if len(unique_labels) > 1:
            # Merge the labels
            labels_arrays = [np.array(lbl) for lbl in matching_rows["labels"]]
            # [1, 0, 0], [1, 1, 0] -> [2, 1, 0] -> clip to [1, 1, 0]
            merged = np.sum(labels_arrays, axis=0)
            merged = np.clip(merged, 0, 1)

            # Create a new row with merged labels
            new_row = matching_rows.iloc[0].copy()
            new_row["labels"] = merged
            rows_to_squash.append((combo_value, new_row))

    if rows_to_squash:
        # Remove all rows with conflicting labels
        conflicting_combo_values = [combo for combo, _ in rows_to_squash]
        dataset = dataset[~dataset["combo"].isin(conflicting_combo_values)]

        # Add back the squashed rows
        for combo_value, new_row in rows_to_squash:
            dataset = pd.concat([dataset, new_row.to_frame().T], ignore_index=True)

        after_count = len(dataset)
        squashed = before_count - after_count
        logging.info(
            f"{color}[{split_name}] Squashed {len(conflicting_combo_values)} combo entries with conflicting labels (removed {squashed} duplicate rows).{reset_color}"
        )
    else:
        logging.info(
            f"{color}[{split_name}] No conflicting labels found in duplicate combo entries.{reset_color}"
        )

    # Drop the temporary labels_str column
    dataset = dataset.drop(columns=["labels_str"])
    return dataset


def remove_duplicate_combos(
    dataset: pd.DataFrame,
    split_name: str,
    color: str,
    reset_color: str,
) -> pd.DataFrame:
    """Remove rows with duplicate `combo` values, keeping the first occurrence.

    Args:
        dataset: Input pandas DataFrame containing a `combo` column.
        split_name: Language/split identifier used for logging.
        color: ANSI color string for log output.
        reset_color: ANSI reset code for log output.

    Returns:
        A pandas DataFrame with unique `combo` values.
    """
    before_count = len(dataset)
    dataset = dataset.drop_duplicates(subset=["combo"], keep="first")
    after_count = len(dataset)
    removed = before_count - after_count
    logging.info(
        f"{color}[{split_name}] Removed {removed} duplicate combos. Remaining records: {after_count}{reset_color}"
    )
    return dataset


def remove_short_comments(
    dataset: pd.DataFrame,
    split_name: str,
    color: str,
    reset_color: str,
    min_length: int = 5,
) -> pd.DataFrame:
    """Remove comments shorter than a minimum character length.

    Args:
        dataset: Input pandas DataFrame with a `comment_sentence` column.
        split_name: Language/split identifier used for logging.
        color: ANSI color string for log output.
        reset_color: ANSI reset code for log output.
        min_length: Minimum allowed length (in characters) of a comment.

    Returns:
        A pandas DataFrame filtered to comments with length >= `min_length`.
    """
    before_count = len(dataset)
    dataset = dataset[dataset["comment_sentence"].str.len() >= min_length]
    after_count = len(dataset)
    removed = before_count - after_count
    logging.info(
        f"{color}[{split_name}] Removed {removed} comments shorter than {min_length} characters. Remaining records: {after_count}{reset_color}"
    )
    return dataset


def clean_whitespace_in_comments(
    dataset: pd.DataFrame,
    split_name: str,
    color: str,
    reset_color: str,
) -> pd.DataFrame:
    """Normalize whitespace in the `comment_sentence` column.

    Strips leading/trailing whitespace and collapses internal multiple spaces
    to a single space.

    Args:
        dataset: Input pandas DataFrame with a `comment_sentence` column.
        split_name: Language/split identifier used for logging.
        color: ANSI color string for log output.
        reset_color: ANSI reset code for log output.

    Returns:
        A pandas DataFrame with normalized `comment_sentence` values.
    """

    def clean_whitespace(comment):
        # Remove leading and trailing whitespace
        comment = comment.strip()
        # Replace multiple consecutive spaces with a single space
        return " ".join(comment.split())

    before_series = dataset["comment_sentence"].copy()
    dataset["comment_sentence"] = dataset["comment_sentence"].apply(clean_whitespace)
    touched = (before_series != dataset["comment_sentence"]).sum()
    logging.info(
        f"{color}[{split_name}] Cleaned whitespace issues in {touched} comments.{reset_color}"
    )
    return dataset


def clean_combo_whitespace_single(combo: Any) -> Any:
    """Normalize whitespace and newlines in a single `combo` string.

    Args:
        combo: The raw `combo` string value.

    Returns:
        A cleaned `combo` string with tabs replaced, extra spaces collapsed,
        and empty lines removed. Returns the original value if non-string.
    """
    if not combo or not isinstance(combo, str):
        return combo
    # Replace tabs with spaces
    combo = combo.replace("\t", " ")
    # Split by newlines to handle each line separately
    lines = combo.split("\n")
    cleaned_lines = []
    for line in lines:
        # Remove leading/trailing whitespace from each line
        # and replace multiple consecutive spaces with a single space
        cleaned_line = " ".join(line.split())
        if cleaned_line:  # Only keep non-empty lines
            cleaned_lines.append(cleaned_line)
    # Join lines back, removing multiple consecutive newlines
    return "\n".join(cleaned_lines) if cleaned_lines else ""


def remove_java_extension_single(combo: Any) -> Any:
    """Remove the trailing `.java` extension from a single `combo` string.

    Args:
        combo: A `combo` string, typically a file path or identifier.

    Returns:
        The input string without the `.java` extension if present; otherwise
        returns the input unchanged.
    """
    if isinstance(combo, str) and combo.endswith(".java"):
        return combo[:-5]
    return combo


def clean_whitespace_in_combo(
    dataset: pd.DataFrame,
    split_name: str,
    color: str,
    reset_color: str,
) -> pd.DataFrame:
    """Normalize whitespace in the `combo` column.

    Args:
        dataset: Input pandas DataFrame with a `combo` column.
        split_name: Language/split identifier used for logging.
        color: ANSI color string for log output.
        reset_color: ANSI reset code for log output.

    Returns:
        A pandas DataFrame with normalized `combo` values.
    """
    if "combo" in dataset.columns:
        before_series = dataset["combo"].copy()
        dataset["combo"] = dataset["combo"].apply(clean_combo_whitespace_single)
        touched = (before_series != dataset["combo"]).sum()
        logging.info(
            f"{color}[{split_name}] Cleaned whitespace issues in {touched} combo entries.{reset_color}"
        )
    return dataset


def remove_java_extension(
    dataset: pd.DataFrame,
    split_name: str,
    color: str,
    reset_color: str,
) -> pd.DataFrame:
    """Remove `.java` extension from `combo` values for Java language splits.

    Args:
        dataset: Input pandas DataFrame with a `combo` column.
        split_name: Language/split identifier used for logging.
        color: ANSI color string for log output.
        reset_color: ANSI reset code for log output.

    Returns:
        A pandas DataFrame with Java `.java` suffixes removed from `combo`.
    """
    if "combo" not in dataset.columns:
        return dataset

    # Only apply to Java splits
    if not split_name.startswith("java"):
        return dataset

    before_series = dataset["combo"].copy()
    dataset["combo"] = dataset["combo"].apply(remove_java_extension_single)
    touched = (before_series != dataset["combo"]).sum()
    logging.info(
        f"{color}[{split_name}] Removed '.java' extension from {touched} combo entries.{reset_color}"
    )
    return dataset


def clean_dataset(datasets: Sequence[pd.DataFrame]) -> List[pd.DataFrame]:
    """Apply all cleaning steps to the provided list of split DataFrames.

    The following operations are performed in order per split:
    1) Merge conflicting labels for duplicated `combo` values.
    2) Drop duplicate `combo` rows.
    3) Remove very short comments.
    4) Normalize whitespace in `combo`.
    5) Remove `.java` suffix for Java splits.
    6) Drop duplicate `combo` rows again (post-transform).

    Args:
        datasets: Iterable of pandas DataFrames corresponding to
            `config.LANGUAGES_SPLITS` order.

    Returns:
        List of cleaned pandas DataFrames in the same order.
    """
    # ANSI color codes for different splits
    colors = {
        "java_train": "\033[94m",  # Blue
        "java_test": "\033[96m",  # Cyan
        "python_train": "\033[92m",  # Green
        "python_test": "\033[93m",  # Yellow
        "pharo_train": "\033[95m",  # Magenta
        "pharo_test": "\033[91m",  # Red
    }
    reset_color = "\033[0m"

    splits = []
    for dataset, split_name in zip(datasets, config.LANGUAGES_SPLITS):
        color = colors.get(split_name, "")
        initial_count = len(dataset)
        logging.info(
            f"{color}[{split_name}] Cleaning dataset... Starting from {initial_count} records.{reset_color}"
        )

        # Apply all cleaning steps sequentially on the same dataset
        dataset = squash_conflicting_labels(dataset, split_name, color, reset_color)
        dataset = remove_duplicate_combos(dataset, split_name, color, reset_color)
        dataset = remove_short_comments(dataset, split_name, color, reset_color)
        # dataset = clean_whitespace_in_comments(dataset, split_name, color, reset_color)
        dataset = clean_whitespace_in_combo(dataset, split_name, color, reset_color)
        dataset = remove_java_extension(dataset, split_name, color, reset_color)
        dataset = remove_duplicate_combos(dataset, split_name, color, reset_color)

        final_count = len(dataset)
        total_removed = initial_count - final_count
        logging.info(
            f"{color}[{split_name}] Dataset cleaning completed. Final: {final_count} records (removed {total_removed} total){reset_color}"
        )
        splits.append(dataset)

    return splits


def load_dataset_from_hf() -> None:
    """Download all splits from Hugging Face and save under `data/raw/`.

    Uses the dataset specified by `config.DATASET_NAME`. Each split is saved
    as a parquet file named `{split}-00000-of-00001.parquet`.

    Raises:
        FileNotFoundError: If the output directory cannot be created.
        RuntimeError: If loading from Hugging Face fails.
    """
    os.makedirs(config.RAW_DATA_DIR, exist_ok=True)

    logger = logging.getLogger(__name__)
    logger.info("Starting raw dataset download from Hugging Face...")
    logger.info(f"Loading dataset '{config.DATASET_NAME}' from Hugging Face...")

    ds = load_dataset(config.DATASET_NAME)

    splits = []

    for split_name, split in ds.items():
        out_name = f"{split_name}-00000-of-00001.parquet"
        out_path = config.RAW_DATA_DIR / out_name

        logger.info(f"Saving split '{split_name}' to: {out_path}")

        df = split.to_pandas()
        df.to_parquet(out_path, index=False)
        splits.append(df)

    logger.info("Dataset preparation script completed successfully.")


def clean_command() -> None:
    """Load raw parquet files, clean them, and write to `data/interim/`.

    This is the CLI entry point used by `python -m nygaardcodecommentclassification.dataset`
    when the `clean` subcommand is provided. It expects raw parquet files for
    all known language/split combinations to be present under `data/raw/`.
    """
    # Load from existing parquet files
    splits = []
    for split_name in config.LANGUAGES_SPLITS:
        split_path = config.RAW_DATA_DIR / f"{split_name}-00000-of-00001.parquet"
        if split_path.exists():
            splits.append(pd.read_parquet(split_path))
        else:
            logger.warning(f"File not found: {split_path}")

    cleaned_splits = clean_dataset(splits)
    for split_name, cleaned_split in zip(config.LANGUAGES_SPLITS, cleaned_splits):
        save_dataset(cleaned_split, split_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dataset management tools.")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Download command
    subparsers.add_parser("download", help="Download dataset from HuggingFace")

    # Clean command
    subparsers.add_parser("clean", help="Clean datasets")

    args = parser.parse_args()

    if args.command == "download":
        load_dataset_from_hf()
    elif args.command == "clean":
        clean_command()
    else:
        parser.print_help()
