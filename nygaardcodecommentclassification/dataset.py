import argparse
import logging
import os

from datasets import load_dataset
import pandas as pd

from nygaardcodecommentclassification import config

logger = logging.getLogger(__name__)

log_fmt = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
logging.basicConfig(level=logging.INFO, format=log_fmt)


def save_dataset(dataset, split_name):
    """Save the cleaned dataset split to the cleaned data directory."""
    os.makedirs(config.INTERIM_DATA_DIR, exist_ok=True)
    out_name = f"{split_name}-cleaned-00000-of-00001.parquet"
    out_path = config.INTERIM_DATA_DIR / out_name

    logger.info(f"Saving cleaned split '{split_name}' to: {out_path}")

    dataset.to_parquet(out_path, index=False)


def squash_conflicting_labels(dataset, split_name, color, reset_color):
    """Squash identical combo values with conflicting labels by merging them."""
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


def remove_duplicate_combos(dataset, split_name, color, reset_color):
    """Remove duplicate combo values, keeping only the first occurrence."""
    before_count = len(dataset)
    dataset = dataset.drop_duplicates(subset=["combo"], keep="first")
    after_count = len(dataset)
    removed = before_count - after_count
    logging.info(
        f"{color}[{split_name}] Removed {removed} duplicate combos. Remaining records: {after_count}{reset_color}"
    )
    return dataset


def remove_short_comments(dataset, split_name, color, reset_color, min_length=5):
    """Remove comments shorter than min_length characters."""
    before_count = len(dataset)
    dataset = dataset[dataset["comment_sentence"].str.len() >= min_length]
    after_count = len(dataset)
    removed = before_count - after_count
    logging.info(
        f"{color}[{split_name}] Removed {removed} comments shorter than {min_length} characters. Remaining records: {after_count}{reset_color}"
    )
    return dataset


def clean_whitespace_in_comments(dataset, split_name, color, reset_color):
    """Clean whitespace issues in comment_sentence."""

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


def clean_combo_whitespace_single(combo):
    """Clean whitespace issues in a single combo string."""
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


def remove_java_extension_single(combo):
    """Remove '.java' extension from a single combo string."""
    if isinstance(combo, str) and combo.endswith(".java"):
        return combo[:-5]
    return combo


def clean_whitespace_in_combo(dataset, split_name, color, reset_color):
    """Clean whitespace issues in combo column."""
    if "combo" in dataset.columns:
        before_series = dataset["combo"].copy()
        dataset["combo"] = dataset["combo"].apply(clean_combo_whitespace_single)
        touched = (before_series != dataset["combo"]).sum()
        logging.info(
            f"{color}[{split_name}] Cleaned whitespace issues in {touched} combo entries.{reset_color}"
        )
    return dataset


def remove_java_extension(dataset, split_name, color, reset_color):
    """Remove '.java' extension from combo column for Java splits."""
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


def clean_dataset(datasets):
    """Clean datasets by applying multiple cleaning steps sequentially."""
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
    """Download the dataset and save each split into the raw data directory."""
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
    """Load and clean datasets."""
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
