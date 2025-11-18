"""Feature extraction utilities for embeddings and label arrays.

This module loads language-specific splits, computes sentence embeddings using
SetFit/Sentence-Transformer models, and stores both embeddings and labels as
NumPy arrays under `data/processed/`.
"""

import argparse
import os

from loguru import logger
import numpy as np
import pandas as pd
from setfit import SetFitModel
import torch

from nygaardcodecommentclassification import config

torch.manual_seed(config.SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(config.SEED)


def main(
    splits: str = "java_train,java_test,python_train,python_test,pharo_train,pharo_test",
    text_column: str = "combo",
    emb_name: str = "embeddings_{split}.npy",
    labels_name: str = "labels_{split}.npy",
    model_name: str = "NLBSE/nlbse26_{lang}",
    input_dir: str = "raw",
) -> None:
    """Generate embeddings and label arrays for the requested splits.

    Args:
        splits: Comma-separated list of split identifiers (e.g., ``"java_train"``).
        text_column: Name of the text column to encode (e.g., ``"combo"``).
        emb_name: Filename template for embedding outputs (uses ``{split}``).
        labels_name: Filename template for label outputs (uses ``{split}``).
        model_name: HF model name template parameterized by language (``{lang}``).
        input_dir: Input directory alias: ``"raw"`` or ``"clean"``.

    Returns:
        None. Saves ``.npy`` files for embeddings and labels under
        `data/processed/`.

    Raises:
        FileNotFoundError: If an expected parquet split is missing.
        ValueError: If the specified text column does not exist in a split.
    """
    # Map alias to actual directory
    if input_dir == "raw":
        data_dir = config.RAW_DATA_DIR
        file_suffix = "00000-of-00001"
    elif input_dir == "clean":
        data_dir = config.INTERIM_DATA_DIR
        file_suffix = "cleaned-00000-of-00001"
    else:
        raise ValueError(f"Invalid input_dir: {input_dir}. Must be 'raw' or 'clean'.")

    os.makedirs(config.PROCESSED_DATA_DIR, exist_ok=True)
    splits_list = [s.strip() for s in splits.split(",") if s.strip()]
    langs = sorted({s.split("_")[0] for s in splits_list if "_" in s})
    logger.info(f"Loading embedding model: {model_name}")
    logger.info(f"Using input directory: {data_dir}")

    for lang in langs:
        embedder = SetFitModel.from_pretrained(model_name.format(lang=lang))
        logger.info(f"=== Processing language: {lang} ===")
        train_split = f"{lang}_train"
        test_split = f"{lang}_test"
        train_file = data_dir / f"{train_split}-{file_suffix}.parquet"
        test_file = data_dir / f"{test_split}-{file_suffix}.parquet"

        # === TRAIN SPLIT ===
        if not train_file.exists():
            raise FileNotFoundError(f"Train file missing: {train_file}")

        logger.info(f"Loading train split: {train_file}")
        df_train = pd.read_parquet(train_file)

        if text_column not in df_train.columns:
            raise ValueError(f"Text column '{text_column}' not found in {train_file}")

        texts_train = df_train[text_column].fillna("").astype(str).tolist()

        # Save embeddings as .npy
        logger.info(f"Computing embeddings for {train_split}")
        embeddings_train = embedder.encode(texts_train, show_progress_bar=True)
        emb_out = config.PROCESSED_DATA_DIR / emb_name.format(split=train_split)
        np.save(emb_out, embeddings_train)
        logger.info(f"Embeddings (train) saved to {emb_out} - shape: {embeddings_train.shape}")

        # Save labels as .npy
        if "labels" in df_train.columns:
            labels_arr = np.vstack(df_train["labels"].apply(lambda x: np.array(x)).values)
            labels_out = config.PROCESSED_DATA_DIR / labels_name.format(split=train_split)
            np.save(labels_out, labels_arr)
            logger.info(f"Labels (train) saved to {labels_out} - shape: {labels_arr.shape}")

        # === TEST SPLIT ===
        if not test_file.exists():
            raise FileNotFoundError(f"Test file missing: {test_file}")

        logger.info(f"Loading test split: {test_file}")
        df_test = pd.read_parquet(test_file)

        if text_column not in df_test.columns:
            raise ValueError(f"Text column '{text_column}' not found in {test_file}")

        texts_test = df_test[text_column].fillna("").astype(str).tolist()

        # Save embeddings as .npy
        logger.info(f"Computing embeddings for {test_split}")
        embeddings_test = embedder.encode(texts_test, show_progress_bar=True)
        emb_out = config.PROCESSED_DATA_DIR / emb_name.format(split=test_split)
        np.save(emb_out, embeddings_test)
        logger.info(f"Embeddings (test) saved to {emb_out} - shape: {embeddings_test.shape}")

        # Save labels as .npy
        if "labels" in df_test.columns:
            labels_arr = np.vstack(df_test["labels"].apply(lambda x: np.array(x)).values)
            labels_out = config.PROCESSED_DATA_DIR / labels_name.format(split=test_split)
            np.save(labels_out, labels_arr)
            logger.info(f"Labels (test) saved to {labels_out} - shape: {labels_arr.shape}")

    logger.success("Feature extraction completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate embeddings and labels for datasets.")

    parser.add_argument(
        "--input-dir",
        type=str,
        choices=["raw", "clean"],
        default="raw",
        help="Input directory: 'raw' for raw data (default) or 'clean' for cleaned data.",
    )
    args = parser.parse_args()

    main(
        input_dir=args.input_dir,
    )
