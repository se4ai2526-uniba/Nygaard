import os

from loguru import logger
import numpy as np
import pandas as pd
from setfit import SetFitModel
import torch

from nygaardcodecommentclassification.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, SEED

torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


def main(
    splits: str = "java_train,java_test,python_train,python_test,pharo_train,pharo_test",
    text_column: str = "combo",
    emb_name: str = "embeddings_{split}.npy",
    labels_name: str = "labels_{split}.npy",
    model_name: str = "NLBSE/nlbse26_{lang}",
):
    """Generate embeddings and label arrays for the requested splits.

    Parameters
    ----------
    splits: str
        Comma-separated list of split identifiers (e.g. ``java_train``).
    text_column: str
        Name of the column containing the text used for feature extraction.
    emb_name: str
        Filename template for the embedding numpy outputs.
    labels_name: str
        Filename template for the label numpy outputs.
    model_name: str
        Hugging Face identifier of the sentence embedding model, parameterised by language.
    """
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    splits_list = [s.strip() for s in splits.split(",") if s.strip()]
    langs = sorted({s.split("_")[0] for s in splits_list if "_" in s})
    logger.info(f"Loading embedding model: {model_name}")

    for lang in langs:
        embedder = SetFitModel.from_pretrained(model_name.format(lang=lang))
        logger.info(f"=== Processing language: {lang} ===")
        train_split = f"{lang}_train"
        test_split = f"{lang}_test"
        train_file = RAW_DATA_DIR / f"{train_split}-00000-of-00001.parquet"
        test_file = RAW_DATA_DIR / f"{test_split}-00000-of-00001.parquet"

        # === TRAIN SPLIT ===
        if train_file.exists():
            logger.info(f"Loading train split: {train_file}")
            df_train = pd.read_parquet(train_file)

            if text_column not in df_train.columns:
                logger.error(f"Text column '{text_column}' not found in {train_file}")
                continue

            texts_train = df_train[text_column].fillna("").astype(str).tolist()

            # Save embeddings as .npy
            logger.info(f"Computing embeddings for {train_split}")
            embeddings_train = embedder.encode(texts_train, show_progress_bar=True)
            emb_out = PROCESSED_DATA_DIR / emb_name.format(split=train_split)
            np.save(emb_out, embeddings_train)
            logger.info(f"Embeddings (train) saved to {emb_out} - shape: {embeddings_train.shape}")

            # Save labels as .npy
            if "labels" in df_train.columns:
                labels_arr = np.vstack(df_train["labels"].apply(lambda x: np.array(x)).values)
                labels_out = PROCESSED_DATA_DIR / labels_name.format(split=train_split)
                np.save(labels_out, labels_arr)
                logger.info(f"Labels (train) saved to {labels_out} - shape: {labels_arr.shape}")
        else:
            logger.error(f"Train file missing: {train_file}")
            continue

        # === TEST SPLIT ===
        if test_file.exists():
            logger.info(f"Loading test split: {test_file}")
            df_test = pd.read_parquet(test_file)

            if text_column not in df_test.columns:
                logger.error(f"Text column '{text_column}' not found in {test_file}")
                continue

            texts_test = df_test[text_column].fillna("").astype(str).tolist()

            # Save embeddings as .npy
            logger.info(f"Computing embeddings for {test_split}")
            embeddings_test = embedder.encode(texts_test, show_progress_bar=True)
            emb_out = PROCESSED_DATA_DIR / emb_name.format(split=test_split)
            np.save(emb_out, embeddings_test)
            logger.info(f"Embeddings (test) saved to {emb_out} - shape: {embeddings_test.shape}")

            # Save labels as .npy
            if "labels" in df_test.columns:
                labels_arr = np.vstack(df_test["labels"].apply(lambda x: np.array(x)).values)
                labels_out = PROCESSED_DATA_DIR / labels_name.format(split=test_split)
                np.save(labels_out, labels_arr)
                logger.info(f"Labels (test) saved to {labels_out} - shape: {labels_arr.shape}")
        else:
            logger.error(f"Test file missing: {test_file}")

    logger.success("Feature extraction completed.")


if __name__ == "__main__":
    main()
