import logging
import os

from datasets import load_dataset

from nygaardcodecommentclassification.config import DATASET_NAME, RAW_DATA_DIR



def main():
    """Download the dataset and save each split into the raw data directory."""
    os.makedirs(RAW_DATA_DIR, exist_ok=True)

    logger = logging.getLogger(__name__)
    logger.info("Starting raw dataset download from Hugging Face...")
    logger.info(f"Loading dataset '{DATASET_NAME}' from Hugging Face...")

    ds = load_dataset(DATASET_NAME)

    for split_name, split in ds.items():
        out_name = f"{split_name}-00000-of-00001.parquet"
        out_path = RAW_DATA_DIR / out_name

        logger.info(f"Saving split '{split_name}' to: {out_path}")

        df = split.to_pandas()
        df.to_parquet(out_path, index=False)

    logger.info("Dataset preparation script completed successfully.")


if __name__ == "__main__":
    log_fmt = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    logging.basicConfig(level=logging.INFO, format=log_fmt)
    main()
