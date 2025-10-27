"""Model evaluation pipeline that logs metrics and artifacts to MLflow."""

import logging
import os
import random
import time

from datasets import load_dataset
import joblib
import mlflow
import numpy as np
from setfit import SetFitModel
import torch

from nygaardcodecommentclassification.config import (
    LABELS,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    PROJ_ROOT,
    RAW_DATA_DIR,
    SENTENCE_TRANSFORMER_MODELS,
    FEATURE_TYPES,
    LANGUAGES,
)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

def main():
    return

if __name__ == "__main__":
    log_fmt = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    logging.basicConfig(level=logging.INFO, format=log_fmt)
    logger = logging.getLogger(__name__)
    main()
    