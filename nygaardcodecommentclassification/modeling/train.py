"""Training entry points for the Nygaard code comment classifiers."""

import logging
import warnings

from catboost import CatBoostClassifier
from datasets import load_dataset
import joblib
import mlflow
import numpy as np
import optuna
import optuna.logging
import json
from setfit import SetFitModel, Trainer, TrainingArguments
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.multioutput import MultiOutputClassifier
import torch
import time
from mlflow.tracking import MlflowClient

from nygaardcodecommentclassification.config import (
    FEATURE_TYPES,
    LANGUAGES,
    MODELS_DIR,
    OPTUNA_CROSS_VALIDATION_FOLDS,
    OPTUNA_TRIALS,
    PROCESSED_DATA_DIR,
    PROJ_ROOT,
    RAW_DATA_DIR,
    SEED,
    SENTENCE_TRANSFORMER_MODELS,
)

import dagshub
dagshub.init(repo_owner='se4ai2526-uniba', repo_name='Nygaard', mlflow=True)


warnings.filterwarnings("ignore", category=UserWarning)
logger = logging.getLogger(__name__)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


def train_catboost(language: str, feature_type: str):
    return

def train_sentence_transformer(language: str, model_name: str, model_path_hf: str):
    return

def main():
    """Configure MLflow and orchestrate CatBoost and SetFit training runs."""
    mlruns_dir = PROJ_ROOT / "mlruns"
    mlruns_dir.mkdir(exist_ok=True)
    tracking_uri = mlruns_dir.as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    logger.info(f"MLflow tracking URI: {tracking_uri}")
    for lang in LANGUAGES:
        for feature_type in FEATURE_TYPES:
            train_catboost(lang, feature_type)
        for model_name, model_path_hf in SENTENCE_TRANSFORMER_MODELS.items():
            train_sentence_transformer(lang, model_name, model_path_hf)
            
if __name__ == "__main__":
    log_fmt = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    logging.basicConfig(level=logging.INFO, format=log_fmt)
    print("GPU available:", torch.cuda.is_available())
    main()
