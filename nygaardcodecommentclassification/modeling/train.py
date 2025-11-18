"""Training entry points for the Nygaard code comment classifiers.

This module trains two families of models per language:

- CatBoost classifiers over precomputed embeddings (with Optuna tuning)
- SetFit (Sentence-Transformer) models fine-tuned with lightweight training

Artifacts are saved under `models/` and relevant parameters and metrics are
logged to MLflow.
"""

import argparse
import json
import logging
import time
from typing import Tuple

from catboost import CatBoostClassifier
import dagshub
from datasets import load_dataset
import joblib
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import optuna
import optuna.logging
from setfit import SetFitModel, Trainer, TrainingArguments
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.multioutput import MultiOutputClassifier
import torch

from nygaardcodecommentclassification import config

logger = logging.getLogger(__name__)
torch.manual_seed(config.SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(config.SEED)


def _load_features_and_labels_catboost(
    split: str, feature_type: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Load precomputed features and labels for a CatBoost experiment.

    Args:
        split: Dataset split identifier (e.g., ``"python_train"``).
        feature_type: Feature variant to load

    Returns:
        Tuple ``(X, y)`` of NumPy arrays containing features and multi-label targets.

    Raises:
        FileNotFoundError: If the expected feature or label files are missing.
    """
    emb_path = config.PROCESSED_DATA_DIR / f"embeddings_{split}.npy"
    labels_path = config.PROCESSED_DATA_DIR / f"labels_{split}.npy"
    X = np.load(emb_path) if feature_type == "embeddings" and emb_path.exists() else None
    if X is None:
        raise FileNotFoundError(
            f"No features found for split {split} and feature_type {feature_type}"
        )
    y = np.load(labels_path) if labels_path.exists() else None
    if y is None:
        raise FileNotFoundError(f"Labels not found: {labels_path}")
    return X, y


def train_catboost(lang: str, feature_type: str) -> None:
    """Train a CatBoost classifier with Optuna tuning.

    Args:
        lang: Programming language key matching the processed dataset.
        feature_type: Feature family to use (e.g., ``"embeddings"``).

    Returns:
        None. Saves the trained model to ``models/{lang}/{feature_type}/catboost.pkl``
        and logs parameters/metrics to MLflow.
    """
    logger.info(f"=== TRAIN: {lang} - {feature_type} ===")
    train_split = f"{lang}_train"
    X_train, y_train = _load_features_and_labels_catboost(train_split, feature_type)

    logger.info(f"Running Optuna for {lang} - CatBoost - {feature_type}")

    def cb_objective(trial):
        """Return cross-validated macro F1 for a sampled CatBoost configuration."""
        params = {
            "iterations": trial.suggest_int("iterations", 100, 200),
            "learning_rate": trial.suggest_float("learning_rate", 1e-2, 0.5, log=True),
        }
        clf = MultiOutputClassifier(
            CatBoostClassifier(
                **params,
                verbose=0,
                random_state=config.SEED,
                allow_writing_files=False,
                task_type="GPU" if torch.cuda.is_available() else "CPU",
            )
        )
        scorer = make_scorer(f1_score, average="macro", zero_division=0)
        scores = cross_val_score(
            clf,
            X_train,
            y_train,
            cv=KFold(n_splits=config.OPTUNA_CROSS_VALIDATION_FOLDS),
            scoring=scorer,
            verbose=0,
            n_jobs=1,
        )
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=config.SEED)
    # Use a MedianPruner to stop unpromising trials early and reduce total runtime
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0, interval_steps=1)

    study_name = f"nygaard_optuna_{lang}_{feature_type}"
    study_cb = optuna.create_study(
        study_name=study_name, direction="maximize", sampler=sampler, pruner=pruner
    )
    study_cb.optimize(cb_objective, n_trials=config.OPTUNA_TRIALS)
    best_cb_params = study_cb.best_params

    logger.info(f"Best CatBoost params for {lang} ({feature_type}): {best_cb_params}")

    cb_params = best_cb_params
    cb = MultiOutputClassifier(
        CatBoostClassifier(
            **cb_params,
            verbose=0,
            random_state=config.SEED,
            allow_writing_files=False,
            task_type="GPU" if torch.cuda.is_available() else "CPU",
        )
    )

    experiment_name = f"nygaard_training_{lang}_{feature_type}_catboost"
    client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        client.create_experiment(experiment_name)
    else:
        if exp.lifecycle_stage == "deleted":
            try:
                client.restore_experiment(exp.experiment_id)
            except Exception:
                experiment_name = experiment_name + f"_{int(time.time())}"
                client.create_experiment(experiment_name)
    mlflow.set_experiment(experiment_name)

    run_name = f"{lang}-CatBoost-{feature_type}"
    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("language", lang)
        mlflow.log_param("feature_type", feature_type)
        mlflow.log_param("model_type", "catboost")
        mlflow.log_param("iterations", cb_params["iterations"])
        mlflow.log_param("learning_rate", cb_params["learning_rate"])
        try:
            search_space = {
                "iterations": {"type": "int", "low": 100, "high": 200},
                "learning_rate": {"type": "float", "low": 1e-2, "high": 0.5, "log": True},
            }
            mlflow.log_param("optuna_search_space", json.dumps(search_space))
            mlflow.log_param("config.optuna_trials", config.OPTUNA_TRIALS)
            mlflow.log_param("optuna_cv_folds", config.OPTUNA_CROSS_VALIDATION_FOLDS)
        except Exception:
            logger.debug("Could not log Optuna search space to MLflow")
        try:
            train_dataset = mlflow.data.from_numpy(X_train, name=f"{lang}_train_{feature_type}")
            mlflow.log_input(train_dataset, context="training")
            logger.info(f"Training dataset logged for {lang} ({feature_type})")
        except Exception as e:
            logger.warning(f"Error logging training dataset: {e}")

        cb.fit(X_train, y_train)
        try:
            mlflow.sklearn.log_model(
                cb,
                f"model_{lang}_{feature_type}_catboost",
            )
            logger.info(f"CatBoost model for {lang} ({feature_type}) logged to MLflow")
        except Exception as e:
            logger.warning(f"Error logging model: {e}")
        out_dir = config.MODELS_DIR / lang / feature_type
        out_dir.mkdir(parents=True, exist_ok=True)
        cb_path = out_dir / "catboost.pkl"
        joblib.dump(cb, cb_path)
        logger.info(f"CatBoost for {lang} ({feature_type}) saved to {cb_path}")


def train_sentence_transformer(
    lang: str, model_name: str, model_path_hf: str, input_dir: str = "raw"
) -> None:
    """Fine-tune a SetFit sentence transformer for the provided language.

    Args:
        lang: Language key matching the Hugging Face parquet dataset.
        model_name: Local alias used for saving/registration.
        model_path_hf: Fully qualified HF identifier of the base model.
        input_dir: Input directory alias: ``"raw"`` or ``"clean"``.

    Returns:
        None. Saves the fine-tuned model under
        ``models/{lang}/sentence_transformers/{model_name}/model.pkl`` and
        logs training metadata to MLflow.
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

    logger.info(f"=== TRAIN: {lang} - SentenceTransformer ({model_name}) ===")
    train_dataset = load_dataset(
        "parquet",
        data_files={f"{lang}_train": str(data_dir / f"{lang}_train-{file_suffix}.parquet")},
    )

    train_texts = train_dataset[f"{lang}_train"]["combo"]
    train_labels = train_dataset[f"{lang}_train"]["labels"]

    train_texts_split, val_texts, train_labels_split, val_labels = train_test_split(
        train_texts, train_labels, test_size=0.9, random_state=config.SEED
    )
    logger.info(f"Train/Val split for {lang}: {len(train_texts_split)} / {len(val_texts)}")
    experiment_name = f"nygaard_training_{lang}_sentence_transformer_{model_name}"
    try:
        mlflow.create_experiment(experiment_name)
    except Exception:
        pass
    mlflow.set_experiment(experiment_name)

    try:
        st_model = SetFitModel.from_pretrained(model_path_hf, multi_target_strategy="multi-output")
        logger.info(f"Loaded Sentence Transformer model: {model_path_hf}")
    except Exception as e:
        logger.error(f"Could not load Sentence Transformer model {model_path_hf}: {e}")
        return

    with mlflow.start_run(run_name=f"{lang}-ST-{model_name}"):
        # Log parameters
        mlflow.log_param("language", lang)
        mlflow.log_param("feature_type", "sentence_transformer")
        mlflow.log_param("model_type", "sentence_transformer")
        mlflow.log_param("base_model", model_path_hf)
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("loss_function", "CosineSimilarityLoss")
        mlflow.log_param("train_samples", len(train_texts_split))
        mlflow.log_param("val_samples", len(val_texts))

        try:
            training_args = TrainingArguments(
                num_epochs=1,
                batch_size=4,
                num_iterations=1,
                output_dir=str(config.MODELS_DIR / lang / "sentence_transformers" / model_name),
                save_strategy="no",
                report_to="mlflow",
                seed=config.SEED,
            )
            train_dict = {
                "text": list(train_texts_split),
                "label": [
                    list(label) if isinstance(label, (list, np.ndarray)) else label
                    for label in train_labels_split
                ],
            }
            val_dict = {
                "text": list(val_texts),
                "label": [
                    list(label) if isinstance(label, (list, np.ndarray)) else label
                    for label in val_labels
                ],
            }

            from datasets import Dataset

            train_hf_dataset = Dataset.from_dict(train_dict)
            val_hf_dataset = Dataset.from_dict(val_dict)
            trainer = Trainer(
                model=st_model,
                args=training_args,
                train_dataset=train_hf_dataset,
                eval_dataset=val_hf_dataset,
                column_mapping={"text": "text", "label": "label"},
            )

            logger.info(f"Training {model_name} for {lang}...")
            logger.info(
                f"Dataset size - Train: {len(train_hf_dataset)}, Val: {len(val_hf_dataset)}"
            )
            trainer.train()
            try:
                mlflow.sklearn.log_model(
                    st_model,
                    f"model_{lang}_{model_name}",
                    registered_model_name=f"{lang}_sentence_transformer_{model_name}_classifier",
                )
                logger.info(f"Model {model_name} for {lang} registered in MLflow")
            except Exception as e:
                logger.warning(f"Error logging model to MLflow: {e}")

            # Save model to disk
            logger.info(f"Saving {model_name} model for {lang}...")
            out_dir = config.MODELS_DIR / lang / "sentence_transformers" / model_name
            out_dir.mkdir(parents=True, exist_ok=True)
            st_model_path = out_dir / "model.pkl"
            joblib.dump(st_model, st_model_path)
            logger.info(f"Model saved to {st_model_path}")

        except Exception as e:
            logger.error(f"Error training SentenceTransformer {model_name} for {lang}: {e}")
            import traceback

            traceback.print_exc()


def main(input_dir: str = "raw") -> None:
    """Orchestrate CatBoost and SetFit training runs with MLflow logging.

    Args:
        input_dir: Input directory alias: ``"raw"`` (default) or ``"clean"``.

    Returns:
        None. Produces trained model artifacts under `models/`.
    """
    dagshub.init(repo_owner="se4ai2526-uniba", repo_name="Nygaard", mlflow=True)
    for lang in config.LANGUAGES:
        for feature_type in config.FEATURE_TYPES:
            train_catboost(lang, feature_type)
        for model_name, model_path_hf in config.SENTENCE_TRANSFORMER_MODELS.items():
            train_sentence_transformer(lang, model_name, model_path_hf, input_dir=input_dir)


if __name__ == "__main__":
    log_fmt = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    logging.basicConfig(level=logging.INFO, format=log_fmt)
    print("GPU available:", torch.cuda.is_available())

    parser = argparse.ArgumentParser(description="Train CatBoost and SetFit models.")
    parser.add_argument(
        "--input-dir",
        type=str,
        choices=["raw", "clean"],
        default="raw",
        help="Input directory: 'raw' for raw data (default) or 'clean' for cleaned data.",
    )
    args = parser.parse_args()

    main(input_dir=args.input_dir)
