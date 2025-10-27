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



def _load_features_and_labels_catboost(split: str, feature_type: str):
    """Load pre-computed features and labels for a CatBoost experiment.

    Args:
        split: Dataset split identifier, e.g. ``"python_train"``.
        feature_type: Feature variant to load, ``"embeddings"``.

    Returns:
        Tuple of NumPy arrays ``(X, y)`` containing features and multi-label targets.

    Raises:
        FileNotFoundError: If the expected feature or label files are missing.
    """
    emb_path = PROCESSED_DATA_DIR / f"embeddings_{split}.npy"
    labels_path = PROCESSED_DATA_DIR / f"labels_{split}.npy"
    X = np.load(emb_path) if feature_type == "embeddings" and emb_path.exists() else None
    if X is None:
        raise FileNotFoundError(
            f"No features found for split {split} and feature_type {feature_type}"
        )
    y = np.load(labels_path) if labels_path.exists() else None
    if y is None:
        raise FileNotFoundError(f"Labels not found: {labels_path}")
    return X, y


def train_catboost(lang: str, feature_type: str):
    """Train a CatBoost classifier with Optuna tuning for a language/feature pair.

    Args:
        lang: Programming language key matching the pre-processed dataset.
        feature_type: Feature family to use ( ``"embeddings"``).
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
                random_state=SEED,
                allow_writing_files=False,
                task_type="GPU" if torch.cuda.is_available() else "CPU",
            )
        )
        scorer = make_scorer(f1_score, average="macro", zero_division=0)
        scores = cross_val_score(
            clf,
            X_train,
            y_train,
            cv=KFold(n_splits=OPTUNA_CROSS_VALIDATION_FOLDS),
            scoring=scorer,
            verbose=0,
            n_jobs=-1
        )
        return float(np.mean(scores))


    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=SEED)
    # Use a MedianPruner to stop unpromising trials early and reduce total runtime
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0, interval_steps=1)
    study_name = f"nygaard_optuna_{lang}_{feature_type}"
    study_cb = optuna.create_study(study_name=study_name, direction="maximize", sampler=sampler, pruner=pruner)
    study_cb.optimize(cb_objective, n_trials=OPTUNA_TRIALS)
    best_cb_params = study_cb.best_params
    logger.info(f"Best CatBoost params for {lang} ({feature_type}): {best_cb_params}")
    cb_params = best_cb_params
    cb=MultiOutputClassifier(
        CatBoostClassifier(**cb_params, verbose=0, random_state=SEED,allow_writing_files=False, task_type="GPU" if torch.cuda.is_available() else "CPU",)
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
            mlflow.log_param("optuna_trials", OPTUNA_TRIALS)
            mlflow.log_param("optuna_cv_folds", OPTUNA_CROSS_VALIDATION_FOLDS)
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
        out_dir = MODELS_DIR / lang / feature_type
        out_dir.mkdir(parents=True, exist_ok=True)
        cb_path = out_dir / "catboost.pkl"
        joblib.dump(cb, cb_path)
        mlflow.log_param("saved_model_path", str(cb_path))
        logger.info(
            f"CatBoost for {lang} ({feature_type}) saved to {cb_path}"
        )

def train_sentence_transformer(lang: str, model_name: str, model_path_hf: str):
    """Fine-tune a SetFit sentence transformer for the provided language.
    Args:
        lang: Language key matching the Hugging Face parquet dataset.
        model_name: Local alias for the Hugging Face SetFit checkpoint.
        model_path_hf: Fully qualified identifier to load from Hugging Face Hub.
    """
    logger.info(f"=== TRAIN: {lang} - SentenceTransformer ({model_name}) ===")
    train_dataset = load_dataset("parquet", data_files={
            f"{lang}_train": str(RAW_DATA_DIR / f"{lang}_train-00000-of-00001.parquet")
        })

    train_texts = train_dataset[f'{lang}_train']['combo']
    train_labels = train_dataset[f'{lang}_train']['labels']
    train_texts_split, val_texts, train_labels_split, val_labels = train_test_split(
        train_texts, 
        train_labels, 
        test_size=0.3, 
        random_state=SEED
    )
    logger.info(f"Train/Val split for {lang}: {len(train_texts_split)} / {len(val_texts)}")
    experiment_name = f"nygaard_training_{lang}_sentence_transformer_{model_name}"
    try:
        mlflow.create_experiment(experiment_name)
    except Exception:
        pass
    mlflow.set_experiment(experiment_name)
    
    try:
        st_model = SetFitModel.from_pretrained(
            model_path_hf,
            multi_target_strategy="multi-output" 
        )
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
                num_epochs=3,
                batch_size=8,
                num_iterations=5,
                output_dir=str(MODELS_DIR / lang / "sentence_transformers" / model_name),
                save_strategy="no",
                report_to="mlflow",
                seed=SEED,
            )
            train_dict = {
                "text": list(train_texts_split),
                "label": [list(label) if isinstance(label, (list, np.ndarray)) else label for label in train_labels_split]
            }
            val_dict = {
                "text": list(val_texts),
                "label": [list(label) if isinstance(label, (list, np.ndarray)) else label for label in val_labels]
            }
            
            from datasets import Dataset
            train_hf_dataset = Dataset.from_dict(train_dict)
            val_hf_dataset = Dataset.from_dict(val_dict)
            trainer = Trainer(
                model=st_model,
                args=training_args,
                train_dataset=train_hf_dataset,
                eval_dataset=val_hf_dataset,
                column_mapping={"text": "text", "label": "label"}
            )
            
            logger.info(f"Training {model_name} for {lang}...")
            logger.info(f"Dataset size - Train: {len(train_hf_dataset)}, Val: {len(val_hf_dataset)}")
            trainer.train()
            try:
                mlflow.sklearn.log_model(
                    st_model,
                    f"model_{lang}_{model_name}",
                    registered_model_name=f"{lang}_sentence_transformer_{model_name}_classifier"
                )
                logger.info(f"Model {model_name} for {lang} registered in MLflow")
            except Exception as e:
                logger.warning(f"Error logging model to MLflow: {e}")
            
            # Save model to disk
            logger.info(f"Saving {model_name} model for {lang}...")
            out_dir = MODELS_DIR / lang / "sentence_transformers" / model_name
            out_dir.mkdir(parents=True, exist_ok=True)
            st_model_path = out_dir / "model.pkl"
            joblib.dump(st_model, st_model_path)
            logger.info(f"Model saved to {st_model_path}")
            mlflow.log_param("saved_model_path", str(st_model_path))
            
        except Exception as e:
            logger.error(f"Error training SentenceTransformer {model_name} for {lang}: {e}")
            import traceback
            traceback.print_exc()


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
