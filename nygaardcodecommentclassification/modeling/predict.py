"""Model evaluation pipeline with MLflow logging.

This module discovers trained models on disk, runs evaluation on the test
splits for each supported language, computes metrics (precision/recall/F1 per
label and language), profiles runtime and FLOPs, and logs everything to MLflow.
"""

import argparse
import logging
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import dagshub
from datasets import load_dataset
import joblib
import mlflow
import numpy as np
from setfit import SetFitModel
import torch

from nygaardcodecommentclassification import config
from nygaardcodecommentclassification.dataset import (
    clean_combo_whitespace_single,
    remove_java_extension_single,
)

random.seed(config.SEED)
torch.manual_seed(config.SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(config.SEED)

logger = logging.getLogger(__name__)


def discover_models() -> List[Dict[str, Any]]:
    """Discover trained models on disk.

    Returns:
        A list of dictionaries describing discovered models. Each item includes
        keys like ``type`` (``"catboost"`` or ``"sentence_transformer"``),
        ``lang``, ``feature_type`` or ``model_name``, and ``path`` to the model.
    """
    models = []
    if config.MODELS_DIR.exists():
        for lang_dir in config.MODELS_DIR.iterdir():
            lang = lang_dir.name
            # Look for CatBoost models in feature_type subdirectories
            for feature_dir in lang_dir.iterdir():
                if feature_dir.is_dir() and feature_dir.name in config.FEATURE_TYPES:
                    cb_path = feature_dir / "catboost.pkl"
                    if cb_path.exists():
                        models.append(
                            {
                                "type": "catboost",
                                "lang": lang,
                                "feature_type": feature_dir.name,
                                "path": cb_path,
                            }
                        )

            # Look for Sentence Transformer models (including SetFit variants)
            st_dir = lang_dir / "sentence_transformers"
            if st_dir.exists():
                for model_name in config.SENTENCE_TRANSFORMER_MODELS.keys():
                    model_dir = st_dir / model_name
                    if model_dir.exists():
                        st_model_path = model_dir / "model.pkl"
                        if st_model_path.exists():
                            models.append(
                                {
                                    "type": "sentence_transformer",
                                    "lang": lang,
                                    "feature_type": "sentence_transformer",
                                    "model_name": model_name,
                                    "path": st_model_path,
                                }
                            )
    return models


def retrieve_model_info(
    models: List[Dict[str, Any]],
) -> Dict[Tuple[str, str], Dict[str, Optional[Dict[str, Any]]]]:
    """Group discovered models by type and feature configuration.

    Args:
        models: List of model info dictionaries as returned by `discover_models`.

    Returns:
        A dict keyed by tuples describing the model family, mapping to a
        per-language dict: ``{("catboost", "embeddings"): {"java": {...}, ...}}``.
    """
    models_dict = {}
    for model_info in models:
        # Build a unique key for the model
        if model_info["type"] == "sentence_transformer":
            model_key = (model_info["type"], model_info.get("model_name", "unknown"))
        else:
            model_key = (model_info["type"], model_info["feature_type"])

        if model_key not in models_dict:
            models_dict[model_key] = {"java": None, "python": None, "pharo": None}

        # Assign the model to the corresponding language
        models_dict[model_key][model_info["lang"]] = model_info
    return models_dict


def score_submission(avg_f1: float, avg_runtime: float, avg_flops: float) -> float:
    """Compute the competition score from F1, runtime, and FLOPs.

    Args:
        avg_f1: Mean F1 score across languages.
        avg_runtime: Average runtime in seconds.
        avg_flops: Average GFLOPs.

    Returns:
        A float representing the final score.
    """
    max_avg_runtime = 5.0
    max_avg_flops = 5000.0  # Max GFLOPs

    runtime_score = max((max_avg_runtime - avg_runtime) / max_avg_runtime, 0)
    flops_score = max((max_avg_flops - avg_flops) / max_avg_flops, 0)

    final_score = (0.6 * avg_f1) + (0.2 * runtime_score) + (0.2 * flops_score)
    return final_score


def compute_model_scores(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lan: str,
) -> Tuple[List[Dict[str, Any]], float]:
    """Calculate precision, recall, and F1 per label for a language.

    Args:
        y_true: Ground-truth binary label matrix (shape: ``n_labels x n_samples``).
        y_pred: Predicted binary label matrix (shape: ``n_labels x n_samples``).
        lan: Language identifier (e.g., ``"python"``).

    Returns:
        A tuple ``(category_scores, mean_f1)`` where ``category_scores`` is a
        list of dicts with per-label metrics and ``mean_f1`` is the macro F1
        averaged over labels.
    """
    category_scores = []
    f1_scores = []

    for i in range(len(y_pred)):
        tp = sum([true == pred == 1 for (true, pred) in zip(y_true[i], y_pred[i])])
        fp = sum([true == 0 and pred == 1 for (true, pred) in zip(y_true[i], y_pred[i])])
        fn = sum([true == 1 and pred == 0 for (true, pred) in zip(y_true[i], y_pred[i])])

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0

        f1_scores.append(f1)
        category_scores.append(
            {
                "lan": lan,
                "cat": config.LABELS[lan][i],
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    return category_scores, np.mean(f1_scores)


def profiler_prediction(
    model: Any,
    data: Any,
    feature_type: str,
    lang: str,
    iterations: int = 10,
    embedder: Optional[SetFitModel] = None,
    vectorizer: Optional[Any] = None,
) -> Tuple[np.ndarray, float, float]:
    """Profile prediction runtime and FLOPs for a model/feature setup.

    Applies preprocessing (whitespace cleaning, Java extension removal) to each
    row during the timed loop to simulate real inference conditions.

    Args:
        model: The trained model or callable used for prediction.
        data: Input texts or features for prediction (raw, unprocessed).
        feature_type: Feature family (e.g., ``"embeddings"`` or ``"sentence_transformer"``).
        lang: Language key (e.g., ``"java"``).
        iterations: Number of warm/repeat iterations to profile.
        embedder: Optional encoder used when ``feature_type == "embeddings"``.
        vectorizer: Reserved for alternative feature types (unused here).

    Returns:
        Tuple ``(y_pred, runtime, gflops)`` with predictions, total runtime (s),
        and profiled GFLOPs across all iterations.
    """
    with torch.profiler.profile(with_flops=True) as p:
        begin = time.time()
        for _ in range(iterations):
            # Apply preprocessing to each row
            cleaned_data = []
            for item in data:
                item = clean_combo_whitespace_single(item)
                if lang == "java":
                    item = remove_java_extension_single(item)
                cleaned_data.append(item)

            if feature_type == "embeddings":
                if embedder is None:
                    raise ValueError("Embedder is required for embeddings feature type")
                prepared_data = embedder.encode(cleaned_data, show_progress_bar=False)
            else:
                prepared_data = cleaned_data

            if feature_type in config.FEATURE_TYPES:
                y_pred = model.predict(prepared_data)
                y_pred = y_pred.T if y_pred.ndim > 1 else y_pred
            else:
                y_pred = model(prepared_data)
                y_pred = np.asarray(y_pred).T
        runtime = time.time() - begin
    gflops = sum(k.flops for k in p.key_averages()) / 1e9
    return y_pred, runtime, gflops


def run_model_by_lang(
    model_info: Dict[str, Any],
    model_path: Any,
    lang: str,
    feature_type: str,
    embedding_model: str,
    model_type: str,
    input_dir: str = "raw",
) -> Tuple[float, List[Dict[str, Any]], float, float]:
    """Run inference, compute metrics, and profile a single language model.

    Args:
        model_info: Dictionary describing the model (from discovery phase).
        model_path: Path to the serialized model on disk.
        lang: Language key (``"java"``, ``"python"``, or ``"pharo"``).
        feature_type: Feature family (e.g., ``"embeddings"`` or ``"sentence_transformer"``).
        embedding_model: Path to the embedding model (for CatBoost with embeddings).
        model_type: Model family (``"catboost"`` or ``"sentence_transformer"``).
        input_dir: Input directory alias (``"raw"`` or ``"clean"``).

    Returns:
        Tuple ``(gflops, category_scores, f1_mean, runtime)``. Returns ``None``
        for all fields if a blocking error occurs.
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

    logger.info(f"Evaluating model: {lang} - {feature_type} - {model_type}")
    logger.info(f"Using input directory: {data_dir}")

    # Load test labels directly from parquet to ensure alignment with test data
    test_parquet_path = data_dir / f"{lang}_test-{file_suffix}.parquet"
    if not test_parquet_path.exists():
        logger.error(f"Test parquet not found: {test_parquet_path}")
        return None

    import pandas as pd

    df_test = pd.read_parquet(test_parquet_path)
    y_true = np.vstack(df_test["labels"].values).T
    logger.info(f"Loaded {y_true.shape[1]} test samples for {lang}")

    if model_type == "catboost":
        if embedding_model is None:
            logger.error("Embedding model path must be provided for CatBoost models.")
            return None
        model = joblib.load(model_path)
        try:
            if hasattr(model, "estimators_") and len(model.estimators_) > 0:
                first_estimator = model.estimators_[0]
                if hasattr(first_estimator, "get_all_params"):
                    params = first_estimator.get_all_params()
                    catboost_params = [
                        "iterations",
                        "learning_rate",
                        "depth",
                        "l2_leaf_reg",
                        "random_seed",
                    ]
                    for param_name in catboost_params:
                        if param_name in params:
                            mlflow.log_param(f"{lang}_{param_name}", params[param_name])
                    logger.info(f"CatBoost hyperparameters for {lang} logged to MLflow")
            mlflow.log_param(
                f"{lang}_n_estimators",
                len(model.estimators_) if hasattr(model, "estimators_") else 1,
            )
        except Exception as e:
            logger.warning(f"Failed to extract CatBoost hyperparameters for {lang}: {e}")

        # Log the model to MLflow
        try:
            mlflow.sklearn.log_model(
                model,
                artifact_path=f"model_{lang}",
                registered_model_name=f"{lang}_{feature_type}_catboost_classifier",
            )
            logger.info(f"CatBoost model for {lang} ({feature_type}) logged to MLflow")
        except Exception as e:
            logger.warning(f"Failed to log CatBoost model for {lang}: {e}")

        vectorizer = None
        embedder = None
        data_input = None
        if feature_type == "embeddings":
            embedder_name = embedding_model.format(lang=lang)
            # Check if it's a local .pkl file or a HuggingFace model
            if model_path.exists() and embedder_name.endswith(".pkl"):
                logger.info(f"Loading local model from: {embedding_model}")
                try:
                    embedder = joblib.load(embedding_model)
                except Exception as e:
                    logger.error(f"Failed to load embedding model from {embedding_model}: {e}")
                    return None
            else:
                logger.info(f"Loading model from HuggingFace: {embedder_name}")
                embedder = SetFitModel.from_pretrained(embedder_name)

            ds = load_dataset(
                "parquet",
                data_files={f"{lang}_test": str(data_dir / f"{lang}_test-{file_suffix}.parquet")},
            )
            data_input = ds[f"{lang}_test"][:]["combo"]
        else:
            logger.error(f"Unknown feature type: {feature_type}")
            return

        y_pred, runtime, gflops = profiler_prediction(
            model,
            data_input,
            feature_type,
            lang=lang,
            embedder=embedder,
            vectorizer=vectorizer,
        )

        category_scores, f1_mean = compute_model_scores(y_true, y_pred, lang)

        logger.info(
            f"CatBoost {lang} ({feature_type}): F1={f1_mean:.4f}, Time={runtime:.4f}s, FLOPs={gflops:.2f}"
        )

    elif model_type == "sentence_transformer":
        model = joblib.load(model_path)
        model_name = model_info.get("model_name", "unknown")
        try:
            mlflow.log_param(f"{lang}_st_model_name", model_name)
            mlflow.log_param(f"{lang}_model_path", str(model_path))
            if hasattr(model, "model_body"):
                if hasattr(model.model_body, "model_card_data"):
                    mlflow.log_param(
                        f"{lang}_base_model", model.model_body.model_card_data.base_model
                    )
                if hasattr(model.model_body, "get_sentence_embedding_dimension"):
                    embedding_dim = model.model_body.get_sentence_embedding_dimension()
                    mlflow.log_param(f"{lang}_embedding_dim", embedding_dim)

            if hasattr(model, "multi_target_strategy"):
                mlflow.log_param(f"{lang}_multi_target_strategy", model.multi_target_strategy)

            logger.info(f"SentenceTransformer hyperparameters for {lang} logged to MLflow")
        except Exception as e:
            logger.warning(
                f"Failed to extract SentenceTransformer hyperparameters for {lang}: {e}"
            )
        mlflow.sklearn.log_model(
            model,
            artifact_path=f"model_{lang}",
            registered_model_name=f"{lang}_sentence_transformer_{model_name}_classifier",
        )
        logger.info(f"SentenceTransformer model {model_name} for {lang} logged to MLflow")
        ds = load_dataset(
            "parquet",
            data_files={f"{lang}_test": str(data_dir / f"{lang}_test-{file_suffix}.parquet")},
        )
        logger.info(f"Dataset loaded for {lang}")
        dataset_source = mlflow.data.from_huggingface(
            ds[f"{lang}_test"], name=f"{lang}_test_combo_st"
        )
        mlflow.log_input(dataset_source, context="test")  #

        y_pred, runtime, gflops = profiler_prediction(
            model,
            ds[f"{lang}_test"][:]["combo"],
            feature_type="sentence_transformer",
            lang=lang,
            iterations=10,
        )
        category_scores, f1_mean = compute_model_scores(y_true, y_pred, lang)

        logger.info(
            f"SentenceTransformer {model_name} {lang}: F1={f1_mean:.4f}, Time={runtime:.4f}s, FLOPs={gflops:.2f}"
        )

    return gflops, category_scores, f1_mean, runtime


def main(input_dir: str = "raw", embedding_model: str = None) -> None:
    """Evaluate trained models and log metrics/artifacts to MLflow.

    Args:
        input_dir: Input directory alias: ``"raw"`` (default) or ``"clean"``.
        embedding_model: Path to the embedding model for CatBoost with embeddings.

    Returns:
        None. Logs metrics to MLflow and prints summary statistics.
    """
    dagshub.init(repo_owner="se4ai2526-uniba", repo_name="Nygaard", mlflow=True)
    logger.info("Start Prediction Stage...")
    logger.info(f"Using input directory: {input_dir}")

    modelsList = discover_models()

    if len(modelsList) == 0:
        logger.warning("No models found in models/ directory")
        return

    for m in modelsList:
        logger.info(
            f"Found model: {m['lang']} - {m['type']} - {m.get('feature_type', m.get('model_name', 'N/A'))}"
        )

    models = retrieve_model_info(modelsList)

    # Create or use a single experiment for all evaluations
    experiment_name = "evaluating"
    logger.info(f"=== Setting up experiment: {experiment_name} ===")
    try:
        experiment_id = mlflow.create_experiment(experiment_name)
        logger.info(f"Created new experiment: {experiment_name} with ID {experiment_id}")
    except Exception as e:
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment:
            experiment_id = experiment.experiment_id
            logger.info(f"Using existing experiment: {experiment_name} with ID {experiment_id}")
        else:
            logger.error(f"Failed to retrieve experiment {experiment_name}: {e}")
            return
    mlflow.set_experiment(experiment_name)

    for model_key, languages_dict in models.items():
        model_type, feature_type = model_key
        model_group = [m for m in languages_dict.values() if m is not None]
        run_name = f"{model_type}_{feature_type}"
        logger.info(f"=== Evaluation started: {run_name} ===")

        language_metrics = {
            "java": {"f1": 0.0, "time": 0.0, "flops": 0.0},
            "python": {"f1": 0.0, "time": 0.0, "flops": 0.0},
            "pharo": {"f1": 0.0, "time": 0.0, "flops": 0.0},
        }

        with mlflow.start_run(run_name=run_name):
            mlflow.set_tag("model", model_type)
            mlflow.set_tag("dataset", feature_type)
            mlflow.log_param("model_type", model_type)
            mlflow.log_param("feature_type", feature_type)
            mlflow.log_param("num_models", len(model_group))
            mlflow.log_param(
                "languages",
                ",".join([lang for lang in config.LANGUAGES if languages_dict[lang] is not None]),
            )

            total_flops = 0.0
            total_time = 0.0
            scores = []
            for lang in config.LANGUAGES:
                model_info = languages_dict[lang]
                if model_info is None:
                    logger.warning(f"No model found for {lang}, skipping.")
                    continue
                model_path = model_info["path"]
                gflops, category_scores, f1_mean, runtime = run_model_by_lang(
                    model_info,
                    model_path,
                    lang,
                    feature_type,
                    embedding_model=embedding_model.format(lang=lang),
                    model_type=model_type,
                    input_dir=input_dir,
                )
                if gflops is None or category_scores is None or f1_mean is None or runtime is None:
                    logger.warning(
                        f"Skipping metrics aggregation for {lang} due to previous errors."
                    )
                    continue
                total_flops += gflops
                total_time += runtime
                scores.extend(category_scores)

                language_metrics[lang]["f1"] = f1_mean
                language_metrics[lang]["time"] = runtime
                language_metrics[lang]["flops"] = gflops

            mlflow_metrics = {}
            for lang in config.LANGUAGES:
                mlflow_metrics[f"{lang}_precision"] = np.mean(
                    [score["precision"] for score in scores if score["lan"] == lang]
                )
                mlflow_metrics[f"{lang}_recall"] = np.mean(
                    [score["recall"] for score in scores if score["lan"] == lang]
                )
                mlflow_metrics[f"{lang}_f1"] = language_metrics[lang]["f1"]
                mlflow_metrics[f"{lang}_time"] = language_metrics[lang]["time"]
                mlflow_metrics[f"{lang}_flops"] = language_metrics[lang]["flops"]

            # Calculate and log the averages
            f1_values = [language_metrics[lang]["f1"] for lang in config.LANGUAGES]
            time_values = [language_metrics[lang]["time"] for lang in config.LANGUAGES]
            flops_values = [language_metrics[lang]["flops"] for lang in config.LANGUAGES]

            f1_mean = np.mean(f1_values)
            time_mean = np.mean(time_values)
            flops_mean = np.mean(flops_values)

            mlflow_metrics["f1_mean"] = f1_mean
            mlflow_metrics["time_mean"] = time_mean
            mlflow_metrics["flops_mean"] = flops_mean

            print("Compute in GFLOPs (overall):", total_flops / 10)
            print("Avg runtime in seconds (overall):", total_time / 10)

            avg_f1 = f1_mean
            avg_runtime = total_time / 10
            avg_flops = total_flops / 10
            final_score = score_submission(avg_f1, avg_runtime, avg_flops)
            mlflow_metrics["final_score"] = final_score
            # Log all 13 metrics to MLflow
            logger.info(f"Logging {len(mlflow_metrics)} metrics to MLflow for {run_name}")
            mlflow.log_metrics(mlflow_metrics)

            # Convert category_scores list to dict[str, float] for MLflow
            category_metrics = {}
            for score in scores:
                metric_key = f"{score['lan']}_{score['cat']}_precision"
                category_metrics[metric_key] = float(score["precision"])

                metric_key = f"{score['lan']}_{score['cat']}_recall"
                category_metrics[metric_key] = float(score["recall"])

                metric_key = f"{score['lan']}_{score['cat']}_f1"
                category_metrics[metric_key] = float(score["f1"])

            mlflow.log_metrics(category_metrics)

        logger.info(f"=== Evaluation finished: {run_name} ===")


if __name__ == "__main__":
    log_fmt = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    logging.basicConfig(level=logging.INFO, format=log_fmt)

    parser = argparse.ArgumentParser(
        description="Evaluate trained models and log metrics to MLflow."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        choices=["raw", "clean"],
        default="raw",
        help="Input directory: 'raw' for raw data (default) or 'clean' for cleaned data.",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="models/{lang}/sentence_transformers/paraphrase-MiniLM-L6-v2/model.pkl",
        help="Path to the embedding model for CatBoost with embeddings.",
    )
    args = parser.parse_args()

    main(input_dir=args.input_dir, embedding_model=args.embedding_model)
