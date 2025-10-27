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



def discover_models():
    """Discover trained models on disk grouped by language and feature type."""
    models=[]
    if MODELS_DIR.exists():
        for lang_dir in MODELS_DIR.iterdir():
            lang = lang_dir.name
            if "tfidf_vectorizers" == lang:
                continue
            # Look for CatBoost models in feature_type subdirectories
            for feature_dir in lang_dir.iterdir():
                if feature_dir.is_dir() and feature_dir.name in FEATURE_TYPES:
                    cb_path = feature_dir / "catboost.pkl"
                    if cb_path.exists():
                        models.append({
                            "type": "catboost",
                            "lang": lang,
                                "feature_type": feature_dir.name,
                                "path": cb_path
                            })
                
            # Look for Sentence Transformer models (including SetFit variants)
            st_dir = lang_dir / "sentence_transformers"
            if st_dir.exists():
                for model_name in SENTENCE_TRANSFORMER_MODELS.keys():
                    model_dir = st_dir / model_name
                    if model_dir.exists():
                        st_model_path = model_dir / "model.pkl"
                        if st_model_path.exists():
                            models.append({
                                "type": "sentence_transformer",
                                    "lang": lang,
                                    "feature_type": "sentence_transformer",
                                    "model_name": model_name,
                                    "path": st_model_path
                                })
    return models

def retrieve_model_info(models):            
    """Group discovered models by their type and feature configuration."""
    models_dict = {}
    for model_info in models:
        # Build a unique key for the model
        if model_info["type"] == "sentence_transformer":
            model_key = (model_info["type"], model_info.get("model_name", "unknown"))
        else:
            model_key = (model_info["type"], model_info["feature_type"])
        
        if model_key not in models_dict:
            models_dict[model_key] = {
                'java': None,
                'python': None,
                'pharo': None
            }
        
        # Assign the model to the corresponding language
        models_dict[model_key][model_info["lang"]] = model_info
    return models_dict

def score_submission(avg_f1, avg_runtime, avg_flops):
    """Calculate the final competition score."""
    max_avg_runtime = 5.0
    max_avg_flops = 5000.0  # Max GFLOPs

    runtime_score = max((max_avg_runtime - avg_runtime) / max_avg_runtime, 0)
    flops_score = max((max_avg_flops - avg_flops) / max_avg_flops, 0)

    final_score = (0.6 * avg_f1) + (0.2 * runtime_score) + (0.2 * flops_score)
    return final_score


def compute_model_scores(y_true, y_pred, lan):
    """Calculate precision, recall, and F1 for every label and return metrics.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        lan: Language identifier
    
    Returns:
        Tuple[List[Dict], float]: (per-category metrics, mean F1 score)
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
        category_scores.append({
            'lan': lan,
            'cat': LABELS[lan][i],
            'precision': precision,
            'recall': recall,
            'f1': f1
        })
    
    return category_scores, np.mean(f1_scores)


def profiler_prediction(model, data, feature_type, iterations=10, embedder=None, vectorizer=None):
    """Profile prediction runtime and FLOPs for the provided model and features."""
    prepared_data = None
    with torch.profiler.profile(with_flops=True) as p:
        begin = time.time()
        for _ in range(iterations):
            if feature_type == "embeddings":
                if embedder is None:
                    raise ValueError("Embedder is required for embeddings feature type")
                if prepared_data is None:
                    prepared_data = embedder.encode(data, show_progress_bar=False)
            elif feature_type == "tfidf":
                if vectorizer is None:
                    raise ValueError("Vectorizer is required for tfidf feature type")
                if prepared_data is None:
                    prepared_data = vectorizer.transform(data).toarray()
            else:
                if prepared_data is None:
                    prepared_data = data

            if feature_type in FEATURE_TYPES:
                y_pred = model.predict(prepared_data)
                y_pred = y_pred.T if y_pred.ndim > 1 else y_pred
            else:
                y_pred = model(prepared_data)
                y_pred = np.asarray(y_pred).T
        runtime = time.time() - begin
    gflops = (sum(k.flops for k in p.key_averages()) / 1e9)
    return y_pred, runtime, gflops#, prepared_data




def run_model_by_lang(model_info,model_path, lang,feature_type,model_type):
    """Run inference and logging for a single language-specific model."""
    logger.info(f"Evaluating model: {lang} - {feature_type} - {model_type}")
    # Load test labels
    labels_path = PROCESSED_DATA_DIR / f"labels_{lang}_test.npy"
    if not labels_path.exists():
        logger.error(f"Labels not found: {labels_path}")
        return
    y_true = np.load(labels_path).T
    
    if model_type == "catboost":
        model = joblib.load(model_path)
        try:
            if hasattr(model, 'estimators_') and len(model.estimators_) > 0:
                first_estimator = model.estimators_[0]
                if hasattr(first_estimator, 'get_all_params'):
                    params = first_estimator.get_all_params()
                    catboost_params = ['iterations', 'learning_rate', 'depth', 'l2_leaf_reg', 'random_seed']
                    for param_name in catboost_params:
                        if param_name in params:
                            mlflow.log_param(f"{lang}_{param_name}", params[param_name])
                    logger.info(f"CatBoost hyperparameters for {lang} logged to MLflow")
            mlflow.log_param(f"{lang}_model_path", str(model_path))
            mlflow.log_param(f"{lang}_n_estimators", len(model.estimators_) if hasattr(model, 'estimators_') else 1)
        except Exception as e:
            logger.warning(f"Failed to extract CatBoost hyperparameters for {lang}: {e}")
        
        # Log the model to MLflow
        try:
            mlflow.sklearn.log_model(model, artifact_path=f"model_{lang}", registered_model_name=f"{lang}_{feature_type}_catboost_classifier")
            logger.info(f"CatBoost model for {lang} ({feature_type}) logged to MLflow")
        except Exception as e:
            logger.warning(f"Failed to log CatBoost model for {lang}: {e}")
        
        vectorizer = None
        embedder = None
        data_input = None
        if feature_type == "tfidf":
            vectorizer_path = MODELS_DIR / "tfidf_vectorizers" / lang / "vectorizer.pkl"
            if not vectorizer_path.exists():
                logger.error(f"TF-IDF vectorizer not found: {vectorizer_path}")
                return
            vectorizer = joblib.load(vectorizer_path)
            ds = load_dataset("parquet", data_files={
                f"{lang}_test": str(RAW_DATA_DIR / f"{lang}_test-00000-of-00001.parquet")
            })
            data_input = ds[f'{lang}_test'][:]["combo"]
        elif feature_type == "embeddings":
            embedder = SetFitModel.from_pretrained(f'NLBSE/nlbse26_{lang}')
            ds = load_dataset("parquet", data_files={
            f"{lang}_test": str(RAW_DATA_DIR / f"{lang}_test-00000-of-00001.parquet")
            })
            data_input = ds[f'{lang}_test'][:]["combo"]
        else:
            logger.error(f"Unknown feature type: {feature_type}")
            return
        
        y_pred, runtime, gflops = profiler_prediction(
            model,
            data_input,
            feature_type,
            embedder=embedder,
            vectorizer=vectorizer,
        )

        #if feature_type == "tfidf":
        #    dataset_source = mlflow.data.from_numpy(transformed, name=f"{lang}_test_{feature_type}")
        #    mlflow.log_input(dataset_source, context="test")
        
        category_scores, f1_mean = compute_model_scores(y_true, y_pred, lang)


        logger.info(f"CatBoost {lang} ({feature_type}): F1={f1_mean:.4f}, Time={runtime:.4f}s, FLOPs={gflops:.2f}")
    
    elif model_type == "sentence_transformer":
        model = joblib.load(model_path)
        model_name = model_info.get("model_name", "unknown")
        try:
            mlflow.log_param(f"{lang}_st_model_name", model_name)
            mlflow.log_param(f"{lang}_model_path", str(model_path))
            if hasattr(model, 'model_body'):
                if hasattr(model.model_body, 'model_card_data'):
                    mlflow.log_param(f"{lang}_base_model", model.model_body.model_card_data.base_model)
                if hasattr(model.model_body, 'get_sentence_embedding_dimension'):
                    embedding_dim = model.model_body.get_sentence_embedding_dimension()
                    mlflow.log_param(f"{lang}_embedding_dim", embedding_dim)
            
            if hasattr(model, 'multi_target_strategy'):
                mlflow.log_param(f"{lang}_multi_target_strategy", model.multi_target_strategy)
            
            logger.info(f"SentenceTransformer hyperparameters for {lang} logged to MLflow")
        except Exception as e:
            logger.warning(f"Failed to extract SentenceTransformer hyperparameters for {lang}: {e}")
        mlflow.sklearn.log_model(
            model,
            artifact_path=f"model_{lang}",
            registered_model_name=f"{lang}_sentence_transformer_{model_name}_classifier"
        )
        logger.info(f"SentenceTransformer model {model_name} for {lang} logged to MLflow")
        ds = load_dataset("parquet", data_files={
            f"{lang}_test": str(RAW_DATA_DIR / f"{lang}_test-00000-of-00001.parquet")
        })
        logger.info(f"Dataset loaded for {lang}")
        dataset_source = mlflow.data.from_huggingface(ds[f'{lang}_test'], name=f"{lang}_test_combo_st")
        mlflow.log_input(dataset_source, context="test")

        y_pred, runtime, gflops = profiler_prediction(model, ds[f'{lang}_test'][:]["combo"], feature_type="sentence_transformer", iterations=10)
        category_scores, f1_mean = compute_model_scores(y_true, y_pred, lang)



        logger.info(f"SentenceTransformer {model_name} {lang}: F1={f1_mean:.4f}, Time={runtime:.4f}s, FLOPs={gflops:.2f}")
    
    return gflops,category_scores,f1_mean,runtime
            

def main():
    """Evaluate trained models, compute metrics, and log the results to MLflow."""
    logger.info("Start Prediction Stage...")

    modelsList = discover_models()
    
    if len(modelsList) == 0:
        logger.warning("No models found in models/ directory")
        return

    for m in modelsList:
        logger.info(f"Found model: {m['lang']} - {m['type']} - {m.get('feature_type', m.get('model_name', 'N/A'))}")

    
    mlruns_dir = PROJ_ROOT / "mlruns"
    mlruns_dir.mkdir(exist_ok=True)
    tracking_uri = mlruns_dir.as_uri()
    os.environ['MLFLOW_TRACKING_URI'] = tracking_uri
    mlflow.set_tracking_uri(tracking_uri)
    logger.info(f"MLflow tracking URI: {tracking_uri}")

    models = retrieve_model_info(modelsList)
    for model_key, languages_dict in models.items():
        model_type, feature_type = model_key
        model_group = [m for m in languages_dict.values() if m is not None]
        run_name = f"{model_type}_{feature_type}"
        experiment_name = f"nygaard_evaluation_{run_name}"
        logger.info(f"=== Evaluation started: {run_name} ===")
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
                continue
        mlflow.set_experiment(experiment_name)
        

        language_metrics = {
            'java': {'f1': 0.0, 'time': 0.0, 'flops': 0.0},
            'python': {'f1': 0.0, 'time': 0.0, 'flops': 0.0},
            'pharo': {'f1': 0.0, 'time': 0.0, 'flops': 0.0}
        }
        #run_scores = []
        
        with mlflow.start_run(run_name=run_name):
            mlflow.set_tag("model", model_type)
            mlflow.set_tag("dataset", feature_type)
            mlflow.log_param("model_type", model_type)
            mlflow.log_param("feature_type", feature_type)
            mlflow.log_param("num_models", len(model_group))
            mlflow.log_param("languages", ",".join([lang for lang in LANGUAGES if languages_dict[lang] is not None]))
            
            total_flops = 0.0
            total_time = 0.0
            scores = []
            for lang in LANGUAGES:
                model_info = languages_dict[lang]
                model_path = model_info["path"]
                gflops,category_scores,f1_mean,runtime=run_model_by_lang(model_info, model_path, lang, feature_type, model_type)
                total_flops += gflops
                total_time += runtime
                scores.extend(category_scores)
                #run_scores.extend(category_scores)
                language_metrics[lang]['f1'] = f1_mean
                language_metrics[lang]['time'] = runtime
                language_metrics[lang]['flops'] = gflops
            
            from collections import defaultdict
            mlflow_metrics = {}
            for lang in LANGUAGES:
                mlflow_metrics[f"{lang}_precision"] = np.mean([score['precision'] for score in scores if score['lan'] == lang])
                mlflow_metrics[f"{lang}_recall"] = np.mean([score['recall'] for score in scores if score['lan'] == lang])
                mlflow_metrics[f"{lang}_f1"] = language_metrics[lang]['f1']
                mlflow_metrics[f"{lang}_time"] = language_metrics[lang]['time']
                mlflow_metrics[f"{lang}_flops"] = language_metrics[lang]['flops']
            
            # Calculate and log the averages
            f1_values = [language_metrics[lang]['f1'] for lang in LANGUAGES]
            time_values = [language_metrics[lang]['time'] for lang in LANGUAGES]
            flops_values = [language_metrics[lang]['flops'] for lang in LANGUAGES]
            
            f1_mean = np.mean(f1_values)
            time_mean = np.mean(time_values)
            flops_mean = np.mean(flops_values)
            
            mlflow_metrics["f1_mean"] = f1_mean
            mlflow_metrics["time_mean"] = time_mean
            mlflow_metrics["flops_mean"] = flops_mean
           
            print("Compute in GFLOPs (overall):", total_flops/10)
            print("Avg runtime in seconds (overall):", total_time/10)
        
            
            avg_f1 = f1_mean
            avg_runtime = total_time/10
            avg_flops = total_flops/10
            final_score = score_submission(avg_f1, avg_runtime, avg_flops)
            mlflow_metrics["final_score"] = final_score
            # Log all 13 metrics to MLflow
            logger.info(f"Logging {len(mlflow_metrics)} metrics to MLflow for {run_name}")
            mlflow.log_metrics(mlflow_metrics)
            
            # Convert category_scores list to dict[str, float] for MLflow
            category_metrics = {}
            for score in scores:
                metric_key = f"{score['lan']}_{score['cat']}_precision"
                category_metrics[metric_key] = float(score['precision'])
                
                metric_key = f"{score['lan']}_{score['cat']}_recall"
                category_metrics[metric_key] = float(score['recall'])
                
                metric_key = f"{score['lan']}_{score['cat']}_f1"
                category_metrics[metric_key] = float(score['f1'])
            
            mlflow.log_metrics(category_metrics)
            
        logger.info(f"=== Evaluation finished: {run_name} ===\n")


if __name__ == "__main__":
    log_fmt = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    logging.basicConfig(level=logging.INFO, format=log_fmt)
    logger = logging.getLogger(__name__)
    main()
    