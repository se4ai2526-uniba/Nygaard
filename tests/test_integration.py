"""Integration tests for the complete Nygaard code comment classification pipeline.

This module tests the entire workflow from end to end:
1. Dataset loading and preparation
2. Feature extraction (embeddings generation)
3. Model training (CatBoost and SetFit)
4. Model evaluation and prediction

Available Test Classes
----------------------
TestCompletePipelineAllLanguages
    Tests the complete end-to-end pipeline for all supported languages
    (Java, Python, Pharo).

Mock Strategy
-------------
- SetFit models mocked
- MLflow/Optuna mocked (infrastructure dependencies)
- Real data structures and transformations used
- This balance ensures meaningful integration testing while keeping tests fast
"""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import joblib
from loguru import logger
import numpy as np
import pandas as pd

from nygaardcodecommentclassification import config, dataset, features
from nygaardcodecommentclassification.modeling import train


class TestCompletePipelineAllLanguages:
    """Test the complete pipeline for all languages.

    Note:
        Validates multi-language support, data pipeline, model training,
        and cross-language consistency.
    """

    @patch("nygaardcodecommentclassification.modeling.train.MlflowClient")
    @patch("nygaardcodecommentclassification.config.OPTUNA_TRIALS", 1)
    @patch("nygaardcodecommentclassification.modeling.train.optuna")
    @patch("nygaardcodecommentclassification.modeling.train.dagshub")
    @patch("nygaardcodecommentclassification.modeling.train.mlflow")
    @patch("nygaardcodecommentclassification.features.SetFitModel.from_pretrained")
    def test_full_pipeline_all_languages(
        self,
        mock_model: MagicMock,
        mock_mlflow: MagicMock,
        mock_dagshub: MagicMock,
        mock_optuna: MagicMock,
        mock_optuna_trials: int,
        mock_mlflow_client: MagicMock,
        monkeypatch_config: Any,
        temp_data_dir: Path,
        temp_models_dir: Path,
        sample_parquet_data_java: pd.DataFrame,
        sample_parquet_data_python: pd.DataFrame,
        sample_parquet_data_pharo: pd.DataFrame,
        setfit_model: MagicMock,
    ) -> None:
        """Test complete pipeline for all supported languages.

        Args:
            mock_model (MagicMock): Mocked SetFit model loader.
            mock_mlflow (MagicMock): Mocked MLflow tracking.
            mock_dagshub (MagicMock): Mocked DagsHub integration.
            mock_optuna (MagicMock): Mocked Optuna optimization.
            mock_optuna_trials (int): Number of Optuna trials.
            mock_mlflow_client (MagicMock): Mocked MLflow client.
            monkeypatch_config: Configuration patching.
            temp_data_dir (Path): Temporary data directory.
            temp_models_dir (Path): Temporary models directory.
            sample_parquet_data_java (pd.DataFrame): Java dataset.
            sample_parquet_data_python (pd.DataFrame): Python dataset.
            sample_parquet_data_pharo (pd.DataFrame): Pharo dataset.
            setfit_model (MagicMock): Mocked SetFit model.
        """
        # STEP 1: Save raw datasets for all languages
        datasets = {
            "java": sample_parquet_data_java,
            "python": sample_parquet_data_python,
            "pharo": sample_parquet_data_pharo,
        }

        for lang, data in datasets.items():
            train_file = config.RAW_DATA_DIR / f"{lang}_train-00000-of-00001.parquet"
            test_file = config.RAW_DATA_DIR / f"{lang}_test-00000-of-00001.parquet"
            data.to_parquet(train_file)
            data.to_parquet(test_file)
            assert train_file.exists(), f"Train parquet not created for {lang}"
            assert test_file.exists(), f"Test parquet not created for {lang}"

        logger.info("✓ Dataset preparation completed for all languages")

        # STEP 2: Extract features for all languages
        mock_model.return_value = setfit_model

        features.main(
            splits="java_train,java_test,python_train,python_test,pharo_train,pharo_test",
            text_column="combo",
            model_name="NLBSE/nlbse26_{lang}",
        )

        # Verify embeddings and labels for all languages
        for lang in config.LANGUAGES:
            embeddings_train = config.PROCESSED_DATA_DIR / f"embeddings_{lang}_train.npy"
            embeddings_test = config.PROCESSED_DATA_DIR / f"embeddings_{lang}_test.npy"
            labels_train = config.PROCESSED_DATA_DIR / f"labels_{lang}_train.npy"
            labels_test = config.PROCESSED_DATA_DIR / f"labels_{lang}_test.npy"

            assert embeddings_train.exists(), f"Train embeddings not created for {lang}"
            assert embeddings_test.exists(), f"Test embeddings not created for {lang}"
            assert labels_train.exists(), f"Train labels not created for {lang}"
            assert labels_test.exists(), f"Test labels not created for {lang}"

            # Verify shapes
            X_train = np.load(embeddings_train)
            y_train = np.load(labels_train)
            assert X_train.shape[0] == 20, (
                f"Expected 20 train samples for {lang}, got {X_train.shape[0]}"
            )
            assert y_train.shape[1] == len(config.LABELS[lang]), (
                f"Expected {len(config.LABELS[lang])} labels for {lang}, got {y_train.shape[1]}"
            )

        logger.info("✓ Feature extraction completed for all languages")

        # STEP 3: Train models for all languages
        # Setup mocks for training (moved outside the loop since they are the same for all langs)
        mock_mlflow.set_experiment.return_value = None
        mock_mlflow.start_run.return_value.__enter__ = MagicMock(return_value=None)
        mock_mlflow.start_run.return_value.__exit__ = MagicMock(return_value=None)
        mock_mlflow.log_param.return_value = None
        mock_mlflow.log_metrics.return_value = None
        mock_mlflow.sklearn.log_model.return_value = None
        mock_mlflow.get_tracking_uri.return_value = "fake_uri"
        mock_mlflow.data.from_numpy.return_value = MagicMock()
        mock_mlflow.log_input.return_value = None

        mock_client = MagicMock()
        mock_exp = MagicMock()
        mock_exp.lifecycle_stage = "active"
        mock_client.get_experiment_by_name.return_value = mock_exp

        mock_mlflow_client.return_value = mock_client

        mock_study = MagicMock()
        mock_study.best_params = {"iterations": 100, "learning_rate": 0.05}
        mock_optuna.create_study.return_value = mock_study
        mock_optuna.logging.set_verbosity.return_value = None
        mock_optuna.samplers.TPESampler.return_value = MagicMock()
        mock_optuna.pruners.MedianPruner.return_value = MagicMock()

        for lang in config.LANGUAGES:
            lang_models_dir = temp_models_dir / lang / "embeddings"
            lang_models_dir.mkdir(parents=True, exist_ok=True)

            train.train_catboost(lang, "embeddings")

            model_path = lang_models_dir / "catboost.pkl"
            assert model_path.exists(), f"CatBoost model not saved for {lang}"

        logger.info("✓ Model training completed for all languages")

        # STEP 4: Verify predictions for each language
        from sklearn.metrics import f1_score

        all_f1_scores = {}
        for lang in config.LANGUAGES:
            model_path = temp_models_dir / lang / "embeddings" / "catboost.pkl"
            trained_model = joblib.load(model_path)

            X_test = np.load(config.PROCESSED_DATA_DIR / f"embeddings_{lang}_test.npy")
            y_test = np.load(config.PROCESSED_DATA_DIR / f"labels_{lang}_test.npy")

            predictions = trained_model.predict(X_test)
            predictions_binary = (
                (predictions > 0.5).astype(int) if predictions.dtype == float else predictions
            )

            f1 = f1_score(y_test, predictions_binary, average="macro", zero_division=0)
            all_f1_scores[lang] = f1

            assert 0 <= f1 <= 1, f"F1 score for {lang} should be between 0 and 1"

        logger.info(f"✓ Predictions completed for all languages: {all_f1_scores}")

    @patch("nygaardcodecommentclassification.modeling.train.MlflowClient")
    @patch("nygaardcodecommentclassification.config.OPTUNA_TRIALS", 1)
    @patch("nygaardcodecommentclassification.modeling.train.optuna")
    @patch("nygaardcodecommentclassification.modeling.train.dagshub")
    @patch("nygaardcodecommentclassification.modeling.train.mlflow")
    @patch("nygaardcodecommentclassification.features.SetFitModel.from_pretrained")
    def test_full_pipeline_with_cleaning_all_languages(
        self,
        mock_model: MagicMock,
        mock_mlflow: MagicMock,
        mock_dagshub: MagicMock,
        mock_optuna: MagicMock,
        mock_optuna_trials: int,
        mock_mlflow_client: MagicMock,
        monkeypatch_config: Any,
        temp_data_dir: Path,
        temp_models_dir: Path,
        sample_parquet_data_java: pd.DataFrame,
        sample_parquet_data_python: pd.DataFrame,
        sample_parquet_data_pharo: pd.DataFrame,
        setfit_model: MagicMock,
    ) -> None:
        """Test complete pipeline with dataset cleaning for all supported languages.

        Args:
            mock_model (MagicMock): Mocked SetFit model loader.
            mock_mlflow (MagicMock): Mocked MLflow tracking.
            mock_dagshub (MagicMock): Mocked DagsHub integration.
            mock_optuna (MagicMock): Mocked Optuna optimization.
            mock_optuna_trials (int): Number of Optuna trials.
            mock_mlflow_client (MagicMock): Mocked MLflow client.
            monkeypatch_config: Configuration patching.
            temp_data_dir (Path): Temporary data directory.
            temp_models_dir (Path): Temporary models directory.
            sample_parquet_data_java (pd.DataFrame): Java dataset.
            sample_parquet_data_python (pd.DataFrame): Python dataset.
            sample_parquet_data_pharo (pd.DataFrame): Pharo dataset.
            setfit_model (MagicMock): Mocked SetFit model.
        """
        # STEP 1: Save raw datasets for all languages
        datasets_dict = {
            "java": sample_parquet_data_java,
            "python": sample_parquet_data_python,
            "pharo": sample_parquet_data_pharo,
        }

        for lang, data in datasets_dict.items():
            train_file = config.RAW_DATA_DIR / f"{lang}_train-00000-of-00001.parquet"
            test_file = config.RAW_DATA_DIR / f"{lang}_test-00000-of-00001.parquet"
            data.to_parquet(train_file)
            data.to_parquet(test_file)
            assert train_file.exists(), f"Train parquet not created for {lang}"
            assert test_file.exists(), f"Test parquet not created for {lang}"

        logger.info("✓ Dataset preparation completed for all languages")

        # STEP 2: Clean datasets
        raw_datasets = []
        for split_name in config.LANGUAGES_SPLITS:
            split_path = config.RAW_DATA_DIR / f"{split_name}-00000-of-00001.parquet"
            raw_datasets.append(pd.read_parquet(split_path))

        cleaned_datasets = dataset.clean_dataset(raw_datasets)

        # Save cleaned datasets to interim directory
        for split_name, cleaned_df in zip(config.LANGUAGES_SPLITS, cleaned_datasets):
            dataset.save_dataset(cleaned_df, split_name)

        # Verify cleaned datasets exist
        for split_name in config.LANGUAGES_SPLITS:
            cleaned_file = config.INTERIM_DATA_DIR / f"{split_name}-cleaned-00000-of-00001.parquet"
            assert cleaned_file.exists(), f"Cleaned parquet not created for {split_name}"

        logger.info("✓ Dataset cleaning completed for all languages")

        # STEP 3: Extract features from cleaned datasets
        mock_model.return_value = setfit_model

        # Temporarily update RAW_DATA_DIR to point to INTERIM_DATA_DIR for feature extraction
        original_raw_dir = config.RAW_DATA_DIR
        config.RAW_DATA_DIR = config.INTERIM_DATA_DIR

        try:
            features.main(
                splits="java_train,java_test,python_train,python_test,pharo_train,pharo_test",
                text_column="combo",
                model_name="NLBSE/nlbse26_{lang}",
                input_dir="clean",
            )
        finally:
            config.RAW_DATA_DIR = original_raw_dir

        # Verify embeddings and labels for all languages
        for lang in config.LANGUAGES:
            embeddings_train = config.PROCESSED_DATA_DIR / f"embeddings_{lang}_train.npy"
            embeddings_test = config.PROCESSED_DATA_DIR / f"embeddings_{lang}_test.npy"
            labels_train = config.PROCESSED_DATA_DIR / f"labels_{lang}_train.npy"
            labels_test = config.PROCESSED_DATA_DIR / f"labels_{lang}_test.npy"

            assert embeddings_train.exists(), f"Train embeddings not created for {lang}"
            assert embeddings_test.exists(), f"Test embeddings not created for {lang}"
            assert labels_train.exists(), f"Train labels not created for {lang}"
            assert labels_test.exists(), f"Test labels not created for {lang}"

            # Verify shapes
            X_train = np.load(embeddings_train)
            y_train = np.load(labels_train)
            assert X_train.shape[0] > 0, (
                f"Expected positive train samples for {lang}, got {X_train.shape[0]}"
            )
            assert y_train.shape[1] == len(config.LABELS[lang]), (
                f"Expected {len(config.LABELS[lang])} labels for {lang}, got {y_train.shape[1]}"
            )

        logger.info("✓ Feature extraction completed for all languages")

        # STEP 4: Train models for all languages
        # Setup mocks for training
        mock_mlflow.set_experiment.return_value = None
        mock_mlflow.start_run.return_value.__enter__ = MagicMock(return_value=None)
        mock_mlflow.start_run.return_value.__exit__ = MagicMock(return_value=None)
        mock_mlflow.log_param.return_value = None
        mock_mlflow.log_metrics.return_value = None
        mock_mlflow.sklearn.log_model.return_value = None
        mock_mlflow.get_tracking_uri.return_value = "fake_uri"
        mock_mlflow.data.from_numpy.return_value = MagicMock()
        mock_mlflow.log_input.return_value = None

        mock_client = MagicMock()
        mock_exp = MagicMock()
        mock_exp.lifecycle_stage = "active"
        mock_client.get_experiment_by_name.return_value = mock_exp

        mock_mlflow_client.return_value = mock_client

        mock_study = MagicMock()
        mock_study.best_params = {"iterations": 100, "learning_rate": 0.05}
        mock_optuna.create_study.return_value = mock_study
        mock_optuna.logging.set_verbosity.return_value = None
        mock_optuna.samplers.TPESampler.return_value = MagicMock()
        mock_optuna.pruners.MedianPruner.return_value = MagicMock()

        for lang in config.LANGUAGES:
            lang_models_dir = temp_models_dir / lang / "embeddings"
            lang_models_dir.mkdir(parents=True, exist_ok=True)

            train.train_catboost(lang, "embeddings")

            model_path = lang_models_dir / "catboost.pkl"
            assert model_path.exists(), f"CatBoost model not saved for {lang}"

        logger.info("✓ Model training completed for all languages")

        # STEP 5: Verify predictions for each language
        from sklearn.metrics import f1_score

        all_f1_scores = {}
        for lang in config.LANGUAGES:
            model_path = temp_models_dir / lang / "embeddings" / "catboost.pkl"
            trained_model = joblib.load(model_path)

            X_test = np.load(config.PROCESSED_DATA_DIR / f"embeddings_{lang}_test.npy")
            y_test = np.load(config.PROCESSED_DATA_DIR / f"labels_{lang}_test.npy")

            predictions = trained_model.predict(X_test)
            predictions_binary = (
                (predictions > 0.5).astype(int) if predictions.dtype == float else predictions
            )

            f1 = f1_score(y_test, predictions_binary, average="macro", zero_division=0)
            all_f1_scores[lang] = f1

            assert 0 <= f1 <= 1, f"F1 score for {lang} should be between 0 and 1"

        logger.info(f"✓ Predictions completed for all languages with cleaning: {all_f1_scores}")
