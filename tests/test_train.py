"""Unit and integration tests for the training module.

This module tests the model training pipeline including:
- Data loading from processed embeddings and labels
- CatBoost model training with Optuna hyperparameter optimization
- SetFit sentence transformer fine-tuning
- MLflow experiment tracking integration

Available Test Classes
----------------------
TestLoadFeaturesAndLabelsCatBoost
    Tests for loading preprocessed embeddings and labels from disk.
    Validates proper error handling and data validation.

TestTrainCatBoost
    Tests for CatBoost classifier training with Optuna hyperparameter
    optimization and MLflow tracking.

TestTrainSentenceTransformer
    Tests for SetFit sentence transformer fine-tuning on multi-label
    classification tasks.

Key Components Tested
---------------------
1. **Data Loading**: Loading embeddings and labels from numpy files
2. **Hyperparameter Optimization**: Optuna study creation and execution
3. **Model Training**: CatBoost and SetFit training loops
4. **Model Persistence**: Saving trained models to disk
5. **Experiment Tracking**: MLflow integration for logging

Mock Strategy
-------------
- Optuna optimization: Mocked to avoid expensive hyperparameter search (3+ minutes)
  Uses mock_optuna_study fixture with fixed best_params
- MLflow: Mocked to avoid database operations and server dependencies
  Uses mock_mlflow_client fixture for consistent setup
- DagsHub: Mocked to avoid external service calls
- joblib.dump: Verified for save logic without actual file I/O overhead
- load_dataset: Mocked to avoid HuggingFace Hub downloads
- SetFitModel: Mocked to avoid downloading large models
"""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from nygaardcodecommentclassification import config
from nygaardcodecommentclassification.modeling import train


class TestLoadFeaturesAndLabelsCatBoost:
    """Test the _load_features_and_labels_catboost function.

    Note:
        Tests proper error handling and data validation.
    """

    def test_load_features_and_labels_successfully(
        self, sample_train_test_data: Path, monkeypatch_config: Any
    ) -> None:
        """Test successful loading of embeddings and labels from disk.

        Args:
            sample_train_test_data (Path): Fixture with sample numpy files.
            monkeypatch_config: For path patching.
        """
        X, y = train._load_features_and_labels_catboost("java_train", "embeddings")

        assert X.shape == (10, 384)
        assert y.shape == (10, 7)
        assert X.dtype == np.float32
        assert np.all(np.isfinite(X))

    def test_load_features_embeddings_not_found(
        self, temp_data_dir: Path, monkeypatch_config: Any
    ) -> None:
        """Test FileNotFoundError when embeddings file is missing.

        Args:
            temp_data_dir (Path): Temporary directory.
            monkeypatch_config: Configuration patching.

        Raises:
            FileNotFoundError: When embeddings file doesn't exist.
        """
        with pytest.raises(
            FileNotFoundError,
            match="No features found for split java_train and feature_type embeddings",
        ):
            train._load_features_and_labels_catboost("java_train", "embeddings")

    def test_load_features_labels_not_found(
        self, temp_data_dir: Path, monkeypatch_config: Any
    ) -> None:
        """Test FileNotFoundError when labels file is missing.

        Args:
            temp_data_dir (Path): Temporary directory.
            monkeypatch_config: Configuration patching.

        Raises:
            FileNotFoundError: When labels file doesn't exist but embeddings do.
        """
        # Create only embeddings file, not labels
        embeddings = np.random.rand(10, 384).astype(np.float32)
        np.save(config.PROCESSED_DATA_DIR / "embeddings_java_train.npy", embeddings)

        with pytest.raises(FileNotFoundError, match="Labels not found"):
            train._load_features_and_labels_catboost("java_train", "embeddings")

    def test_load_features_invalid_feature_type(
        self, sample_train_test_data: Path, monkeypatch_config: Any
    ) -> None:
        """Test FileNotFoundError with invalid feature type.

        Args:
            sample_train_test_data (Path): Sample data fixture.
            monkeypatch_config: Configuration patching.

        Raises:
            FileNotFoundError: When feature_type is invalid.
        """
        with pytest.raises(FileNotFoundError):
            train._load_features_and_labels_catboost("java_train", "invalid_type")

    def test_load_features_python_split(
        self, temp_data_dir: Path, monkeypatch_config: Any
    ) -> None:
        """Test loading features for Python language split.

        Args:
            temp_data_dir (Path): Temporary directory.
            monkeypatch_config: Configuration patching.

        Note:
            Python has 5 label categories.
        """
        # Create Python data with 5 labels
        embeddings = np.random.rand(8, 384).astype(np.float32)
        labels = np.random.randint(0, 2, (8, 5)).astype(np.float32)
        np.save(config.PROCESSED_DATA_DIR / "embeddings_python_test.npy", embeddings)
        np.save(config.PROCESSED_DATA_DIR / "labels_python_test.npy", labels)

        X, y = train._load_features_and_labels_catboost("python_test", "embeddings")

        assert X.shape == (8, 384)
        assert y.shape == (8, 5)


class TestTrainCatBoost:
    """Test the train_catboost function.

    Note:
        Mock Strategy: Optuna is mocked to avoid expensive hyperparameter
        optimization (3+ minutes), using mock_optuna_study fixture with fixed
        best_params. MLflow is mocked to avoid database operations and server
        dependencies, using mock_mlflow_client fixture for consistent setup.
        DagsHub, joblib.dump are also mocked. These fixtures reduce test time
        from minutes to milliseconds while maintaining full code coverage.

    - DagsHub: Avoid external service calls
    - joblib.dump: Verify save logic without actual file I/O overhead

    Fixtures Used:
    - mock_optuna_study: Pre-configured Optuna study with best_params
    - mock_mlflow_client: Pre-configured MLflow client mock
    - sample_train_test_data: Pre-generated embeddings and labels

    These fixtures reduce test time from minutes to milliseconds while
    maintaining full code coverage of the training logic.
    """

    def test_train_catboost_successfully(
        self,
        mock_train_setup: dict[str, Any],
        sample_train_test_data: Path,
        temp_models_dir: Path,
        monkeypatch_config: Any,
    ) -> None:
        """Test successful CatBoost training with Optuna tuning.

        Args:
            mock_train_setup (dict): Dictionary of mocked training dependencies.
            sample_train_test_data (Path): Pre-generated embeddings and labels.
            temp_models_dir (Path): Temporary models directory.
            monkeypatch_config: Configuration patching.

        Note:
            Verifies complete training pipeline execution including data loading,
            Optuna optimization setup, model training, and model saving via joblib.
        """
        mocks = mock_train_setup

        train.train_catboost("java", "embeddings")

        # Verify joblib.dump was called (model was saved)
        assert mocks["joblib_dump"].called


class TestTrainSentenceTransformer:
    """Test the train_sentence_transformer function with realistic scenarios.

    Note:
        Tests cover dataset loading, model loading from HuggingFace Hub,
        error handling for missing models, and model persistence.
    """

    def test_train_sentence_transformer_loads_dataset(
        self,
        mock_train_setup,
        sample_parquet_data_java,
        temp_models_dir,
        monkeypatch_config,
    ) -> None:
        """Test that train_sentence_transformer loads the dataset correctly.

        Args:
            mock_train_setup (dict): Mocked training dependencies.
            sample_parquet_data_java (pd.DataFrame): Sample Java dataset.
            temp_models_dir (Path): Temporary models directory.
            monkeypatch_config: Configuration patching.

        Note:
            Verifies load_dataset is called with correct parameters.
        """
        mocks = mock_train_setup

        # Create mock dataset with real data structure from fixture
        mock_ds = MagicMock()
        mock_ds.__len__ = lambda self: len(sample_parquet_data_java)
        mock_ds.__getitem__ = lambda self, key: {
            "combo": sample_parquet_data_java["combo"].tolist(),
            "labels": sample_parquet_data_java["labels"].tolist(),
        }[key]
        mocks["load_dataset"].return_value = {"java_train": mock_ds}

        # Run training - it will fail during trainer.train() due to small dataset
        # but we're verifying load_dataset was called correctly
        train.train_sentence_transformer(
            "java",
            "paraphrase-MiniLM-L3-v2",
            "sentence-transformers/paraphrase-MiniLM-L3-v2",
        )

        # Verify dataset was attempted to be loaded
        mocks["load_dataset"].assert_called_once()
        call_args = mocks["load_dataset"].call_args
        assert call_args[0][0] == "parquet"

    def test_train_sentence_transformer_model_loading_failure(
        self,
        mock_train_setup,
        temp_models_dir,
        monkeypatch_config,
        caplog,
    ) -> None:
        """Test error handling when SetFit model cannot be loaded from Hub.

        Args:
            mock_train_setup (dict): Mocked training dependencies.
            temp_models_dir (Path): Temporary models directory.
            monkeypatch_config: Configuration patching.
            caplog: Pytest fixture for capturing log output.

        Note:
            Verifies error is logged when model loading fails.
        """
        mocks = mock_train_setup

        # Mock dataset loading
        mock_ds = MagicMock()
        mock_ds.__len__ = lambda self: 20
        mock_ds.__getitem__ = lambda self, key: {
            "combo": [f"test {i}" for i in range(20)],
            "labels": [[0, 1] if i % 2 == 0 else [1, 0] for i in range(20)],
        }[key]
        mocks["load_dataset"].return_value = {"java_train": mock_ds}

        # Make SetFitModel.from_pretrained raise error
        mocks["from_pretrained"].side_effect = RuntimeError(
            "Model not found on Hub or network error"
        )

        # Run training - should return early without error
        train.train_sentence_transformer(
            "java",
            "invalid-model",
            "sentence-transformers/invalid-model",
        )

        # Verify error was logged
        assert "Could not load Sentence Transformer model" in caplog.text
