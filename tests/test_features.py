"""Tests for feature extraction module.

This module tests the embedding generation process using SetFit models.
It ensures that text data is correctly transformed into numerical embeddings
that can be used for machine learning model training.

Key Testing Aspects:
- Feature extraction for multiple programming languages (Java, Python, Pharo)
- Handling of missing data files or columns
- Error recovery and continuation of processing
- Proper embedding dimensions and shapes
"""

from unittest.mock import patch

import pandas as pd
import pytest

from nygaardcodecommentclassification import config, features


class TestFeatureExtraction:
    """Test suite for feature extraction functionality.

    Mock Strategy:
    - SetFit models are mocked to avoid downloading large models from HuggingFace
    - This reduces test time from minutes to seconds
    - Mock models generate deterministic embeddings based on text hash
    - Guarantees: Same input → Same output (reproducibility)
    """

    def test_extract_features_missing_file_raises(
        self, monkeypatch_config, temp_data_dir, sample_parquet_data_java, setfit_model
    ):
        """Test that FileNotFoundError is raised when data files are missing.

        Args:
            monkeypatch_config: Configuration patching fixture
            temp_data_dir: Temporary directory for test files
            sample_parquet_data_java: Sample Java dataset
            setfit_model: Mocked SetFit model

        Scenario:
            - Request processing for Python (files don't exist)

        Expected Behavior:
            - FileNotFoundError is raised
        """

        with patch(
            "nygaardcodecommentclassification.features.SetFitModel.from_pretrained"
        ) as mock_model:
            mock_model.return_value = setfit_model

            # Execute with missing files
            with pytest.raises(FileNotFoundError):
                features.main(
                    splits="python_train,python_test",
                    text_column="combo",
                    model_name="NLBSE/nlbse26_{lang}",
                )

    def test_extract_features_missing_text_column_raises(
        self, monkeypatch_config, temp_data_dir, setfit_model
    ):
        """Test that ValueError is raised when dataset missing required text column.

        Args:
            monkeypatch_config: Configuration fixture
            temp_data_dir: Temporary test directory
            setfit_model: Mocked SetFit model

        Scenario:
            - Dataset lacks the 'combo' column (required text field)

        Expected Behavior:
            - ValueError is raised
        """

        # Create parquet data without the required 'combo' column
        bad_data = {
            "index": [1, 2],
            "class": ["TestClass.java", "TestClass2.java"],
            "labels": [[0, 0, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0]],
        }
        df = pd.DataFrame(bad_data)

        java_train_file = config.RAW_DATA_DIR / "java_train-00000-of-00001.parquet"
        java_test_file = config.RAW_DATA_DIR / "java_test-00000-of-00001.parquet"

        df.to_parquet(java_train_file)
        df.to_parquet(java_test_file)

        with patch(
            "nygaardcodecommentclassification.features.SetFitModel.from_pretrained"
        ) as mock_model:
            mock_model.return_value = setfit_model

            # Execute with wrong text column
            with pytest.raises(ValueError):
                features.main(
                    splits="java_train,java_test",
                    text_column="combo",  # This column doesn't exist
                    model_name="NLBSE/nlbse26_{lang}",
                )

    def test_extract_features_missing_labels_column(
        self, monkeypatch_config, temp_data_dir, setfit_model
    ):
        """Test extraction proceeds when labels column is missing.

        Args:
            monkeypatch_config: Config patching
            temp_data_dir: Temporary directory
            setfit_model: Mocked model

        Scenario:
            - Dataset has text but no labels

        Expected Behavior:
            - Embeddings ARE created (we can still extract features)
            - Labels are NOT created (no source data)
            - Useful for inference on unlabeled data

        This supports scenarios where we want embeddings without training labels.
        """

        # Create parquet data without labels column
        data_no_labels = {
            "index": [1, 2],
            "class": ["TestClass.java", "TestClass2.java"],
            "combo": ["text1 | TestClass.java", "text2 | TestClass2.java"],
        }
        df = pd.DataFrame(data_no_labels)

        java_train_file = config.RAW_DATA_DIR / "java_train-00000-of-00001.parquet"
        java_test_file = config.RAW_DATA_DIR / "java_test-00000-of-00001.parquet"

        df.to_parquet(java_train_file)
        df.to_parquet(java_test_file)

        with patch(
            "nygaardcodecommentclassification.features.SetFitModel.from_pretrained"
        ) as mock_model:
            mock_model.return_value = setfit_model

            features.main(
                splits="java_train,java_test",
                text_column="combo",
                model_name="NLBSE/nlbse26_{lang}",
            )

        # Assert - Embeddings should be created, labels should not
        assert (config.PROCESSED_DATA_DIR / "embeddings_java_train.npy").exists()
        assert (config.PROCESSED_DATA_DIR / "embeddings_java_test.npy").exists()
        assert not (config.PROCESSED_DATA_DIR / "labels_java_train.npy").exists()
        assert not (config.PROCESSED_DATA_DIR / "labels_java_test.npy").exists()

    def test_extract_features_empty_splits(self, monkeypatch_config, temp_data_dir):
        """Test behavior with empty splits parameter.

        Args:
            monkeypatch_config: Configuration fixture
            temp_data_dir: Temporary directory

        Scenario:
            - Empty string passed as splits parameter

        Expected Behavior:
            - No model loading occurs
            - No processing happens
            - Function returns gracefully

        Edge case testing for parameter validation.
        """
        with patch(
            "nygaardcodecommentclassification.features.SetFitModel.from_pretrained"
        ) as mock_model:
            # Execute with empty splits
            features.main(splits="", model_name="NLBSE/nlbse26_{lang}")

        # Assert - No model should be loaded
        mock_model.assert_not_called()

    def test_extract_features_missing_files_raises(
        self, monkeypatch_config, temp_data_dir, setfit_model
    ):
        """Test that FileNotFoundError is raised when no files exist for requested languages.

        Args:
            monkeypatch_config: Configuration patching
            temp_data_dir: Temporary directory (empty)
            setfit_model: Mocked model

        Scenario:
            - Request Java processing
            - No files exist

        Expected Behavior:
            - FileNotFoundError is raised
        """
        # Don't create any files
        with patch(
            "nygaardcodecommentclassification.features.SetFitModel.from_pretrained"
        ) as mock_model:
            mock_model.return_value = setfit_model

            with pytest.raises(FileNotFoundError):
                features.main(
                    splits="java_train,java_test",
                    text_column="combo",
                    model_name="NLBSE/nlbse26_{lang}",
                )

    def test_extract_features_unsupported_language_raises(
        self, monkeypatch_config, temp_data_dir, setfit_model
    ):
        """Test that FileNotFoundError is raised for unsupported language (Ruby).

        Args:
            monkeypatch_config: Configuration fixture
            temp_data_dir: Temporary directory
            setfit_model: Mocked model

        Scenario:
            - Request Ruby language processing
            - Ruby files don't exist

        Expected Behavior:
            - FileNotFoundError is raised
        """
        # Don't create any Ruby files
        with patch(
            "nygaardcodecommentclassification.features.SetFitModel.from_pretrained"
        ) as mock_model:
            mock_model.return_value = setfit_model

            with pytest.raises(FileNotFoundError):
                features.main(
                    splits="ruby_train,ruby_test",
                    text_column="combo",
                    model_name="NLBSE/nlbse26_{lang}",
                )
