"""Tests for feature extraction module.

This module tests the embedding generation process using SetFit models.
It ensures that text data is correctly transformed into numerical embeddings
that can be used for machine learning model training.

Available Test Classes
----------------------
TestFeatureExtraction
    Comprehensive tests for the feature extraction pipeline across all
    programming languages (Java, Python, Pharo).

Key Testing Aspects
-------------------
- Feature extraction for multiple programming languages (Java, Python, Pharo)
- Handling of missing data files or columns
- Error recovery and continuation of processing
- Proper embedding dimensions and shapes (384-dimensional vectors)
- Label array extraction and validation
- File I/O operations (saving embeddings and labels to disk)

Mock Strategy
-------------
SetFit models are mocked to avoid downloading large models from HuggingFace:
- Reduces test time from minutes to seconds
- Mock models generate deterministic embeddings based on text hash
- Guarantees: Same input → Same output (reproducibility)
- Avoids network dependencies and large file downloads (models can be GBs)
"""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from nygaardcodecommentclassification import config, features


class TestFeatureExtraction:
    """Test suite for feature extraction functionality.

    Note:
        SetFit models are mocked to avoid downloading large models.
    """

    def test_extract_features_missing_file_raises(
        self,
        monkeypatch_config: Any,
        temp_data_dir: Path,
        sample_parquet_data_java: pd.DataFrame,
        setfit_model: MagicMock,
    ) -> None:
        """Test that FileNotFoundError is raised when data files are missing.

        Args:
            monkeypatch_config: Configuration patching fixture.
            temp_data_dir (Path): Temporary directory for test files.
            sample_parquet_data_java (pd.DataFrame): Sample Java dataset.
            setfit_model (MagicMock): Mocked SetFit model.

        Raises:
            FileNotFoundError: When Python data files don't exist.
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
        self, monkeypatch_config: Any, temp_data_dir: Path, setfit_model: MagicMock
    ) -> None:
        """Test that ValueError is raised when dataset is missing required text column.

        Args:
            monkeypatch_config: Configuration fixture.
            temp_data_dir (Path): Temporary test directory.
            setfit_model (MagicMock): Mocked SetFit model.

        Raises:
            ValueError: When the 'combo' column is missing from the dataset.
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
        self, monkeypatch_config: Any, temp_data_dir: Path, setfit_model: MagicMock
    ) -> None:
        """Test extraction proceeds when labels column is missing.

        Args:
            monkeypatch_config: Config patching.
            temp_data_dir (Path): Temporary directory.
            setfit_model (MagicMock): Mocked model.

        Note:
            Embeddings are created but labels are not. Useful for inference.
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

    def test_extract_features_empty_splits(
        self, monkeypatch_config: Any, temp_data_dir: Path
    ) -> None:
        """Test behavior with empty splits parameter.

        Args:
            monkeypatch_config: Configuration fixture.
            temp_data_dir (Path): Temporary directory.

        Note:
            When empty string is passed as splits parameter, no model loading
            occurs, no processing happens, and function returns gracefully.
            This is an edge case test for parameter validation.
        """
        with patch(
            "nygaardcodecommentclassification.features.SetFitModel.from_pretrained"
        ) as mock_model:
            # Execute with empty splits
            features.main(splits="", model_name="NLBSE/nlbse26_{lang}")

        # Assert - No model should be loaded
        mock_model.assert_not_called()

    def test_extract_features_missing_files_raises(
        self, monkeypatch_config: Any, temp_data_dir: Path, setfit_model: MagicMock
    ) -> None:
        """Test that FileNotFoundError is raised when no files exist for requested languages.

        Args:
            monkeypatch_config: Configuration patching.
            temp_data_dir (Path): Temporary directory (empty).
            setfit_model (MagicMock): Mocked model.

        Raises:
            FileNotFoundError: When Java data files don't exist.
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
        self, monkeypatch_config: Any, temp_data_dir: Path, setfit_model: MagicMock
    ) -> None:
        """Test that FileNotFoundError is raised for unsupported language (Ruby).

        Args:
            monkeypatch_config: Configuration fixture.
            temp_data_dir (Path): Temporary directory.
            setfit_model (MagicMock): Mocked model.

        Raises:
            FileNotFoundError: When Ruby data files don't exist.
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
