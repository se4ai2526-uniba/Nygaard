"""Tests for the configuration module.

This module validates that all configuration paths, constants, and settings
are properly defined and structured for the Nygaard code comment classification
project.

Available Test Classes
----------------------
TestConfigPaths
    Tests for directory path configurations and hierarchy.
TestConfigConstants
    Tests for project constants like dataset names, languages, and labels.
"""

from pathlib import Path

from nygaardcodecommentclassification import config


class TestConfigPaths:
    """Test configuration path definitions."""

    def test_proj_root_exists(self) -> None:
        """Test that PROJ_ROOT is defined as a Path object."""
        assert isinstance(config.PROJ_ROOT, Path)

    def test_data_dir_is_path(self) -> None:
        """Test that DATA_DIR is a Path object."""
        assert isinstance(config.DATA_DIR, Path)

    def test_models_dir_is_path(self) -> None:
        """Test that MODELS_DIR is a Path object."""
        assert isinstance(config.MODELS_DIR, Path)

    def test_reports_dir_is_path(self) -> None:
        """Test that REPORTS_DIR is a Path object."""
        assert isinstance(config.REPORTS_DIR, Path)

    def test_raw_data_dir_relative_to_data_dir(self) -> None:
        """Test that RAW_DATA_DIR is under DATA_DIR."""
        assert config.RAW_DATA_DIR.parent == config.DATA_DIR

    def test_processed_data_dir_relative_to_data_dir(self) -> None:
        """Test that PROCESSED_DATA_DIR is under DATA_DIR."""
        assert config.PROCESSED_DATA_DIR.parent == config.DATA_DIR


class TestConfigConstants:
    """Test configuration constants."""

    def test_dataset_name_is_string(self) -> None:
        """Test that DATASET_NAME is defined as a non-empty string."""
        assert isinstance(config.DATASET_NAME, str)
        assert len(config.DATASET_NAME) > 0

    def test_languages_list(self) -> None:
        """Test that LANGUAGES contains java, python, and pharo."""
        assert isinstance(config.LANGUAGES, list)
        assert "java" in config.LANGUAGES
        assert "python" in config.LANGUAGES
        assert "pharo" in config.LANGUAGES
        assert len(config.LANGUAGES) == 3

    def test_feature_types_list(self) -> None:
        """Test that FEATURE_TYPES contains 'embeddings'."""
        assert isinstance(config.FEATURE_TYPES, list)
        assert "embeddings" in config.FEATURE_TYPES

    def test_labels_structure(self) -> None:
        """Test that LABELS dictionary contains java, python, and pharo."""
        assert isinstance(config.LABELS, dict)
        assert "java" in config.LABELS
        assert "python" in config.LABELS
        assert "pharo" in config.LABELS

    def test_labels_java(self) -> None:
        """Test Java labels contain 7 categories."""
        java_labels = config.LABELS["java"]
        assert isinstance(java_labels, list)
        assert len(java_labels) == 7
        assert "summary" in java_labels
        assert "Ownership" in java_labels
        assert "Expand" in java_labels
        assert "usage" in java_labels
        assert "Pointer" in java_labels
        assert "deprecation" in java_labels
        assert "rational" in java_labels

    def test_labels_python(self) -> None:
        """Test Python labels contain 5 categories."""
        python_labels = config.LABELS["python"]
        assert isinstance(python_labels, list)
        assert len(python_labels) == 5
        assert "Summary" in python_labels
        assert "Usage" in python_labels
        assert "Parameters" in python_labels
        assert "DevelopmentNotes" in python_labels
        assert "Expand" in python_labels

    def test_labels_pharo(self) -> None:
        """Test Pharo labels contain 6 categories."""
        pharo_labels = config.LABELS["pharo"]
        assert isinstance(pharo_labels, list)
        assert len(pharo_labels) == 6
        assert "Intent" in pharo_labels
        assert "Example" in pharo_labels
        assert "Responsibilities" in pharo_labels
        assert "Keyimplementationpoints" in pharo_labels
        assert "Keymessages" in pharo_labels
        assert "Collaborators" in pharo_labels

    def test_seed_constant(self) -> None:
        """Test that SEED is an integer equal to 42."""
        assert isinstance(config.SEED, int)
        assert config.SEED == 42

    def test_optuna_config(self) -> None:
        """Test Optuna configuration constants are positive integers."""
        assert isinstance(config.OPTUNA_CROSS_VALIDATION_FOLDS, int)
        assert config.OPTUNA_CROSS_VALIDATION_FOLDS > 0
        assert isinstance(config.OPTUNA_TRIALS, int)
        assert config.OPTUNA_TRIALS > 0

    def test_sentence_transformer_models(self) -> None:
        """Test that SENTENCE_TRANSFORMER_MODELS is a non-empty dictionary."""
        assert isinstance(config.SENTENCE_TRANSFORMER_MODELS, dict)
        assert len(config.SENTENCE_TRANSFORMER_MODELS) > 0
        # Check that values are valid HF model identifiers
        for key, value in config.SENTENCE_TRANSFORMER_MODELS.items():
            assert isinstance(key, str)
            assert isinstance(value, str)
            assert "/" in value
