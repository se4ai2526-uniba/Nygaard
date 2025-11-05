"""Tests for configuration module."""

from pathlib import Path

from nygaardcodecommentclassification import config


class TestConfigPaths:
    """Test configuration path definitions."""

    def test_proj_root_exists(self):
        """Test that PROJ_ROOT is defined and is a Path object."""
        assert isinstance(config.PROJ_ROOT, Path)

    def test_data_dir_is_path(self):
        """Test that DATA_DIR is a Path object."""
        assert isinstance(config.DATA_DIR, Path)

    def test_models_dir_is_path(self):
        """Test that MODELS_DIR is a Path object."""
        assert isinstance(config.MODELS_DIR, Path)

    def test_reports_dir_is_path(self):
        """Test that REPORTS_DIR is a Path object."""
        assert isinstance(config.REPORTS_DIR, Path)

    def test_raw_data_dir_relative_to_data_dir(self):
        """Test that RAW_DATA_DIR is under DATA_DIR."""
        assert config.RAW_DATA_DIR.parent == config.DATA_DIR

    def test_processed_data_dir_relative_to_data_dir(self):
        """Test that PROCESSED_DATA_DIR is under DATA_DIR."""
        assert config.PROCESSED_DATA_DIR.parent == config.DATA_DIR


