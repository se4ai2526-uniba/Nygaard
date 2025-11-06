"""Tests for dataset module.

This module tests the dataset downloading and preparation functionality,
ensuring that data is correctly fetched from HuggingFace Hub and saved
locally in the appropriate format.
"""

from unittest.mock import MagicMock, patch

import pandas as pd

from nygaardcodecommentclassification import config, dataset


class TestDatasetMain:
    """Test suite for dataset download and preparation functionality.

    These tests verify that:
    - Raw data directories are created correctly
    - Parquet files are saved for all dataset splits
    - Correct dataset is loaded from HuggingFace Hub
    - Data integrity is maintained during the save process

    Mock Strategy:
    - `load_dataset` is mocked to avoid actual network calls to HuggingFace
    - This makes tests fast, deterministic, and independent of network
    """

    @patch("nygaardcodecommentclassification.dataset.load_dataset")
    def test_main_creates_raw_data_dir(self, mock_load_dataset, temp_data_dir, monkeypatch_config):
        """Test that main() creates the raw data directory if it doesn't exist.

        Args:
            mock_load_dataset: Mocked HuggingFace load_dataset function
            temp_data_dir: Temporary directory fixture for testing
            monkeypatch: Pytest fixture for patching config values

        Verifies:
            - Raw data directory is created
            - Directory structure is correct
        """
        # Mock the dataset
        mock_split = MagicMock()
        mock_split.to_pandas.return_value = pd.DataFrame({"combo": ["test"], "labels": [[1, 0]]})
        mock_ds = {"test": mock_split}
        mock_load_dataset.return_value = mock_ds

        dataset.main()

        assert config.RAW_DATA_DIR.exists()

    @patch("nygaardcodecommentclassification.dataset.load_dataset")
    def test_main_saves_parquet_files(self, mock_load_dataset, temp_data_dir, monkeypatch_config):
        """Test that main() saves parquet files for each dataset split.

        Args:
            mock_load_dataset: Mocked load_dataset to return controlled test data
            temp_data_dir: Temporary directory for file operations
            monkeypatch: For patching configuration paths

        Verifies:
            - Parquet files are created for train and test splits
            - File naming convention is followed correctly
            - Multiple splits are handled properly
        """
        # Mock the dataset with multiple splits
        mock_split_train = MagicMock()
        mock_split_train.to_pandas.return_value = pd.DataFrame(
            {"combo": ["train comment"], "labels": [[1, 0, 1]]}
        )

        mock_split_test = MagicMock()
        mock_split_test.to_pandas.return_value = pd.DataFrame(
            {"combo": ["test comment"], "labels": [[0, 1, 0]]}
        )

        mock_ds = {"java_train": mock_split_train, "java_test": mock_split_test}
        mock_load_dataset.return_value = mock_ds

        dataset.main()

        # Check that parquet files were created
        assert (config.RAW_DATA_DIR / "java_train-00000-of-00001.parquet").exists()
        assert (config.RAW_DATA_DIR / "java_test-00000-of-00001.parquet").exists()

    @patch("nygaardcodecommentclassification.dataset.load_dataset")
    def test_main_loads_correct_dataset(
        self, mock_load_dataset, temp_data_dir, monkeypatch_config
    ):
        """Test that main() loads the correct dataset from HuggingFace Hub.

        Args:
            mock_load_dataset: Mocked function to verify correct arguments
            temp_data_dir: Temporary directory fixture
            monkeypatch: For configuration patching

        Verifies:
            - Correct dataset name from config is used
            - load_dataset is called with appropriate parameters
        """
        mock_split = MagicMock()
        mock_split.to_pandas.return_value = pd.DataFrame({"combo": ["test"], "labels": [[1]]})
        mock_ds = {"test": mock_split}
        mock_load_dataset.return_value = mock_ds

        dataset.main()

        # Verify load_dataset was called with the correct dataset name
        mock_load_dataset.assert_called_once_with(config.DATASET_NAME)

    @patch("nygaardcodecommentclassification.dataset.load_dataset")
    def test_main_handles_multiple_splits(
        self, mock_load_dataset, temp_data_dir, monkeypatch_config
    ):
        """Test that main() correctly handles all dataset splits for multiple languages.

        Args:
            mock_load_dataset: Mocked to return multi-language, multi-split data
            temp_data_dir: Temporary directory for testing
            monkeypatch: Configuration patching fixture

        Verifies:
            - All language splits (Java, Python, Pharo) are processed
            - Both train and test splits are created
            - Files exist with correct naming convention
        """

        # Create mock splits for all languages
        splits = {}
        for lang in ["java", "python", "pharo"]:
            for split_type in ["train", "test"]:
                split_name = f"{lang}_{split_type}"
                mock_split = MagicMock()
                mock_split.to_pandas.return_value = pd.DataFrame(
                    {"combo": [f"{split_name} comment"], "labels": [[1, 0]]}
                )
                splits[split_name] = mock_split

        mock_load_dataset.return_value = splits
        dataset.main()

        # Verify all files were created
        for split_name in splits.keys():
            expected_file = config.RAW_DATA_DIR / f"{split_name}-00000-of-00001.parquet"
            assert expected_file.exists(), f"Expected file {expected_file} not found"

    @patch("nygaardcodecommentclassification.dataset.load_dataset")
    def test_main_parquet_content(self, mock_load_dataset, temp_data_dir, monkeypatch_config):
        """Test that saved parquet files preserve data integrity.

        Args:
            mock_load_dataset: Mocked to return known test data
            temp_data_dir: Temporary directory for file I/O
            monkeypatch: Configuration patching

        Verifies:
            - Data shape is preserved after save/load
            - Column names are maintained correctly
            - Actual data values match the original
        """
        test_data = pd.DataFrame(
            {
                "combo": ["comment 1", "comment 2"],
                "labels": [[1, 0, 1], [0, 1, 0]],
            }
        )

        mock_split = MagicMock()
        mock_split.to_pandas.return_value = test_data
        mock_load_dataset.return_value = {"test_split": mock_split}

        dataset.main()

        # Read the saved file and verify content
        saved_file = config.RAW_DATA_DIR / "test_split-00000-of-00001.parquet"
        loaded_data = pd.read_parquet(saved_file)

        assert loaded_data.shape == test_data.shape
        assert list(loaded_data.columns) == list(test_data.columns)
        assert loaded_data["combo"].tolist() == test_data["combo"].tolist()
