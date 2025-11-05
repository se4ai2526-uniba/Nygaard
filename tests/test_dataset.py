"""Tests for dataset module."""

from unittest.mock import MagicMock, patch

import pandas as pd

from nygaardcodecommentclassification import dataset


class TestDatasetMain:
    """Test the dataset download functionality."""

    @patch("nygaardcodecommentclassification.dataset.load_dataset")
    def test_main_creates_raw_data_dir(self, mock_load_dataset, temp_data_dir, monkeypatch):
        """Test that main() creates the raw data directory."""
        monkeypatch.setattr("nygaardcodecommentclassification.dataset.RAW_DATA_DIR", temp_data_dir / "raw")
        
        # Mock the dataset
        mock_split = MagicMock()
        mock_split.to_pandas.return_value = pd.DataFrame({"combo": ["test"], "labels": [[1, 0]]})
        mock_ds = {"test": mock_split}
        mock_load_dataset.return_value = mock_ds

        dataset.main()

        assert (temp_data_dir / "raw").exists()

    @patch("nygaardcodecommentclassification.dataset.load_dataset")
    def test_main_saves_parquet_files(self, mock_load_dataset, temp_data_dir, monkeypatch):
        """Test that main() saves parquet files for each split."""
        raw_dir = temp_data_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr("nygaardcodecommentclassification.dataset.RAW_DATA_DIR", raw_dir)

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
        assert (raw_dir / "java_train-00000-of-00001.parquet").exists()
        assert (raw_dir / "java_test-00000-of-00001.parquet").exists()

    @patch("nygaardcodecommentclassification.dataset.load_dataset")
    def test_main_loads_correct_dataset(self, mock_load_dataset, temp_data_dir, monkeypatch):
        """Test that main() loads the correct dataset from config."""
        monkeypatch.setattr("nygaardcodecommentclassification.dataset.RAW_DATA_DIR", temp_data_dir / "raw")
        
        mock_split = MagicMock()
        mock_split.to_pandas.return_value = pd.DataFrame({"combo": ["test"], "labels": [[1]]})
        mock_ds = {"test": mock_split}
        mock_load_dataset.return_value = mock_ds

        dataset.main()

        # Verify load_dataset was called with the correct dataset name
        from nygaardcodecommentclassification.config import DATASET_NAME
        mock_load_dataset.assert_called_once_with(DATASET_NAME)

    @patch("nygaardcodecommentclassification.dataset.load_dataset")
    def test_main_handles_multiple_splits(self, mock_load_dataset, temp_data_dir, monkeypatch):
        """Test that main() handles all dataset splits correctly."""
        raw_dir = temp_data_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr("nygaardcodecommentclassification.dataset.RAW_DATA_DIR", raw_dir)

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
            expected_file = raw_dir / f"{split_name}-00000-of-00001.parquet"
            assert expected_file.exists(), f"Expected file {expected_file} not found"

    @patch("nygaardcodecommentclassification.dataset.load_dataset")
    def test_main_parquet_content(self, mock_load_dataset, temp_data_dir, monkeypatch):
        """Test that saved parquet files contain correct data."""
        raw_dir = temp_data_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr("nygaardcodecommentclassification.dataset.RAW_DATA_DIR", raw_dir)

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
        saved_file = raw_dir / "test_split-00000-of-00001.parquet"
        loaded_data = pd.read_parquet(saved_file)
        
        assert loaded_data.shape == test_data.shape
        assert list(loaded_data.columns) == list(test_data.columns)
        assert loaded_data["combo"].tolist() == test_data["combo"].tolist()
