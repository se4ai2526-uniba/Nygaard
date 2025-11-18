"""Tests for dataset module.

This module tests the dataset downloading, preparation, and cleaning functionality,
ensuring that data is correctly fetched from HuggingFace Hub, saved locally,
and processed through various cleaning pipelines.

Available Test Classes
----------------------
TestDatasetMain
    Tests for dataset download and preparation from HuggingFace Hub.
TestSaveDataset
    Tests for saving processed datasets to disk.
TestSquashConflictingLabels
    Tests for merging samples with conflicting label annotations.
TestRemoveDuplicateCombos
    Tests for duplicate sample removal.
TestRemoveShortComments
    Tests for filtering comments below minimum length.
TestCleanWhitespaceInComments
    Tests for whitespace normalization in comment text.
TestCleanComboWhitespaceSingle
    Tests for whitespace cleaning in combo field (single sample).
TestRemoveJavaExtensionSingle
    Tests for .java file extension removal (single sample).
TestCleanWhitespaceInCombo
    Tests for whitespace cleaning in combo field (batch).
TestRemoveJavaExtension
    Tests for .java file extension removal (batch).
TestCleanDataset
    Tests for complete dataset cleaning pipeline.
TestCleanCommand
    Tests for the main clean command orchestration.

Mock Strategy
-------------
- load_dataset is mocked to avoid actual network calls to HuggingFace
- This makes tests fast, deterministic, and independent of network
"""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd

from nygaardcodecommentclassification import config, dataset


class TestDatasetMain:
    """Test dataset download and preparation functionality.

    Note:
        Mocks load_dataset to avoid network calls to HuggingFace.
    """

    @patch("nygaardcodecommentclassification.dataset.load_dataset")
    def test_main_creates_raw_data_dir(
        self, mock_load_dataset: MagicMock, temp_data_dir: Path, monkeypatch_config: Any
    ) -> None:
        """Test that load_dataset_from_hf creates the raw data directory.

        Args:
            mock_load_dataset (MagicMock): Mocked HuggingFace load_dataset.
            temp_data_dir (Path): Temporary directory fixture.
            monkeypatch_config: Pytest fixture for patching config.
        """
        # Mock the dataset
        mock_split = MagicMock()
        mock_split.to_pandas.return_value = pd.DataFrame({"combo": ["test"], "labels": [[1, 0]]})
        mock_ds = {"test": mock_split}
        mock_load_dataset.return_value = mock_ds

        dataset.load_dataset_from_hf()

        assert config.RAW_DATA_DIR.exists()

    @patch("nygaardcodecommentclassification.dataset.load_dataset")
    def test_main_saves_parquet_files(
        self, mock_load_dataset: MagicMock, temp_data_dir: Path, monkeypatch_config: Any
    ) -> None:
        """Test that load_dataset_from_hf saves parquet files for each split.

        Args:
            mock_load_dataset (MagicMock): Mocked load_dataset.
            temp_data_dir (Path): Temporary directory.
            monkeypatch_config: For patching configuration.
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

        dataset.load_dataset_from_hf()

        # Check that parquet files were created
        assert (config.RAW_DATA_DIR / "java_train-00000-of-00001.parquet").exists()
        assert (config.RAW_DATA_DIR / "java_test-00000-of-00001.parquet").exists()

    @patch("nygaardcodecommentclassification.dataset.load_dataset")
    def test_main_loads_correct_dataset(
        self, mock_load_dataset: MagicMock, temp_data_dir: Path, monkeypatch_config: Any
    ) -> None:
        """Test that load_dataset_from_hf loads correct dataset from HuggingFace Hub.

        Args:
            mock_load_dataset (MagicMock): Mocked function.
            temp_data_dir (Path): Temporary directory.
            monkeypatch_config: For configuration patching.
        """
        mock_split = MagicMock()
        mock_split.to_pandas.return_value = pd.DataFrame({"combo": ["test"], "labels": [[1]]})
        mock_ds = {"test": mock_split}
        mock_load_dataset.return_value = mock_ds

        dataset.load_dataset_from_hf()

        # Verify load_dataset was called with the correct dataset name
        mock_load_dataset.assert_called_once_with(config.DATASET_NAME)

    @patch("nygaardcodecommentclassification.dataset.load_dataset")
    def test_main_handles_multiple_splits(
        self, mock_load_dataset: MagicMock, temp_data_dir: Path, monkeypatch_config: Any
    ) -> None:
        """Test that load_dataset_from_hf correctly handles all dataset splits.

        Args:
            mock_load_dataset (MagicMock): Mocked to return multi-language data.
            temp_data_dir (Path): Temporary directory.
            monkeypatch_config: Configuration patching.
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
        dataset.load_dataset_from_hf()

        # Verify all files were created
        for split_name in splits.keys():
            expected_file = config.RAW_DATA_DIR / f"{split_name}-00000-of-00001.parquet"
            assert expected_file.exists(), f"Expected file {expected_file} not found"

    @patch("nygaardcodecommentclassification.dataset.load_dataset")
    def test_main_parquet_content(
        self, mock_load_dataset: MagicMock, temp_data_dir: Path, monkeypatch_config: Any
    ) -> None:
        """Test that saved parquet files preserve data integrity.

        Args:
            mock_load_dataset (MagicMock): Mocked to return known test data.
            temp_data_dir (Path): Temporary directory for file I/O.
            monkeypatch_config: Configuration patching.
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

        dataset.load_dataset_from_hf()

        # Read the saved file and verify content
        saved_file = config.RAW_DATA_DIR / "test_split-00000-of-00001.parquet"
        loaded_data = pd.read_parquet(saved_file)

        assert loaded_data.shape == test_data.shape
        assert list(loaded_data.columns) == list(test_data.columns)
        assert loaded_data["combo"].tolist() == test_data["combo"].tolist()


class TestSaveDataset:
    """Test suite for save_dataset function."""

    def test_save_dataset_creates_directory(
        self, temp_data_dir: Path, monkeypatch_config: Any
    ) -> None:
        """Test that save_dataset creates the interim directory if it doesn't exist."""
        test_data = pd.DataFrame({"combo": ["test"], "labels": [[1, 0]]})

        dataset.save_dataset(test_data, "test_split")

        assert config.INTERIM_DATA_DIR.exists()

    def test_save_dataset_saves_parquet(
        self, temp_data_dir: Path, monkeypatch_config: Any
    ) -> None:
        """Test that save_dataset correctly saves a parquet file."""
        test_data = pd.DataFrame({"combo": ["comment 1", "comment 2"], "labels": [[1, 0], [0, 1]]})

        dataset.save_dataset(test_data, "java_train")

        expected_file = config.INTERIM_DATA_DIR / "java_train-cleaned-00000-of-00001.parquet"
        assert expected_file.exists()

        loaded_data = pd.read_parquet(expected_file)
        assert loaded_data.shape == test_data.shape
        assert loaded_data["combo"].tolist() == test_data["combo"].tolist()


class TestSquashConflictingLabels:
    """Test suite for squash_conflicting_labels function."""

    def test_squash_conflicting_labels_merges_conflicts(self) -> None:
        """Test that conflicting labels are merged correctly."""
        test_data = pd.DataFrame(
            {
                "combo": ["duplicate", "duplicate", "unique"],
                "labels": [[1, 0, 0], [0, 1, 0], [1, 1, 0]],
            }
        )

        result = dataset.squash_conflicting_labels(test_data, "test", "", "")

        # Should have 2 rows: one merged, one unique
        assert len(result) == 2

        # Find the merged row
        merged_row = result[result["combo"] == "duplicate"]
        assert len(merged_row) == 1
        # Merged labels should be [1, 1, 0] (logical OR)
        import numpy as np

        assert np.array_equal(merged_row.iloc[0]["labels"], [1, 1, 0])

    def test_squash_no_conflicts(self) -> None:
        """Test that datasets without conflicts are unchanged."""
        test_data = pd.DataFrame(
            {"combo": ["unique1", "unique2", "unique3"], "labels": [[1, 0], [0, 1], [1, 1]]}
        )

        result = dataset.squash_conflicting_labels(test_data, "test", "", "")

        assert len(result) == len(test_data)
        assert result["combo"].tolist() == test_data["combo"].tolist()

    def test_squash_same_labels_not_squashed(self) -> None:
        """Test that duplicate combos with same labels are not squashed."""
        test_data = pd.DataFrame(
            {"combo": ["duplicate", "duplicate"], "labels": [[1, 0, 0], [1, 0, 0]]}
        )

        result = dataset.squash_conflicting_labels(test_data, "test", "", "")

        # Should still have 2 rows since labels are identical
        assert len(result) == 2


class TestRemoveDuplicateCombos:
    """Test suite for remove_duplicate_combos function."""

    def test_remove_duplicate_combos_keeps_first(self) -> None:
        """Test that only the first occurrence is kept."""
        test_data = pd.DataFrame(
            {
                "combo": ["dup", "dup", "unique"],
                "comment_sentence": ["first", "second", "third"],
                "labels": [[1, 0], [0, 1], [1, 1]],
            }
        )

        result = dataset.remove_duplicate_combos(test_data, "test", "", "")

        assert len(result) == 2
        assert result["combo"].tolist() == ["dup", "unique"]
        # First occurrence should be kept
        assert result[result["combo"] == "dup"].iloc[0]["comment_sentence"] == "first"

    def test_remove_duplicates_all_unique(self) -> None:
        """Test dataset with no duplicates remains unchanged."""
        test_data = pd.DataFrame({"combo": ["a", "b", "c"], "labels": [[1, 0], [0, 1], [1, 1]]})

        result = dataset.remove_duplicate_combos(test_data, "test", "", "")

        assert len(result) == 3
        assert result["combo"].tolist() == test_data["combo"].tolist()


class TestRemoveShortComments:
    """Test suite for remove_short_comments function."""

    def test_remove_short_comments_default_min_length(self) -> None:
        """Test that comments shorter than 5 characters are removed."""
        test_data = pd.DataFrame(
            {
                "comment_sentence": ["ab", "abcde", "abcdef", "a"],
                "combo": ["c1", "c2", "c3", "c4"],
                "labels": [[1], [1], [1], [1]],
            }
        )

        result = dataset.remove_short_comments(test_data, "test", "", "")

        assert len(result) == 2
        assert result["comment_sentence"].tolist() == ["abcde", "abcdef"]

    def test_remove_short_comments_custom_min_length(self) -> None:
        """Test with custom minimum length."""
        test_data = pd.DataFrame(
            {
                "comment_sentence": ["a", "abc", "abcdefgh"],
                "combo": ["c1", "c2", "c3"],
                "labels": [[1], [1], [1]],
            }
        )

        result = dataset.remove_short_comments(test_data, "test", "", "", min_length=4)

        assert len(result) == 1
        assert result["comment_sentence"].tolist() == ["abcdefgh"]


class TestCleanWhitespaceInComments:
    """Test suite for clean_whitespace_in_comments function."""

    def test_clean_multiple_spaces(self) -> None:
        """Test that multiple spaces are reduced to single space."""
        test_data = pd.DataFrame(
            {
                "comment_sentence": ["a  b   c", "normal text", "  leading"],
                "labels": [[1], [1], [1]],
            }
        )

        result = dataset.clean_whitespace_in_comments(test_data, "test", "", "")

        assert result["comment_sentence"].tolist() == ["a b c", "normal text", "leading"]

    def test_clean_leading_trailing_whitespace(self) -> None:
        """Test removal of leading and trailing whitespace."""
        test_data = pd.DataFrame(
            {
                "comment_sentence": ["  text  ", "\ttext\t", "  \n text \n  "],
                "labels": [[1], [1], [1]],
            }
        )

        result = dataset.clean_whitespace_in_comments(test_data, "test", "", "")

        assert result["comment_sentence"].tolist() == ["text", "text", "text"]


class TestCleanComboWhitespaceSingle:
    """Test suite for clean_combo_whitespace_single function."""

    def test_clean_tabs_to_spaces(self) -> None:
        """Test that tabs are converted to spaces."""
        result = dataset.clean_combo_whitespace_single("text\twith\ttabs")
        assert "\t" not in result
        assert result == "text with tabs"

    def test_clean_multiple_newlines(self) -> None:
        """Test that multiple consecutive newlines are handled."""
        result = dataset.clean_combo_whitespace_single("line1\n\n\nline2")
        assert result == "line1\nline2"

    def test_clean_mixed_whitespace(self) -> None:
        """Test cleaning of mixed whitespace issues."""
        result = dataset.clean_combo_whitespace_single("  line1  \n\t  line2  \n  ")
        assert result == "line1\nline2"

    def test_clean_empty_string(self) -> None:
        """Test handling of empty string."""
        result = dataset.clean_combo_whitespace_single("")
        assert result == ""

    def test_clean_none_value(self) -> None:
        """Test handling of None value."""
        result = dataset.clean_combo_whitespace_single(None)
        assert result is None


class TestRemoveJavaExtensionSingle:
    """Test suite for remove_java_extension_single function."""

    def test_remove_java_extension(self) -> None:
        """Test that .java extension is removed."""
        result = dataset.remove_java_extension_single("MyClass.java")
        assert result == "MyClass"

    def test_no_java_extension(self) -> None:
        """Test that strings without .java are unchanged."""
        result = dataset.remove_java_extension_single("MyClass.py")
        assert result == "MyClass.py"

    def test_java_in_middle(self) -> None:
        """Test that .java in middle of string is not removed."""
        result = dataset.remove_java_extension_single("java.test.java")
        assert result == "java.test"

    def test_empty_string(self) -> None:
        """Test handling of empty string."""
        result = dataset.remove_java_extension_single("")
        assert result == ""


class TestCleanWhitespaceInCombo:
    """Test suite for clean_whitespace_in_combo function."""

    def test_clean_combo_whitespace(self) -> None:
        """Test that combo column whitespace is cleaned."""
        test_data = pd.DataFrame(
            {
                "combo": ["text  with   spaces", "normal\ttext", "  leading"],
                "labels": [[1], [1], [1]],
            }
        )

        result = dataset.clean_whitespace_in_combo(test_data, "test", "", "")

        assert "  " not in result["combo"].iloc[0]
        assert "\t" not in result["combo"].iloc[1]

    def test_missing_combo_column(self) -> None:
        """Test handling when combo column is missing."""
        test_data = pd.DataFrame({"other_column": ["a", "b", "c"], "labels": [[1], [1], [1]]})

        result = dataset.clean_whitespace_in_combo(test_data, "test", "", "")

        # Should return unchanged
        assert "combo" not in result.columns


class TestRemoveJavaExtension:
    """Test suite for remove_java_extension function."""

    def test_remove_java_extension_java_split(self) -> None:
        """Test that .java extension is removed for Java splits."""
        test_data = pd.DataFrame(
            {"combo": ["Class1.java", "Class2.java", "Class3"], "labels": [[1], [1], [1]]}
        )

        result = dataset.remove_java_extension(test_data, "java_train", "", "")

        assert result["combo"].tolist() == ["Class1", "Class2", "Class3"]

    def test_no_removal_python_split(self) -> None:
        """Test that .java extension is NOT removed for Python splits."""
        test_data = pd.DataFrame({"combo": ["file.java", "file.py"], "labels": [[1], [1]]})

        result = dataset.remove_java_extension(test_data, "python_train", "", "")

        # Should remain unchanged for Python
        assert result["combo"].tolist() == ["file.java", "file.py"]

    def test_no_removal_pharo_split(self) -> None:
        """Test that .java extension is NOT removed for Pharo splits."""
        test_data = pd.DataFrame({"combo": ["file.java"], "labels": [[1]]})

        result = dataset.remove_java_extension(test_data, "pharo_test", "", "")

        assert result["combo"].tolist() == ["file.java"]


class TestCleanDataset:
    """Test suite for clean_dataset function."""

    def test_clean_dataset_applies_all_steps(self) -> None:
        """Test that clean_dataset applies all cleaning steps in sequence."""
        # Create data with various issues
        test_data_java = pd.DataFrame(
            {
                "combo": ["Class.java", "Class.java", "Short.java", "  Spaces.java  "],
                "comment_sentence": ["comment 1", "comment 2", "ab", "comment 4"],
                "labels": [[1, 0], [1, 0], [0, 1], [1, 1]],
            }
        )

        test_data_python = pd.DataFrame(
            {
                "combo": ["file", "file"],
                "comment_sentence": ["python comment", "python comment"],
                "labels": [[1], [1]],
            }
        )

        result = dataset.clean_dataset([test_data_java, test_data_python])

        assert len(result) == 2
        # Java data should have removed duplicates and short comments
        assert len(result[0]) < len(test_data_java)
        # Python data should have removed duplicates
        assert len(result[1]) < len(test_data_python)


class TestCleanCommand:
    """Test suite for clean_command function."""

    @patch("nygaardcodecommentclassification.dataset.pd.read_parquet")
    @patch("nygaardcodecommentclassification.dataset.save_dataset")
    @patch("nygaardcodecommentclassification.dataset.clean_dataset")
    def test_clean_command_loads_all_splits(
        self,
        mock_clean: MagicMock,
        mock_save: MagicMock,
        mock_read_parquet: MagicMock,
        temp_data_dir: Path,
        monkeypatch_config: Any,
    ) -> None:
        """Test that clean_command loads all expected splits."""
        # Create dummy parquet files
        for split_name in config.LANGUAGES_SPLITS:
            split_file = config.RAW_DATA_DIR / f"{split_name}-00000-of-00001.parquet"
            split_file.parent.mkdir(parents=True, exist_ok=True)
            split_file.touch()

        # Mock data
        mock_df = pd.DataFrame(
            {"combo": ["test"], "comment_sentence": ["comment"], "labels": [[1, 0]]}
        )
        mock_read_parquet.return_value = mock_df
        mock_clean.return_value = [mock_df] * len(config.LANGUAGES_SPLITS)

        dataset.clean_command()

        # Should have been called for each split
        assert mock_read_parquet.call_count == len(config.LANGUAGES_SPLITS)
        mock_clean.assert_called_once()
        assert mock_save.call_count == len(config.LANGUAGES_SPLITS)
