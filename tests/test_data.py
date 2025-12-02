"""Data quality and integrity tests for the Nygaard dataset.

This module performs comprehensive data validation tests on the code comment
classification datasets across all supported languages (Java, Python, Pharo).
Tests are organized into several categories:

Test Categories
---------------
1. **Basic Data Quality**: Null values, empty strings, minimum lengths
2. **Schema Validation**: Label dimensions, binary values, data types
3. **Train-Test Consistency**: Column matching, label dimensions
4. **Deepchecks Integration**: NLP-specific data validation suite
5. **Advanced Quality Checks**: Duplicate detection, character validation,
   whitespace patterns, data leakage detection
"""

from collections import defaultdict
from difflib import SequenceMatcher
import re
from typing import Any

from deepchecks.nlp import TextData
from deepchecks.nlp.suites import data_integrity, train_test_validation
import numpy as np
import pandas as pd
import pytest


class TestBasicDataQuality:
    """Basic data quality tests for null values, empty strings, and minimum lengths."""

    @pytest.mark.parametrize(
        "dataset_key",
        ["java_train", "java_test", "python_train", "python_test", "pharo_train", "pharo_test"],
    )
    def test_no_null_comments(
        self, all_datasets: dict[str, pd.DataFrame], dataset_key: str
    ) -> None:
        """Test that 'combo' column has no null values.

        Args:
            all_datasets (dict): Dictionary mapping dataset keys to DataFrames.
            dataset_key (str): Key identifying the dataset.
        """
        if dataset_key not in all_datasets:
            pytest.skip(f"Dataset {dataset_key} not found")

        df = all_datasets[dataset_key]
        null_count = df["combo"].isnull().sum()

        assert null_count == 0, f"{dataset_key}: Found {null_count} null 'combo' values"

    @pytest.mark.parametrize(
        "dataset_key",
        ["java_train", "java_test", "python_train", "python_test", "pharo_train", "pharo_test"],
    )
    def test_no_empty_comments(
        self, all_datasets: dict[str, pd.DataFrame], dataset_key: str
    ) -> None:
        """Test that 'combo' column has no empty strings.

        Args:
            all_datasets (dict): Dictionary mapping dataset keys to DataFrames.
            dataset_key (str): Key identifying the dataset.
        """
        if dataset_key not in all_datasets:
            pytest.skip(f"Dataset {dataset_key} not found")

        df = all_datasets[dataset_key]
        empty_count = (df["combo"].str.strip() == "").sum()

        assert empty_count == 0, f"{dataset_key}: Found {empty_count} empty 'combo' values"

    @pytest.mark.parametrize(
        "dataset_key,min_length",
        [
            ("java_train", 10),
            ("java_test", 10),
            ("python_train", 10),
            ("python_test", 10),
            ("pharo_train", 10),
            ("pharo_test", 10),
        ],
    )
    def test_minimum_comment_length_on_combo(
        self, all_datasets: dict[str, pd.DataFrame], dataset_key: str, min_length: int
    ) -> None:
        """Test that comments meet minimum length requirement.

        Project-specific requirement: Comments should be at least 10 chars.
        While Deepchecks analyzes text length distribution, this enforces
        our specific business rule.

        Warning: Very short comments may not provide enough context.
        """
        if dataset_key not in all_datasets:
            pytest.skip(f"Dataset {dataset_key} not found")

        df = all_datasets[dataset_key]
        df["combo_length"] = df["combo"].fillna("").str.len()
        short_comments = (df["combo_length"] < min_length).sum()

        assert short_comments == 0, (
            f"{dataset_key}: Found {short_comments} comments shorter than {min_length} characters"
        )

    @pytest.mark.parametrize(
        "dataset_key,min_length",
        [
            ("java_train", 5),
            ("java_test", 5),
            ("python_train", 5),
            ("python_test", 5),
            ("pharo_train", 5),
            ("pharo_test", 5),
        ],
    )
    def test_minimum_comment_length_on_comment_sentence(
        self, all_datasets: dict[str, pd.DataFrame], dataset_key: str, min_length: int
    ) -> None:
        """Test that comments meet minimum length requirement.

        Note:
            Comments should be at least 5 characters.
        """
        if dataset_key not in all_datasets:
            pytest.skip(f"Dataset {dataset_key} not found")

        df = all_datasets[dataset_key]
        df["comment_sentence_length"] = df["comment_sentence"].fillna("").str.len()
        short_comments = (df["comment_sentence_length"] < min_length).sum()

        assert short_comments == 0, (
            f"{dataset_key}: Found {short_comments} comments shorter than {min_length} characters"
        )


class TestSchemaValidation:
    """Schema validation tests for label dimensions, binary values, and data types."""

    @pytest.mark.parametrize(
        "dataset_key,expected_num_labels",
        [
            ("java_train", 7),
            ("java_test", 7),
            ("python_train", 5),
            ("python_test", 5),
            ("pharo_train", 6),
            ("pharo_test", 6),
        ],
    )
    def test_label_dimensions(
        self, all_datasets: dict[str, pd.DataFrame], dataset_key: str, expected_num_labels: int
    ) -> None:
        """Test that labels have correct dimensions for the language.

        Args:
            all_datasets (dict): Dictionary of all loaded datasets.
            dataset_key (str): Dataset identifier.
            expected_num_labels (int): Expected number of label categories.

        Note:
            Java has 7 labels, Python has 5, Pharo has 6.
        """
        if dataset_key not in all_datasets:
            pytest.skip(f"Dataset {dataset_key} not found")

        df = all_datasets[dataset_key]
        labels = np.vstack(df["labels"].values)

        assert labels.shape[1] == expected_num_labels, (
            f"{dataset_key}: Expected {expected_num_labels} labels, got {labels.shape[1]}"
        )

    @pytest.mark.parametrize(
        "dataset_key",
        ["java_train", "java_test", "python_train", "python_test", "pharo_train", "pharo_test"],
    )
    def test_labels_are_binary(
        self, all_datasets: dict[str, pd.DataFrame], dataset_key: str
    ) -> None:
        """Test that all label values are 0 or 1.

        Note:
            Multi-label classification requires binary indicators.
        """
        if dataset_key not in all_datasets:
            pytest.skip(f"Dataset {dataset_key} not found")

        df = all_datasets[dataset_key]
        labels = np.vstack(df["labels"].values)

        unique_values = np.unique(labels)
        assert set(unique_values).issubset({0, 1}), (
            f"{dataset_key}: Labels should be 0 or 1, found: {unique_values}"
        )

    @pytest.mark.parametrize(
        "dataset_key",
        ["java_train", "java_test", "python_train", "python_test", "pharo_train", "pharo_test"],
    )
    def test_at_least_one_label_per_sample(
        self, all_datasets: dict[str, pd.DataFrame], dataset_key: str
    ) -> None:
        """Test that each sample has at least one active label.

        All-zero labels indicate missing annotations.
        This is a critical data quality check not covered by Deepchecks.
        """
        if dataset_key not in all_datasets:
            pytest.skip(f"Dataset {dataset_key} not found")

        df = all_datasets[dataset_key]
        labels = np.vstack(df["labels"].values)

        # Sum across label dimension - should be >= 1 for each sample
        labels_per_sample = labels.sum(axis=1)
        zero_label_samples = (labels_per_sample == 0).sum()

        assert zero_label_samples == 0, (
            f"{dataset_key}: {zero_label_samples} samples have no labels"
        )


class TestTrainTestConsistency:
    """Train-test consistency tests for column matching and label dimensions."""

    @pytest.mark.parametrize("language", ["java", "python", "pharo"])
    def test_train_test_columns_match(
        self, datasets_by_language: dict[str, dict[str, pd.DataFrame]], language: str
    ) -> None:
        """Test that train and test splits have identical columns.

        Critical: Ensures data pipeline consistency.
        This is a schema validation, not covered by Deepchecks.
        """
        train_df = datasets_by_language[language]["train"]
        test_df = datasets_by_language[language]["test"]

        if train_df is None or test_df is None:
            pytest.skip(f"{language}: train or test split not found")

        assert list(train_df.columns) == list(test_df.columns), (
            f"{language}: Train columns {train_df.columns.tolist()} != "
            f"Test columns {test_df.columns.tolist()}"
        )

    @pytest.mark.parametrize("language", ["java", "python", "pharo"])
    def test_train_test_label_dimensions_match(
        self, datasets_by_language: dict[str, dict[str, pd.DataFrame]], language: str
    ) -> None:
        """Test that train and test have same number of labels.

        Critical: Model trained on N labels must predict N labels.
        This is a schema validation, not covered by Deepchecks.
        """
        train_df = datasets_by_language[language]["train"]
        test_df = datasets_by_language[language]["test"]

        if train_df is None or test_df is None:
            pytest.skip(f"{language}: train or test split not found")

        train_labels = np.vstack(train_df["labels"].values)
        test_labels = np.vstack(test_df["labels"].values)

        assert train_labels.shape[1] == test_labels.shape[1], (
            f"{language}: Train has {train_labels.shape[1]} labels, "
            f"test has {test_labels.shape[1]} labels"
        )


class TestDeepchecks:
    """Deepchecks integration tests for NLP-specific data validation."""

    @pytest.mark.slow
    @pytest.mark.parametrize("language", ["java", "python", "pharo"])
    def test_deepchecks_train_test_validation(
        self, datasets_by_language: dict[str, dict[str, pd.DataFrame]], language: str
    ) -> None:
        """Run Deepchecks NLP train-test validation suite.

        Executes a comprehensive validation suite that checks for statistical
        differences and potential issues between train and test splits including:
        - Text property distribution (length, vocabulary, etc.)
        - Label distribution drift
        - Feature distribution shifts
        - Data quality metrics

        Note: Marked as slow due to computational overhead of statistical tests.

        Args:
            datasets_by_language (dict): Nested dict with train/test splits per language.
            language (str): Programming language to test ('java', 'python', 'pharo').

        Raises:
            AssertionError: If Deepchecks validation detects significant issues.
        """
        train_df = datasets_by_language[language]["train"]
        test_df = datasets_by_language[language]["test"]
        # Convert multi-label to single primary label for Deepchecks
        train_labels = np.vstack(train_df["labels"].values)
        test_labels = np.vstack(test_df["labels"].values)
        train_df = train_df.copy()
        test_df = test_df.copy()
        train_df["primary_label"] = train_labels.argmax(axis=1)
        test_df["primary_label"] = test_labels.argmax(axis=1)

        # Create TextData objects
        text_train = TextData(
            raw_text=train_df["combo"].tolist(),
            label=train_df["primary_label"].tolist(),
            task_type="text_classification",
        )

        text_test = TextData(
            raw_text=test_df["combo"].tolist(),
            label=test_df["primary_label"].tolist(),
            task_type="text_classification",
        )

        # Run validation suite
        suite = train_test_validation()
        result = suite.run(train_dataset=text_train, test_dataset=text_test)

        # Check if validation passed
        passed = result.passed()

        assert passed, f"{language}: Deepchecks validation found issues"


class TestDuplicatesAndConflicts:
    """Tests for duplicate detection and label conflicts."""

    @pytest.mark.parametrize(
        "dataset_key",
        ["java_train", "java_test", "python_train", "python_test", "pharo_train", "pharo_test"],
    )
    def test_no_duplicate_combo_values(
        self, all_datasets: dict[str, pd.DataFrame], dataset_key: str
    ) -> None:
        """Test that 'combo' column has no duplicate values.

        This test checks for exact duplicates in the 'combo' feature, which combines
        comment text with additional context. Duplicates can indicate:
        - Data collection errors (same sample included multiple times)
        - Copy-pasted comments across different code locations
        - Insufficient sample diversity
        - Potential data leakage if duplicates span train/test splits

        Example:
        If "class representing an unique ozone object. | OzoneObj.java" appears
        in rows 42 and 137, this test will detect it as a duplicate.

        Parameters
        ----------
        all_datasets : dict
            Dictionary of all loaded datasets
        dataset_key : str
            Key identifying the dataset to test (e.g., 'java_train', 'python_test')

        Raises:
        ------
        AssertionError
            If duplicate 'combo' values are found, with details about:
            - Total number of duplicates found
            - Number of unique values that are duplicated
            - Examples of duplicated values with their indices
        """
        if dataset_key not in all_datasets:
            pytest.skip(f"Dataset {dataset_key} not found")

        df = all_datasets[dataset_key]

        # Find duplicates in 'combo' column
        duplicates = df[df["combo"].duplicated(keep=False)]

        if len(duplicates) > 0:
            # Count unique duplicated values
            unique_duplicated_values = duplicates["combo"].nunique()
            total_duplicate_rows = len(duplicates)

            # Get examples of duplicates with their indices
            duplicate_examples = []
            for combo_value in duplicates["combo"].unique()[:5]:  # Show first 5 unique duplicates
                indices = df[df["combo"] == combo_value].index.tolist()
                duplicate_examples.append(
                    {
                        "value": combo_value[:100] + "..."
                        if len(combo_value) > 100
                        else combo_value,
                        "indices": indices,
                        "count": len(indices),
                    }
                )

            # Build error message
            message = (
                f"{dataset_key}: Found {total_duplicate_rows} duplicate rows "
                f"({unique_duplicated_values} unique duplicated values)\n"
            )
            message += "Examples of duplicated 'combo' values:\n"
            for example in duplicate_examples:
                message += (
                    f"  - Appears {example['count']} times at indices {example['indices']}\n"
                    f"    Value: '{example['value']}'\n"
                )

            assert False, message
        else:
            # Pass if no duplicates
            assert True

    @pytest.mark.parametrize(
        "dataset_key",
        ["java_train", "java_test", "python_train", "python_test", "pharo_train", "pharo_test"],
    )
    def test_no_identical_samples_with_different_labels(
        self, all_datasets: dict[str, pd.DataFrame], dataset_key: str
    ) -> None:
        """Test that identical 'combo' values don't have conflicting labels.

        This test detects label inconsistency where the same text has different
        annotations. This is a critical data quality issue that can:
        - Confuse the model during training
        - Indicate annotation errors or disagreement
        - Lead to poor model performance and unpredictable predictions
        - Suggest ambiguous or context-dependent classification

        Example:
        If "class representing an unique ozone object. | OzoneObj.java" appears twice:
        - Row 42: labels = [1, 0, 0, 0, 0, 0, 0] (category 0)
        - Row 137: labels = [0, 1, 0, 0, 0, 0, 0] (category 1)
        This is a labeling conflict that must be resolved.

        Parameters
        ----------
        all_datasets : dict
            Dictionary of all loaded datasets
        dataset_key : str
            Key identifying the dataset to test

        Raises:
        ------
        AssertionError
            If identical samples with different labels are found, with details:
            - The duplicated text value
            - All unique label combinations for that text
            - Indices where each label combination appears
        """
        if dataset_key not in all_datasets:
            pytest.skip(f"Dataset {dataset_key} not found")

        df = all_datasets[dataset_key].copy()

        # Convert labels array to string for comparison
        df["labels_str"] = df["labels"].apply(
            lambda x: str(x.tolist()) if hasattr(x, "tolist") else str(x)
        )

        # Find duplicated combo values
        duplicated_combos = df[df["combo"].duplicated(keep=False)]["combo"].unique()

        conflicting_samples = []

        for combo_value in duplicated_combos:
            # Get all rows with this combo value
            matching_rows = df[df["combo"] == combo_value]

            # Check if labels differ
            unique_labels = matching_rows["labels_str"].unique()

            if len(unique_labels) > 1:
                # Found conflicting labels for identical text
                conflict_info = {
                    "combo_value": combo_value[:150] + "..."
                    if len(combo_value) > 150
                    else combo_value,
                    "num_occurrences": len(matching_rows),
                    "label_groups": [],
                }

                for label_str in unique_labels:
                    indices = matching_rows[
                        matching_rows["labels_str"] == label_str
                    ].index.tolist()
                    # Convert back to array for display
                    label_array = matching_rows[matching_rows["labels_str"] == label_str].iloc[0][
                        "labels"
                    ]
                    conflict_info["label_groups"].append(
                        {
                            "labels": label_array.tolist()
                            if hasattr(label_array, "tolist")
                            else label_array,
                            "indices": indices,
                            "count": len(indices),
                        }
                    )

                conflicting_samples.append(conflict_info)

        if conflicting_samples:
            message = (
                f"{dataset_key}: Found {len(conflicting_samples)} identical samples "
                f"with conflicting labels\n\n"
            )

            for i, conflict in enumerate(conflicting_samples[:5], 1):  # Show first 5
                message += f"Conflict {i}:\n"
                message += f"  Text: '{conflict['combo_value']}'\n"
                message += f"  Total occurrences: {conflict['num_occurrences']}\n"
                message += f"  Different label assignments:\n"

                for j, group in enumerate(conflict["label_groups"], 1):
                    message += (
                        f"    {j}. Labels {group['labels']} appears {group['count']} time(s) "
                        f"at indices {group['indices']}\n"
                    )
                message += "\n"

            if len(conflicting_samples) > 5:
                message += f"... and {len(conflicting_samples) - 5} more conflicts\n"

            assert False, message
        else:
            # Pass if no conflicts
            assert True

    @pytest.mark.parametrize("language", ["java", "python", "pharo"])
    def test_train_test_leakage(
        self, datasets_by_language: dict[str, dict[str, pd.DataFrame]], language: str
    ) -> None:
        """Test for data leakage between train and test splits.

        This test checks if identical 'combo' values appear in both training
        and test sets, which is a critical data leakage issue that can:
        - Artificially inflate model performance metrics
        - Lead to overfitting on test data
        - Produce misleading evaluation results
        - Invalidate the entire train/test split

        Data leakage is one of the most serious issues in ML pipelines, as it
        makes the test set no longer independent, compromising the reliability
        of all reported metrics.

        Example:
            If "class representing an unique ozone object. | OzoneObj.java" appears
            in both java_train (index 42) and java_test (index 15), the model will
            have already seen this exact sample during training, making test
            evaluation on it meaningless.

        Args:
            datasets_by_language (dict): Dictionary containing train and test
            datasets for each language.
            language (str): Programming language to test ('java', 'python', 'pharo').

        Raises:
            AssertionError: If data leakage is detected, with detailed information
            about leaked samples.
            pytest.skip: If train or test split not found.

        Note:
            This test is critical and should never be ignored if it fails.
            Leakage must be resolved before any model training or evaluation.
        """
        train_df = datasets_by_language[language]["train"]
        test_df = datasets_by_language[language]["test"]

        if train_df is None or test_df is None:
            pytest.skip(f"{language}: train or test split not found")

        # Get unique combo values from each split
        train_combos = set(train_df["combo"].fillna(""))
        test_combos = set(test_df["combo"].fillna(""))

        # Find intersection (leaked samples)
        leaked_combos = train_combos & test_combos

        if leaked_combos:
            # Get details about leaked samples
            leakage_details = []

            for combo_value in list(leaked_combos)[:10]:  # Show first 10 leaked samples
                train_indices = train_df[train_df["combo"] == combo_value].index.tolist()
                test_indices = test_df[test_df["combo"] == combo_value].index.tolist()

                leakage_details.append(
                    {
                        "combo": combo_value[:150] + "..."
                        if len(combo_value) > 150
                        else combo_value,
                        "train_indices": train_indices,
                        "test_indices": test_indices,
                        "train_count": len(train_indices),
                        "test_count": len(test_indices),
                    }
                )

            message = (
                f"{language}: CRITICAL - Found {len(leaked_combos)} identical samples "
                f"in both train and test sets (DATA LEAKAGE)\n\n"
            )
            message += (
                "This means the model will be tested on data it has seen during training!\n\n"
            )
            message += "Leaked samples:\n"

            for i, leak in enumerate(leakage_details, 1):
                message += (
                    f"{i}. Appears {leak['train_count']} time(s) in train "
                    f"(indices: {leak['train_indices']}) and "
                    f"{leak['test_count']} time(s) in test (indices: {leak['test_indices']})\n"
                    f"   Text: '{leak['combo']}'\n\n"
                )

            if len(leaked_combos) > 10:
                message += f"... and {len(leaked_combos) - 10} more leaked samples\n\n"

            message += (
                f"RESOLUTION REQUIRED:\n"
                f"- Remove duplicates from train or test set\n"
                f"- Re-split the data ensuring no overlap\n"
                f"- Verify data collection process\n"
            )

            assert False, message
        else:
            # Pass if no leakage detected
            assert True


class TestCharacterAndPatternValidation:
    """Tests for character-level and pattern validation."""

    @pytest.mark.parametrize(
        "dataset_key,min_ngram_length,min_substring_ratio",
        [
            ("java_train", 5, 0.3),
            ("java_test", 5, 0.3),
            ("python_train", 5, 0.3),
            ("python_test", 5, 0.3),
            ("pharo_train", 5, 0.3),
            ("pharo_test", 5, 0.3),
        ],
    )
    def test_frequent_character_substrings(
        self,
        all_datasets: dict[str, pd.DataFrame],
        dataset_key: str,
        min_ngram_length: int,
        min_substring_ratio: float,
    ) -> None:
        """Test for frequent character-level substrings in the dataset.

        This test identifies repetitive character sequences (n-grams) that appear
        frequently across the dataset. Unlike word-level n-grams, this operates on
        raw character sequences, which can detect:
        - Copy-pasted code snippets or boilerplate text
        - Template comments (e.g., "TODO: ", "FIXME: ")
        - File paths or URLs repeated across samples
        - Formatting artifacts or encoding issues

        Example:
        If the text "class representing an unique ozone object. | OzoneObj.java" appears
        in multiple samples, and min_ngram_length=5, it will detect substrings like:
        - "class" (5 chars)
        - "class " (6 chars)
        - "class r" (7 chars)
        - etc.

        Parameters
        ----------
        all_datasets : dict
            Dictionary of all loaded datasets
        dataset_key : str
            Key identifying the dataset to test
        min_ngram_length : int, default=5
            Minimum length of character n-grams to extract.
            Example: 5 means substrings like "class", "repre", "senti"
        min_substring_ratio : float, default=0.01
            Minimum frequency threshold (as ratio of total samples).
            Example: 0.01 means substring must appear in at least 1% of samples.
            For a dataset of 1000 samples, it must appear in at least 10 samples.

        Raises:
        ------
        AssertionError
            If frequent character substrings are found above the threshold,
            indicating potential data quality issues or unwanted repetition.
        """
        if dataset_key not in all_datasets:
            pytest.skip(f"Dataset {dataset_key} not found")

        df = all_datasets[dataset_key]
        num_samples = len(df)

        # Extract character n-grams from all comments
        def get_char_ngrams(text: str, n: int) -> list[str]:
            """Extract character-level n-grams from text.

            Example:
            text = "hello", n = 3
            Returns: ["hel", "ell", "llo"]
            """
            if not isinstance(text, str) or len(text) < n:
                return []
            return [text[i : i + n] for i in range(len(text) - n + 1)]

        # Track frequency and sample indices for each n-gram
        ngram_info = defaultdict(lambda: {"freq": 0, "sample_indices": set()})

        # Start with minimum n-gram length
        n = min_ngram_length

        # Extract n-grams from all samples
        for idx, text in enumerate(df["combo"].fillna("")):
            for ngram in get_char_ngrams(text, n):
                ngram_info[ngram]["sample_indices"].add(idx)

        # Calculate frequencies and filter by threshold
        frequent_substrings = {}
        for ngram, info in ngram_info.items():
            freq = len(info["sample_indices"]) / num_samples
            if freq >= min_substring_ratio:
                frequent_substrings[ngram] = {
                    "frequency": freq,
                    "count": len(info["sample_indices"]),
                    "sample_indices": sorted(list(info["sample_indices"]))[
                        :5
                    ],  # Show first 5 examples
                }

        # Sort by frequency (most frequent first)
        sorted_substrings = sorted(
            frequent_substrings.items(), key=lambda x: x[1]["frequency"], reverse=True
        )

        # Report findings
        if sorted_substrings:
            message = (
                f"{dataset_key}: Found {len(sorted_substrings)} frequent character substrings:\n"
            )
            for substring, info in sorted_substrings:
                message += (
                    f"  - '{substring}' appears in {info['count']} samples "
                    f"({info['frequency']:.2%}) - Examples: {info['sample_indices']}\n"
                )

            # Fail if frequent substrings found
            assert False, message
        else:
            # Pass if no frequent substrings
            assert True

    @pytest.mark.parametrize(
        "dataset_key",
        ["java_train", "java_test", "python_train", "python_test", "pharo_train", "pharo_test"],
    )
    def test_special_characters_in_combo(
        self, all_datasets: dict[str, pd.DataFrame], dataset_key: str
    ) -> None:
        r"""Test for presence of special/unusual characters in 'combo' column.

        This test identifies samples containing special characters that may indicate:
        - Encoding issues (e.g., mojibake, incorrect UTF-8 decoding)
        - Control characters (null bytes, tabs, carriage returns)
        - Non-printable characters
        - Unusual Unicode characters that might break text processing
        - HTML/XML entities or tags
        - Escape sequences

        Example problematic characters:
        - Control chars: \\x00 (null), \\t (tab), \\r (carriage return)
        - Unicode: €, ™, ©, emoji 🔥, etc.
        - Special symbols: §, ¶, †, ‡
        - Non-breaking spaces: \\xa0
        - Zero-width characters: \\u200b, \\ufeff

        Parameters
        ----------
        all_datasets : dict
            Dictionary of all loaded datasets
        dataset_key : str
            Key identifying the dataset to test

        Raises:
        ------
        AssertionError
            If special characters are found, with details:
            - Which special characters were detected
            - How many samples contain each character type
            - Example samples with their indices

        Note:
        ----
        This test allows common punctuation and standard alphanumeric characters.
        Adjust the allowed_pattern if your domain requires specific special chars.
        """
        if dataset_key not in all_datasets:
            pytest.skip(f"Dataset {dataset_key} not found")

        df = all_datasets[dataset_key]

        # Define what we consider "normal" characters
        # Allow: letters, digits, common punctuation, whitespace
        allowed_pattern = re.compile(
            r"^[a-zA-Z0-9\s\.,;:!?\-\'\"()\[\]{}@#$%^&*+=/_|<>\\`~\n\r\t]*$"
        )

        special_char_samples = []

        for idx, text in enumerate(df["combo"].fillna("")):
            if not allowed_pattern.match(text):
                # Find the special characters
                special_chars = set()
                for char in text:
                    if not re.match(
                        r"[a-zA-Z0-9\s\.,;:!?\-\'\"()\[\]{}@#$%^&*+=/_|<>\\`~\n\r\t]", char
                    ):
                        special_chars.add(char)

                if special_chars:
                    special_char_samples.append(
                        {
                            "index": idx,
                            "text": text[:100] + "..." if len(text) > 100 else text,
                            "special_chars": sorted(special_chars),
                            "char_codes": [f"U+{ord(c):04X}" for c in sorted(special_chars)],
                        }
                    )

        if special_char_samples:
            # Group by character types for summary
            char_frequency = defaultdict(lambda: {"count": 0, "indices": []})

            for sample in special_char_samples:
                for char in sample["special_chars"]:
                    char_frequency[char]["count"] += 1
                    if len(char_frequency[char]["indices"]) < 5:  # Keep first 5 examples
                        char_frequency[char]["indices"].append(sample["index"])

            # Sort by frequency
            sorted_chars = sorted(
                char_frequency.items(), key=lambda x: x[1]["count"], reverse=True
            )

            message = f"{dataset_key}: Found {len(special_char_samples)} samples with special characters\n\n"
            message += "Special characters detected (sorted by frequency):\n"

            for char, info in sorted_chars[:20]:  # Show top 20 character types
                char_repr = repr(char)[1:-1] if char.isprintable() else f"\\u{ord(char):04x}"
                char_name = f"U+{ord(char):04X}"
                message += (
                    f"  - '{char_repr}' ({char_name}): found in {info['count']} samples "
                    f"(indices: {info['indices'][:5]})\n"
                )

            message += f"\nExamples of affected samples:\n"
            for sample in special_char_samples[:5]:  # Show first 5 samples
                message += (
                    f"  Index {sample['index']}:\n"
                    f"    Special chars: {sample['special_chars']} ({', '.join(sample['char_codes'])})\n"
                    f"    Text: '{sample['text']}'\n\n"
                )

            if len(special_char_samples) > 5:
                message += f"... and {len(special_char_samples) - 5} more samples with special characters\n"

            assert False, message
        else:
            # Pass if no special characters
            assert True

    @pytest.mark.parametrize(
        "dataset_key",
        ["java_train", "java_test", "python_train", "python_test", "pharo_train", "pharo_test"],
    )
    def test_excessive_whitespace(
        self, all_datasets: dict[str, pd.DataFrame], dataset_key: str
    ) -> None:
        r"""Test for excessive or unusual whitespace patterns in 'combo' column.

        This test detects various whitespace issues that may indicate:
        - Data processing errors
        - Inconsistent text normalization
        - Copy-paste artifacts
        - Formatting problems from source code extraction

        Detected patterns:
        - Multiple consecutive spaces (e.g., "word  word" with 2+ spaces)
        - Multiple consecutive newlines (e.g., "line\n\n\nline")
        - Multiple consecutive tabs
        - Leading whitespace (spaces/tabs at start)
        - Trailing whitespace (spaces/tabs at end)
        - Mixed whitespace types (spaces + tabs together)

        Example:
        "class representing an  unique ozone object.  | OzoneObj.java"
                              ^^                    ^^
                    (double spaces detected)

        Parameters
        ----------
        all_datasets : dict
            Dictionary of all loaded datasets
        dataset_key : str
            Key identifying the dataset to test

        Raises:
        ------
        AssertionError
            If excessive whitespace is found, with details:
            - Types of whitespace issues detected
            - Number of affected samples
            - Examples of problematic text
        """
        if dataset_key not in all_datasets:
            pytest.skip(f"Dataset {dataset_key} not found")

        df = all_datasets[dataset_key]

        whitespace_issues = []

        for idx, text in enumerate(df["combo"].fillna("")):
            issues = []

            # Check for multiple consecutive spaces
            if re.search(r"  +", text):
                issues.append("multiple_spaces")

            # Check for multiple consecutive newlines
            if re.search(r"\n\n+", text):
                issues.append("multiple_newlines")

            # Check for multiple consecutive tabs
            if re.search(r"\t\t+", text):
                issues.append("multiple_tabs")

            # Check for leading whitespace
            if text and text[0] in " \t":
                issues.append("leading_whitespace")

            # Check for trailing whitespace
            if text and text[-1] in " \t":
                issues.append("trailing_whitespace")

            # Check for mixed spaces and tabs
            if " " in text and "\t" in text:
                issues.append("mixed_space_tab")

            if issues:
                whitespace_issues.append(
                    {
                        "index": idx,
                        "text": text[:100] + "..." if len(text) > 100 else text,
                        "issues": issues,
                    }
                )

        if whitespace_issues:
            # Group by issue type for summary
            issue_counts = defaultdict(lambda: {"count": 0, "indices": []})

            for sample in whitespace_issues:
                for issue in sample["issues"]:
                    issue_counts[issue]["count"] += 1
                    if len(issue_counts[issue]["indices"]) < 5:
                        issue_counts[issue]["indices"].append(sample["index"])

            # Sort by frequency
            sorted_issues = sorted(issue_counts.items(), key=lambda x: x[1]["count"], reverse=True)

            message = (
                f"{dataset_key}: Found {len(whitespace_issues)} samples with whitespace issues\n\n"
            )
            message += "Whitespace issues detected (sorted by frequency):\n"

            for issue_type, info in sorted_issues:
                message += (
                    f"  - {issue_type}: found in {info['count']} samples "
                    f"(example indices: {info['indices'][:5]})\n"
                )

            message += f"\nExamples of affected samples:\n"
            for sample in whitespace_issues[:5]:  # Show first 5 samples
                message += (
                    f"  Index {sample['index']}:\n"
                    f"    Issues: {', '.join(sample['issues'])}\n"
                    f"    Text: {repr(sample['text'])}\n\n"
                )

            if len(whitespace_issues) > 5:
                message += (
                    f"... and {len(whitespace_issues) - 5} more samples with whitespace issues\n"
                )

            assert False, message
        else:
            # Pass if no excessive whitespace
            assert True
