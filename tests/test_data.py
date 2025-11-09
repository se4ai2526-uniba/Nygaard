from deepchecks.nlp import TextData
from deepchecks.nlp.suites import train_test_validation
import numpy as np
import pytest


@pytest.mark.parametrize(
    "dataset_key",
    ["java_train", "java_test", "python_train", "python_test", "pharo_train", "pharo_test"],
)
def test_no_null_comments(all_datasets, dataset_key):
    """Test that 'combo' column has no null values.

    Critical: Null comments would crash the embedding model.
    This check is NOT covered by Deepchecks and must be done first.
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
def test_no_empty_comments(all_datasets, dataset_key):
    """Test that 'combo' column has no empty strings.

    Critical: Empty comments provide no information for classification.
    This check is NOT covered by Deepchecks and must be done first.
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
def test_minimum_comment_length(all_datasets, dataset_key, min_length):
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
def test_label_dimensions(all_datasets, dataset_key, expected_num_labels):
    """Test that labels have correct dimensions.

    Each language has a different number of label categories:
    - Java: 7 labels
    - Python: 5 labels
    - Pharo: 6 labels

    This is a schema validation, not statistical analysis.
    Deepchecks analyzes label distribution, not schema structure.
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
def test_labels_are_binary(all_datasets, dataset_key):
    """Test that all label values are 0 or 1.

    Multi-label classification requires binary indicators.
    This is a data type validation, not covered by Deepchecks.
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
def test_at_least_one_label_per_sample(all_datasets, dataset_key):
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

    assert zero_label_samples == 0, f"{dataset_key}: {zero_label_samples} samples have no labels"


@pytest.mark.parametrize("language", ["java", "python", "pharo"])
def test_train_test_columns_match(datasets_by_language, language):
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
def test_train_test_label_dimensions_match(datasets_by_language, language):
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


@pytest.mark.slow
@pytest.mark.parametrize("language", ["java", "python", "pharo"])
def test_deepchecks_train_test_validation(datasets_by_language, language):
    """Run Deepchecks NLP train-test validation suite."""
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

    if not passed:
        raise AssertionError(f"{language}: Deepchecks validation found issues")
