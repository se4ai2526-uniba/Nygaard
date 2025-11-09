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
