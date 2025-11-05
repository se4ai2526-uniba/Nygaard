"""Pytest configuration and shared fixtures for the test suite."""

import pytest

@pytest.fixture
def temp_data_dir(tmp_path):
    """Create temporary data directory structure."""
    data_dir = tmp_path / "data"
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    raw_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)
    return data_dir

@pytest.fixture(autouse=True)
def reset_random_seeds():
    """Reset random seeds before each test for reproducibility."""
    import random

    import numpy as np

    random.seed(42)
    np.random.seed(42)
    try:
        import torch

        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
    except ImportError:
        pass

@pytest.fixture
def sample_parquet_data():
    """Generate sample DataFrame similar to real dataset."""
    data = {
        "index": [1, 2, 15],
        "class": ["Abfss.java", "AbstractContractGetFileStatusTest.java", "AbstractContractGetFileStatusTest.java"],
        "comment_sentence": ["this impl delegates to the old filesystem", "test getfilestatus and related listing operations.", "a filesystem filter which exposes the protected method"],
        "partition": [0, 0, 0],
        "combo": ["this impl delegates to the old filesystem | Abfss.java", "test getfilestatus and related listing operations. | AbstractContractGetFileStatusTest.java", "a filesystem filter which exposes the protected method | AbstractContractGetFileStatusTest.java"],
        "labels": [[0, 0, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0]],  # Real labels from Java dataset
    }
    return pd.DataFrame(data)


@pytest.fixture
def real_setfit_model():
    """Load a real SetFit model for testing with realistic embeddings."""
    # Use a lightweight model suitable for testing
    model = SetFitModel.from_pretrained("NLBSE/nlbse26_java")
    return model


@pytest.fixture
def sample_embeddings_real(real_setfit_model, sample_parquet_data):
    """Generate realistic embeddings using a real SetFit model."""
    texts = sample_parquet_data["combo"].fillna("").astype(str).tolist()
    embeddings = real_setfit_model.encode(texts, show_progress_bar=False)
    return embeddings

