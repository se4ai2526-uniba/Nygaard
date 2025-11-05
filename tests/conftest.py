"""Pytest configuration and shared fixtures for the test suite."""

import numpy as np
import pandas as pd
import pytest
from setfit import SetFitModel


@pytest.fixture
def temp_data_dir(tmp_path):
    """Create temporary data directory structure."""
    data_dir = tmp_path / "data"
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    raw_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)
    return data_dir


@pytest.fixture
def temp_models_dir(tmp_path):
    """Create temporary models directory structure."""
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    return models_dir


@pytest.fixture
def sample_parquet_data_java():
    """Generate sample DataFrame similar to real Java dataset."""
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
def sample_parquet_data_python():
    """Generate sample DataFrame similar to real Python dataset."""
    data = {
        "index": [1, 2, 3],
        "class": ["module.py", "parser.py", "utils.py"],
        "comment_sentence": ["initialize the module", "parse configuration from file", "utility function for processing"],
        "partition": [0, 0, 0],
        "combo": ["initialize the module | module.py", "parse configuration from file | parser.py", "utility function for processing | utils.py"],
        "labels": [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [1, 1, 0, 0, 0]],  # Real labels from Python dataset (5 labels)
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_parquet_data_pharo():
    """Generate sample DataFrame similar to real Pharo dataset."""
    data = {
        "index": [1, 2, 3],
        "class": ["Object", "String", "Array"],
        "comment_sentence": ["object initialization", "string concatenation method", "array element access"],
        "partition": [0, 0, 0],
        "combo": ["object initialization | Object", "string concatenation method | String", "array element access | Array"],
        "labels": [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0]],  # Real labels from Pharo dataset (4 labels)
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_parquet_data(sample_parquet_data_java):
    """Generate sample DataFrame similar to real dataset (defaults to Java)."""
    return sample_parquet_data_java


@pytest.fixture
def java_setfit_model():
    """Load a real SetFit model for testing with realistic embeddings."""
    # Use a lightweight model suitable for testing
    model = SetFitModel.from_pretrained("NLBSE/nlbse26_java")
    return model

@pytest.fixture
def python_setfit_model():
    """Load a real SetFit model for testing with realistic embeddings."""
    # Use a lightweight model suitable for testing
    model = SetFitModel.from_pretrained("NLBSE/nlbse26_python")
    return model

@pytest.fixture
def pharo_setfit_model():
    """Load a real SetFit model for testing with realistic embeddings."""
    # Use a lightweight model suitable for testing
    model = SetFitModel.from_pretrained("NLBSE/nlbse26_pharo")
    return model


@pytest.fixture
def sample_embeddings_real(real_setfit_model, sample_parquet_data):
    """Generate realistic embeddings using a real SetFit model."""
    texts = sample_parquet_data["combo"].fillna("").astype(str).tolist()
    embeddings = real_setfit_model.encode(texts, show_progress_bar=False)
    return embeddings


@pytest.fixture
def java_embeddings_real(java_setfit_model, sample_parquet_data_java):
    """Generate realistic Java embeddings using a real SetFit model."""
    texts = sample_parquet_data_java["combo"].fillna("").astype(str).tolist()
    embeddings = java_setfit_model.encode(texts, show_progress_bar=False)
    return embeddings


@pytest.fixture
def python_embeddings_real(python_setfit_model, sample_parquet_data_python):
    """Generate realistic Python embeddings using a real SetFit model."""
    texts = sample_parquet_data_python["combo"].fillna("").astype(str).tolist()
    embeddings = python_setfit_model.encode(texts, show_progress_bar=False)
    return embeddings


@pytest.fixture
def pharo_embeddings_real(pharo_setfit_model, sample_parquet_data_pharo):
    """Generate realistic Pharo embeddings using a real SetFit model."""
    texts = sample_parquet_data_pharo["combo"].fillna("").astype(str).tolist()
    embeddings = pharo_setfit_model.encode(texts, show_progress_bar=False)
    return embeddings


@pytest.fixture
def sample_embeddings():
    """Generate sample embeddings array."""
    # 3 samples, 384 dimensions (typical for sentence transformers)
    return np.random.rand(3, 384).astype(np.float32)


@pytest.fixture
def sample_labels():
    """Generate sample labels array."""
    # 3 samples, 4 labels
    return np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]])


@pytest.fixture
def monkeypatch_config(monkeypatch, temp_data_dir, temp_models_dir):
    """Monkeypatch config paths to use temporary directories."""
    monkeypatch.setattr(
        "nygaardcodecommentclassification.config.DATA_DIR", temp_data_dir
    )
    monkeypatch.setattr(
        "nygaardcodecommentclassification.config.RAW_DATA_DIR", temp_data_dir / "raw"
    )
    monkeypatch.setattr(
        "nygaardcodecommentclassification.config.PROCESSED_DATA_DIR",
        temp_data_dir / "processed",
    )
    monkeypatch.setattr(
        "nygaardcodecommentclassification.config.MODELS_DIR", temp_models_dir
    )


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
