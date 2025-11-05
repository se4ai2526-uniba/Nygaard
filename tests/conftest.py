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
        "index": list(range(20)),
        "class": [
            "Abfss.java" if i % 2 == 0 else "AbstractContractGetFileStatusTest.java"
            for i in range(20)
        ],
        "comment_sentence": [f"comment {i}" for i in range(20)],
        "partition": [0] * 20,
        "combo": [f"comment {i} | class_{i}" for i in range(20)],
        "labels": [
            [0, 0, 1, 0, 0, 0, 0] if i % 2 == 0 else [1, 0, 0, 0, 0, 0, 0] for i in range(20)
        ],
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_parquet_data_python():
    """Generate sample DataFrame similar to real Python dataset."""
    data = {
        "index": list(range(20)),
        "class": [
            "module.py" if i % 3 == 0 else "parser.py" if i % 3 == 1 else "utils.py"
            for i in range(20)
        ],
        "comment_sentence": [f"comment {i}" for i in range(20)],
        "partition": [0] * 20,
        "combo": [f"comment {i} | class_{i}" for i in range(20)],
        "labels": [[1, 0, 0, 0, 0] if i % 2 == 0 else [0, 1, 0, 0, 0] for i in range(20)],
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_parquet_data_pharo():
    """Generate sample DataFrame similar to real Pharo dataset."""
    data = {
        "index": list(range(20)),
        "class": [
            "Object" if i % 3 == 0 else "String" if i % 3 == 1 else "Array" for i in range(20)
        ],
        "comment_sentence": [f"comment {i}" for i in range(20)],
        "partition": [0] * 20,
        "combo": [f"comment {i} | class_{i}" for i in range(20)],
        "labels": [[0, 1, 0, 0] if i % 2 == 0 else [1, 0, 0, 0] for i in range(20)],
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
    monkeypatch.setattr("nygaardcodecommentclassification.config.DATA_DIR", temp_data_dir)
    monkeypatch.setattr(
        "nygaardcodecommentclassification.config.RAW_DATA_DIR", temp_data_dir / "raw"
    )
    monkeypatch.setattr(
        "nygaardcodecommentclassification.config.PROCESSED_DATA_DIR",
        temp_data_dir / "processed",
    )
    monkeypatch.setattr("nygaardcodecommentclassification.config.MODELS_DIR", temp_models_dir)


@pytest.fixture
def sample_train_test_data(temp_data_dir, sample_parquet_data_java):
    """Create temporary train/test data with embeddings and labels for CatBoost training."""
    processed_dir = temp_data_dir / "processed"

    # Create embeddings for train and test splits
    train_embeddings = np.random.rand(10, 384).astype(np.float32)
    test_embeddings = np.random.rand(5, 384).astype(np.float32)

    # Create labels for train and test splits (7 labels for Java)
    train_labels = np.random.randint(0, 2, size=(10, 7)).astype(np.float32)
    test_labels = np.random.randint(0, 2, size=(5, 7)).astype(np.float32)

    # Save to numpy files
    np.save(processed_dir / "embeddings_java_train.npy", train_embeddings)
    np.save(processed_dir / "embeddings_java_test.npy", test_embeddings)
    np.save(processed_dir / "labels_java_train.npy", train_labels)
    np.save(processed_dir / "labels_java_test.npy", test_labels)

    return temp_data_dir


@pytest.fixture
def sample_trained_models(temp_models_dir, monkeypatch):
    """Create sample trained CatBoost and SetFit models for prediction testing."""
    from unittest.mock import MagicMock

    from catboost import CatBoostClassifier
    import joblib
    from sklearn.multioutput import MultiOutputClassifier

    # Create CatBoost model directory and file
    catboost_dir = temp_models_dir / "java" / "embeddings"
    catboost_dir.mkdir(parents=True, exist_ok=True)

    # Create a mock trained model
    mock_model = MultiOutputClassifier(
        CatBoostClassifier(iterations=10, verbose=0, random_state=42, allow_writing_files=False)
    )
    # Dummy fit with random data
    X_dummy = np.random.rand(5, 384)
    y_dummy = np.random.randint(0, 2, (5, 7))
    mock_model.fit(X_dummy, y_dummy)

    joblib.dump(mock_model, catboost_dir / "catboost.pkl")

    # Create SetFit model directory
    setfit_dir = temp_models_dir / "java" / "sentence_transformers" / "paraphrase-MiniLM-L3-v2"
    setfit_dir.mkdir(parents=True, exist_ok=True)

    # Create a mock SetFit model
    mock_setfit = MagicMock()
    joblib.dump(mock_setfit, setfit_dir / "model.pkl")

    return temp_models_dir


@pytest.fixture
def mock_optuna_study():
    """Create a mock Optuna study with reasonable parameters."""
    from unittest.mock import MagicMock

    mock_study = MagicMock()
    mock_study.best_params = {
        "iterations": 150,
        "learning_rate": 0.05,
    }
    return mock_study


@pytest.fixture
def mock_mlflow_client():
    """Create a mock MLflow client."""
    from unittest.mock import MagicMock

    mock_client = MagicMock()
    mock_experiment = MagicMock()
    mock_experiment.lifecycle_stage = "active"
    mock_client.get_experiment_by_name.return_value = mock_experiment
    return mock_client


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
