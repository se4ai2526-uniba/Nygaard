"""Pytest configuration and shared fixtures for the test suite.

This module provides reusable test fixtures that are shared across all test files.
Fixtures reduce code duplication and ensure consistency in test setup.

Fixture Categories:
1. **Directory Fixtures**: Temporary directories for isolated testing
2. **Data Fixtures**: Sample datasets for different programming languages
3. **Model Fixtures**: Mocked ML models (SetFit, CatBoost)
4. **Configuration Fixtures**: Patched config values for testing

Key Design Decisions:
- Use temporary directories to avoid polluting the real filesystem
- Mock heavy models to keep tests fast (seconds instead of minutes)
- Provide realistic sample data that mimics production data structure
- Use deterministic random seeds for reproducible tests

Mock Philosophy:
Fixtures mock external dependencies (HuggingFace Hub, large model files) but
keep the actual data processing logic real. This ensures we test the system's
behavior while maintaining fast, reliable tests.
"""

import random
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import joblib
from setfit import SetFitModel

import nygaardcodecommentclassification.config as config


@pytest.fixture
def temp_data_dir(tmp_path):
    """Create temporary data directory structure.

    Args:
        tmp_path: pytest built-in fixture providing temporary directory

    Returns:
        Path: Base data directory with raw/ and processed/ subdirectories

    Directory Structure Created:
        temp_dir/
            data/
                raw/         # For parquet files from HuggingFace
                processed/   # For numpy embeddings and labels

    Usage:
        Provides isolated filesystem for each test, automatically cleaned up.
    """
    data_dir = tmp_path / "data"
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    raw_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)
    return data_dir


@pytest.fixture
def temp_models_dir(tmp_path):
    """Create temporary models directory structure.

    Args:
        tmp_path: pytest temporary directory fixture

    Returns:
        Path: Models directory for storing trained model files

    Used For:
        - Testing model saving during training
        - Testing model discovery during prediction
        - Isolating tests from real model artifacts
    """
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    return models_dir


@pytest.fixture
def sample_parquet_data_java():
    """Generate sample DataFrame similar to real Java dataset.

    Returns:
        pd.DataFrame: 20 rows of synthetic Java code comment data

    Schema:
        - index: Sequential identifier (0-19)
        - class: Java class name (alternating between two classes)
        - comment_sentence: Sample comment text
        - partition: Always 0 (single partition for testing)
        - combo: Concatenated comment + class for embedding
        - labels: Multi-label binary vectors (7 categories for Java)

    Label Distribution:
        Includes single labels, multi-labels, and various combinations
        to test model behavior across different scenarios.

    Java has 7 label categories.
    """
    # Generate varied labels for Java (7 labels)
    labels_list = [
        [1, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 1],
        [1, 1, 0, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0, 0],
        [0, 1, 1, 0, 0, 0, 0],
        [1, 0, 0, 1, 0, 0, 0],
        [0, 1, 0, 1, 0, 0, 0],
        [1, 1, 1, 0, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 0],
        [1, 0, 0, 0, 1, 0, 0],
        [0, 1, 0, 0, 1, 0, 0],
        [1, 0, 1, 0, 1, 0, 0],
        [0, 1, 1, 1, 0, 0, 0],
        [1, 1, 0, 1, 0, 0, 0],
        [1, 0, 1, 1, 1, 0, 0],
    ]
    data = {
        "index": list(range(20)),
        "class": [
            "Abfss.java" if i % 2 == 0 else "AbstractContractGetFileStatusTest.java"
            for i in range(20)
        ],
        "comment_sentence": [f"comment {i}" for i in range(20)],
        "partition": [0] * 20,
        "combo": [f"comment {i} | class_{i}" for i in range(20)],
        "labels": labels_list,
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_parquet_data_python():
    """Generate sample DataFrame similar to real Python dataset.

    Returns:
        pd.DataFrame: 20 rows of synthetic Python code comment data

    Differences from Java:
        - Different class names (Python modules: module.py, parser.py, utils.py)
        - 5 label categories (vs 7 for Java)
        - Different label combinations

    Schema matches sample_parquet_data_java for consistency.
    """
    # Generate varied labels for Python (5 labels)
    labels_list = [
        [1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 0, 1],
        [1, 1, 0, 0, 0],
        [1, 0, 1, 0, 0],
        [0, 1, 1, 0, 0],
        [1, 0, 0, 1, 0],
        [0, 1, 0, 1, 0],
        [1, 1, 1, 0, 0],
        [0, 0, 1, 1, 0],
        [1, 0, 0, 0, 1],
        [0, 1, 0, 0, 1],
        [1, 0, 1, 0, 1],
        [0, 1, 1, 1, 0],
        [1, 1, 0, 1, 0],
        [1, 0, 1, 1, 1],
        [0, 1, 1, 1, 1],
        [1, 1, 1, 1, 1],
    ]
    data = {
        "index": list(range(20)),
        "class": [
            "module.py" if i % 3 == 0 else "parser.py" if i % 3 == 1 else "utils.py"
            for i in range(20)
        ],
        "comment_sentence": [f"comment {i}" for i in range(20)],
        "partition": [0] * 20,
        "combo": [f"comment {i} | class_{i}" for i in range(20)],
        "labels": labels_list,
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_parquet_data_pharo():
    """Generate sample DataFrame similar to real Pharo dataset.

    Returns:
        pd.DataFrame: 20 rows of synthetic Pharo code comment data

    Pharo Specifics:
        - Smalltalk-style class names (Object, String, Array)
        - 6 label categories (between Python's 5 and Java's 7)
        - Unique label distributions

    Three Language Support:
        By providing fixtures for Java, Python, and Pharo, we can test
        multi-language support which is a key feature of the system.
    """
    # Generate varied labels for Pharo (6 labels)
    labels_list = [
        [1, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 1],
        [1, 1, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0],
        [0, 1, 1, 0, 0, 0],
        [1, 0, 0, 1, 0, 0],
        [0, 1, 0, 1, 0, 0],
        [1, 1, 1, 0, 0, 0],
        [0, 0, 1, 1, 0, 0],
        [1, 0, 0, 0, 1, 0],
        [0, 1, 0, 0, 1, 0],
        [1, 0, 1, 0, 1, 0],
        [0, 1, 1, 1, 0, 0],
        [1, 1, 0, 1, 0, 0],
        [1, 0, 1, 1, 1, 0],
        [0, 1, 1, 1, 1, 1],
    ]
    data = {
        "index": list(range(20)),
        "class": [
            "Object" if i % 3 == 0 else "String" if i % 3 == 1 else "Array" for i in range(20)
        ],
        "comment_sentence": [f"comment {i}" for i in range(20)],
        "partition": [0] * 20,
        "combo": [f"comment {i} | class_{i}" for i in range(20)],
        "labels": labels_list,
    }
    return pd.DataFrame(data)


def _create_setfit_model(language):
    """Helper function to create a mocked SetFit model with deterministic embeddings.

    Args:
        language: Language identifier ('java', 'python', 'pharo')

    Returns:
        MagicMock: Mocked SetFit model with encode() method
    """
    from unittest.mock import MagicMock

    model = MagicMock()

    # Mock encode method to return realistic embeddings (384 dimensions)
    def encode_mock(texts, show_progress_bar=False, batch_size=32):
        # Use hash of text + language for deterministic but varied embeddings
        embeddings = []
        for text in texts if isinstance(texts, list) else [texts]:
            seed = hash(text + language) % (2**32)
            rng = np.random.RandomState(seed)
            embeddings.append(rng.randn(384).astype(np.float32))
        return np.array(embeddings)

    model.encode.side_effect = encode_mock
    return model


@pytest.fixture(params=["java", "python", "pharo"])
def setfit_model(request):
    return _create_setfit_model(request.param)


@pytest.fixture
def sample_embeddings():
    """Generate sample embeddings array.

    Returns:
        np.ndarray: Shape (3, 384) float32 array

    Purpose:
        Simple fixture for tests that need embeddings but don't care
        about the actual values. Useful for testing array operations.
    """
    # 3 samples, 384 dimensions (typical for sentence transformers)
    return np.random.rand(3, 384).astype(np.float32)


@pytest.fixture
def sample_labels():
    """Generate sample labels array.

    Returns:
        np.ndarray: Shape (3, 4) binary label array

    Multi-Label Format:
        Each row is one sample, each column is a binary label (0 or 1).
        A sample can have multiple labels simultaneously.

    Example:
        [1, 0, 1, 0] means sample has label 0 and label 2 active.
    """
    # 3 samples, 4 labels
    return np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]])


@pytest.fixture
def monkeypatch_config(monkeypatch, temp_data_dir, temp_models_dir):
    """Monkeypatch config paths to use temporary directories.

    Args:
        monkeypatch: pytest fixture for patching
        temp_data_dir: Temporary data directory
        temp_models_dir: Temporary models directory

    Purpose:
        Redirects all config paths to temporary directories so tests
        don't read/write real project directories.

    Patched Paths:
        - DATA_DIR → temp_data_dir
        - RAW_DATA_DIR → temp_data_dir/raw
        - PROCESSED_DATA_DIR → temp_data_dir/processed
        - MODELS_DIR → temp_models_dir

    Safety:
        This fixture is used by most tests to ensure complete isolation
        from production data and models.
    """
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
    """Create temporary train/test data with embeddings and labels for CatBoost training.

    Args:
        temp_data_dir: Temporary directory fixture
        sample_parquet_data_java: Java dataset (unused but kept for consistency)

    Returns:
        Path: temp_data_dir with populated processed/ directory

    Creates:
        - embeddings_java_train.npy: (10, 384) float32
        - embeddings_java_test.npy: (5, 384) float32
        - labels_java_train.npy: (10, 7) float32
        - labels_java_test.npy: (5, 7) float32

    Usage:
        Used by training tests to provide pre-extracted features
        without running the full feature extraction pipeline.
    """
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
def sample_trained_models(request, temp_models_dir):
    """Create dummy model files for testing.

    Parametrized by a list of dicts, each specifying:
    - lang: language (java, python, pharo)
    - type: model type (catboost or sentence_transformer)
    - model_name: only for sentence_transformer (e.g., 'paraphrase-MiniLM-L3-v2')

    Creates the directory structure and touches the file.
    """
    params = request.param if hasattr(request, "param") else []

    for item in params:
        lang = item["lang"]
        model_type = item["type"]

        if model_type == "catboost":
            # Crea CatBoost: models/[lang]/embeddings/catboost.pkl
            model_dir = temp_models_dir / lang / "embeddings"
            model_path = model_dir / "catboost.pkl"
        elif model_type == "sentence_transformer":
            # Crea Sentence Transformer: models/[lang]/sentence_transformers/[model_name]/model.pkl
            model_name = item.get("model_name", "paraphrase-MiniLM-L3-v2")
            model_dir = temp_models_dir / lang / "sentence_transformers" / model_name
            model_path = model_dir / "model.pkl"
        else:
            continue

        model_dir.mkdir(parents=True, exist_ok=True)
        model_path.touch()  # Crea file dummy

    return temp_models_dir


@pytest.fixture
def mock_optuna_study():
    """Create a mock Optuna study with reasonable parameters.

    Returns:
        MagicMock: Mocked Optuna study object

    Mocked Behavior:
        - best_params: Returns fixed hyperparameters
        - optimize(): Mocked to avoid actual optimization
    """
    from unittest.mock import MagicMock

    mock_study = MagicMock()
    mock_study.best_params = {
        "iterations": 150,
        "learning_rate": 0.05,
    }
    return mock_study


@pytest.fixture
def mock_mlflow_client():
    """Create a mock MLflow client.

    Returns:
        MagicMock: Mocked MLflow client

    Mocked Methods:
        - get_experiment_by_name(): Returns mock experiment
        - Various logging methods
    """
    from unittest.mock import MagicMock

    mock_client = MagicMock()
    mock_experiment = MagicMock()
    mock_experiment.lifecycle_stage = "active"
    mock_client.get_experiment_by_name.return_value = mock_experiment
    return mock_client


@pytest.fixture
def mock_predict_setup():
    """Setup common mocks for prediction tests.

    Returns:
        dict: Dictionary of started mock patches

    Includes mocks for:
        - load_dataset: HuggingFace dataset loading
        - joblib.load: Model loading
        - mlflow: Experiment tracking
        - profiler_prediction: Performance profiling
    """
    from unittest.mock import MagicMock, patch

    # Start patches
    mock_load_dataset = patch(
        "nygaardcodecommentclassification.modeling.predict.load_dataset"
    ).start()
    mock_joblib_load = patch(
        "nygaardcodecommentclassification.modeling.predict.joblib.load"
    ).start()
    mock_mlflow = patch("nygaardcodecommentclassification.modeling.predict.mlflow").start()
    mock_profiler = patch(
        "nygaardcodecommentclassification.modeling.predict.profiler_prediction"
    ).start()

    # Setup MLflow mock
    mock_mlflow.sklearn.log_model.return_value = None
    mock_mlflow.data.from_huggingface.return_value = MagicMock()

    yield {
        "load_dataset": mock_load_dataset,
        "joblib_load": mock_joblib_load,
        "mlflow": mock_mlflow,
        "profiler_prediction": mock_profiler,
    }

    # Stop patches
    patch.stopall()


@pytest.fixture
def mock_train_setup():
    """Setup common mocks for training tests.

    Returns:
        dict: Dictionary of started mock patches

    Includes mocks for:
        - optuna: Hyperparameter optimization
        - mlflow: Experiment tracking
        - MlflowClient: MLflow client
        - joblib.dump: Model saving
        - load_dataset: Dataset loading
        - SetFitModel.from_pretrained: Model loading
    """

    # Start patches
    mock_optuna = patch("nygaardcodecommentclassification.modeling.train.optuna").start()
    mock_mlflow = patch("nygaardcodecommentclassification.modeling.train.mlflow").start()
    mock_client_class = patch(
        "nygaardcodecommentclassification.modeling.train.MlflowClient"
    ).start()
    mock_dump = patch("nygaardcodecommentclassification.modeling.train.joblib.dump").start()
    mock_load_dataset = patch(
        "nygaardcodecommentclassification.modeling.train.load_dataset"
    ).start()
    mock_from_pretrained = patch(
        "nygaardcodecommentclassification.modeling.train.SetFitModel.from_pretrained"
    ).start()

    # Setup optuna mock
    mock_study = MagicMock()
    mock_study.best_params = {"iterations": 100, "learning_rate": 0.05}
    mock_optuna.create_study.return_value = mock_study
    mock_optuna.samplers.TPESampler.return_value = MagicMock()
    mock_optuna.pruners.MedianPruner.return_value = MagicMock()
    mock_optuna.logging.set_verbosity.return_value = None

    # Setup mlflow mock
    mock_mlflow.get_tracking_uri.return_value = "http://localhost:5000"
    mock_mlflow.set_experiment.return_value = None
    mock_mlflow.start_run.return_value.__enter__ = MagicMock()
    mock_mlflow.start_run.return_value.__exit__ = MagicMock(return_value=False)

    # Setup MlflowClient mock
    mock_client = MagicMock()
    mock_exp = MagicMock()
    mock_exp.lifecycle_stage = "active"
    mock_client.get_experiment_by_name.return_value = mock_exp
    mock_client_class.return_value = mock_client

    # Setup SetFitModel mock
    mock_model = MagicMock()
    mock_model.encode.return_value = np.random.rand(20, 384).astype(np.float32)
    mock_from_pretrained.return_value = mock_model

    yield {
        "optuna": mock_optuna,
        "mlflow": mock_mlflow,
        "mlflow_client": mock_client_class,
        "joblib_dump": mock_dump,
        "load_dataset": mock_load_dataset,
        "from_pretrained": mock_from_pretrained,
        "study": mock_study,
        "client": mock_client,
        "setfit_model": mock_model,
    }

    # Stop patches
    patch.stopall()


@pytest.fixture(autouse=True)
def reset_random_seeds():
    """Reset random seeds before each test for reproducibility.

    Seeds Set:
        - random: Python built-in random
        - numpy: NumPy random number generator
        - torch: PyTorch random (if available)

    Purpose:
        Ensures tests are deterministic and reproducible across runs.
        Critical for debugging flaky tests.

    Auto-use:
        Applied to ALL tests automatically via autouse=True.
        No need to explicitly request this fixture.
    """
    random.seed(42)
    np.random.seed(42)
    try:
        import torch

        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
    except ImportError:
        pass


@pytest.fixture(scope="session")
def all_datasets():
    """Load all raw datasets once for the entire test session.

    Returns:
        dict: Dictionary mapping 'lang_split' → DataFrame

    Example keys: 'java_train', 'python_test', 'pharo_train'

    Note: Uses scope="session" to load data only once, improving performance.
    """
    datasets = {}
    for lang in config.LANGUAGES:
        for split in config.SPLITS:
            file_path = config.RAW_DATA_DIR / f"{lang}_{split}-00000-of-00001.parquet"
            if file_path.exists():
                datasets[f"{lang}_{split}"] = pd.read_parquet(file_path)
            else:
                raise FileNotFoundError(f"Dataset file not found: {file_path}")
    return datasets


@pytest.fixture(scope="session")
def datasets_by_language(all_datasets):
    """Organize datasets by language for train/test comparison.

    Returns:
        dict: Nested dict {lang: {'train': df, 'test': df}}

    Example:
        datasets_by_language['java']['train'] → java_train DataFrame
    """
    by_lang = {}
    for lang in config.LANGUAGES:
        by_lang[lang] = {
            "train": all_datasets.get(f"{lang}_train"),
            "test": all_datasets.get(f"{lang}_test"),
        }
    return by_lang




# ============================================================================
# CATBOOST MODEL FIXTURES
# ============================================================================

@pytest.fixture(scope="module")
def java_model():
    """Load the Java CatBoost model."""
    model_path = config.MODELS_DIR / "java" / "embeddings" / "catboost.pkl"
    if not model_path.exists():
        pytest.skip(f"Java model not found at {model_path}")
    return joblib.load(model_path)


@pytest.fixture(scope="module")
def python_model():
    """Load the Python CatBoost model."""
    model_path = config.MODELS_DIR / "python" / "embeddings" / "catboost.pkl"
    if not model_path.exists():
        pytest.skip(f"Python model not found at {model_path}")
    return joblib.load(model_path)


@pytest.fixture(scope="module")
def pharo_model():
    """Load the Pharo CatBoost model."""
    model_path = config.MODELS_DIR / "pharo" / "embeddings" / "catboost.pkl"
    if not model_path.exists():
        pytest.skip(f"Pharo model not found at {model_path}")
    return joblib.load(model_path)


# ============================================================================
# SENTENCE TRANSFORMER MODEL FIXTURES
# ============================================================================

@pytest.fixture(scope="module")
def java_st_model():
    """Load the Java Sentence Transformer model."""
    model_path = config.MODELS_DIR / "java" / "sentence_transformers" / "paraphrase-MiniLM-L3-v2" / "model.pkl"
    if not model_path.exists():
        pytest.skip(f"Java Sentence Transformer model not found at {model_path}")
    return joblib.load(model_path)


@pytest.fixture(scope="module")
def python_st_model():
    """Load the Python Sentence Transformer model."""
    model_path = config.MODELS_DIR / "python" / "sentence_transformers" / "paraphrase-MiniLM-L3-v2" / "model.pkl"
    if not model_path.exists():
        pytest.skip(f"Python Sentence Transformer model not found at {model_path}")
    return joblib.load(model_path)


@pytest.fixture(scope="module")
def pharo_st_model():
    """Load the Pharo Sentence Transformer model."""
    model_path = config.MODELS_DIR / "pharo" / "sentence_transformers" / "paraphrase-MiniLM-L3-v2" / "model.pkl"
    if not model_path.exists():
        pytest.skip(f"Pharo Sentence Transformer model not found at {model_path}")
    return joblib.load(model_path)


@pytest.fixture(scope="module")
def java_embedder():
    """Load the Java SetFit embedder."""
    try:
        return SetFitModel.from_pretrained("NLBSE/nlbse26_java")
    except Exception as e:
        pytest.skip(f"Could not load Java embedder: {e}")


@pytest.fixture(scope="module")
def python_embedder():
    """Load the Python SetFit embedder."""
    try:
        return SetFitModel.from_pretrained("NLBSE/nlbse26_python")
    except Exception as e:
        pytest.skip(f"Could not load Python embedder: {e}")


@pytest.fixture(scope="module")
def pharo_embedder():
    """Load the Pharo SetFit embedder."""
    try:
        return SetFitModel.from_pretrained("NLBSE/nlbse26_pharo")
    except Exception as e:
        pytest.skip(f"Could not load Pharo embedder: {e}")


@pytest.fixture(scope="module")
def java_test_data():
    """Load Java test data from raw parquet file."""
    data_path = config.RAW_DATA_DIR / "java_test-00000-of-00001.parquet"
    if not data_path.exists():
        pytest.skip(f"Java test data not found at {data_path}")
    return pd.read_parquet(data_path)


@pytest.fixture(scope="module")
def python_test_data():
    """Load Python test data from raw parquet file."""
    data_path = config.RAW_DATA_DIR / "python_test-00000-of-00001.parquet"
    if not data_path.exists():
        pytest.skip(f"Python test data not found at {data_path}")
    return pd.read_parquet(data_path)


@pytest.fixture(scope="module")
def pharo_test_data():
    """Load Pharo test data from raw parquet file."""
    data_path = config.RAW_DATA_DIR / "pharo_test-00000-of-00001.parquet"
    if not data_path.exists():
        pytest.skip(f"Pharo test data not found at {data_path}")
    return pd.read_parquet(data_path)

