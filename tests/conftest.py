"""Shared pytest fixtures for the Nygaard test suite.

Provides reusable fixtures for temporary directories, sample datasets,
mocked models, and configuration patching to enable fast, isolated testing.

Available Fixtures
------------------
Directory Management
    temp_data_dir, temp_models_dir

Sample Datasets
    sample_parquet_data_java, sample_parquet_data_python, sample_parquet_data_pharo,
    sample_embeddings, sample_labels, sample_train_test_data

Model Mocks
    setfit_model, mock_catboost_model, sample_trained_models

Configuration
    monkeypatch_config

Experiment Tracking Mocks
    mock_optuna_study, mock_mlflow_client, mock_predict_setup, mock_train_setup

Utilities
    reset_random_seeds, all_datasets, datasets_by_language
"""

from pathlib import Path
import random
from typing import Any, Dict, Generator, List
from unittest.mock import MagicMock, patch

from _pytest.fixtures import FixtureRequest
from _pytest.monkeypatch import MonkeyPatch
from fastapi.testclient import TestClient
import joblib
import numpy as np
import pandas as pd
import pytest
from setfit import SetFitModel

from nygaardcodecommentclassification.api.API import app, controller
import nygaardcodecommentclassification.config as config


@pytest.fixture
def temp_data_dir(tmp_path: Path) -> Path:
    """Create temporary data directory structure.

    Args:
        tmp_path (Path): pytest built-in fixture providing temporary directory.

    Returns:
        Path: Base data directory with raw/ and processed/ subdirectories.
    """
    data_dir = tmp_path / "data"
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    raw_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)
    return data_dir


@pytest.fixture
def temp_models_dir(tmp_path: Path) -> Path:
    """Create temporary models directory structure.

    Args:
        tmp_path (Path): pytest temporary directory fixture.

    Returns:
        Path: Models directory for storing trained model files.
    """
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    return models_dir


@pytest.fixture
def sample_parquet_data_java() -> pd.DataFrame:
    """Generate sample DataFrame similar to real Java dataset.

    Returns:
        pd.DataFrame: 20 rows with 7 label categories.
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
def sample_parquet_data_python() -> pd.DataFrame:
    """Generate sample DataFrame similar to real Python dataset.

    Returns:
        pd.DataFrame: 20 rows with 5 label categories.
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
def sample_parquet_data_pharo() -> pd.DataFrame:
    """Generate sample DataFrame similar to real Pharo dataset.

    Returns:
        pd.DataFrame: 20 rows with 6 label categories.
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


def _create_setfit_model(language: str) -> MagicMock:
    """Create a mocked SetFit model with deterministic embeddings.

    Args:
        language (str): Language identifier.

    Returns:
        MagicMock: Mocked SetFit model with deterministic encode() method.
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
def setfit_model(request: FixtureRequest) -> MagicMock:
    """Create a mocked SetFit model for the requested language.

    Args:
        request: Pytest request fixture with language parameter.

    Returns:
        MagicMock: Mocked SetFit model with deterministic encode() method.
    """
    return _create_setfit_model(request.param)


@pytest.fixture
def sample_embeddings() -> np.ndarray:
    """Generate sample embeddings array.

    Returns:
        np.ndarray: Shape (3, 384) float32 array.
    """
    # 3 samples, 384 dimensions (typical for sentence transformers)
    return np.random.rand(3, 384).astype(np.float32)


@pytest.fixture
def sample_labels() -> np.ndarray:
    """Generate sample labels array.

    Returns:
        np.ndarray: Shape (3, 4) binary multi-label array.
    """
    # 3 samples, 4 labels
    return np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]])


@pytest.fixture
def monkeypatch_config(
    monkeypatch: MonkeyPatch, temp_data_dir: Path, temp_models_dir: Path
) -> None:
    """Monkeypatch config paths to use temporary directories.

    Args:
        monkeypatch: pytest fixture for patching.
        temp_data_dir (Path): Temporary data directory.
        temp_models_dir (Path): Temporary models directory.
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
def sample_train_test_data(temp_data_dir: Path, sample_parquet_data_java: pd.DataFrame) -> Path:
    """Create temporary train/test data with embeddings and labels.

    Args:
        temp_data_dir (Path): Temporary directory fixture.
        sample_parquet_data_java (pd.DataFrame): Java dataset.

    Returns:
        Path: temp_data_dir with populated processed/ directory.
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
def sample_trained_models(request: FixtureRequest, temp_models_dir: Path) -> Path:
    """Create dummy model files for testing.

    Parametrized by a list of dicts, each specifying:
    - lang: language (java, python, pharo)
    - type: model type (catboost or sentence_transformer)
    - model_name: only for sentence_transformer (e.g., 'paraphrase-MiniLM-L6-v2')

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
            model_name = item.get("model_name", "paraphrase-MiniLM-L6-v2")
            model_dir = temp_models_dir / lang / "sentence_transformers" / model_name
            model_path = model_dir / "model.pkl"
        else:
            continue

        model_dir.mkdir(parents=True, exist_ok=True)
        model_path.touch()  # Crea file dummy

    return temp_models_dir


@pytest.fixture
def mock_optuna_study() -> MagicMock:
    """Create a mock Optuna study with reasonable parameters.

    Returns:
        MagicMock: Mocked Optuna study with fixed best_params.
    """
    from unittest.mock import MagicMock

    mock_study = MagicMock()
    mock_study.best_params = {
        "iterations": 150,
        "learning_rate": 0.05,
    }
    return mock_study


@pytest.fixture
def mock_mlflow_client() -> MagicMock:
    """Create a mock MLflow client.

    Returns:
        MagicMock: Mocked MLflow client.
    """
    from unittest.mock import MagicMock

    mock_client = MagicMock()
    mock_experiment = MagicMock()
    mock_experiment.lifecycle_stage = "active"
    mock_client.get_experiment_by_name.return_value = mock_experiment
    return mock_client


@pytest.fixture
def mock_predict_setup() -> Generator[dict[str, Any], None, None]:
    """Setup common mocks for prediction tests.

    Yields:
        dict: Dictionary of mocked dependencies (load_dataset, joblib.load,
            mlflow, profiler_prediction).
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
def mock_train_setup() -> Generator[dict[str, Any], None, None]:
    """Setup common mocks for training tests.

    Yields:
        dict: Dictionary of mocked dependencies (optuna, mlflow, MlflowClient,
            joblib.dump, load_dataset, SetFitModel.from_pretrained).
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
def reset_random_seeds() -> None:
    """Reset random seeds before each test for reproducibility.

    Note:
        Seeds random, numpy, and torch (if available) to 42.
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
def all_datasets() -> dict[str, pd.DataFrame]:
    """Load all raw datasets once for the entire test session.

    Returns:
        dict: Dictionary mapping 'lang_split' to DataFrame.

    Raises:
        FileNotFoundError: If dataset file is not found.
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
def datasets_by_language(
    all_datasets: dict[str, pd.DataFrame],
) -> dict[str, dict[str, pd.DataFrame]]:
    """Organize datasets by language for train/test comparison.

    Args:
        all_datasets (dict): Dictionary of all loaded datasets.

    Returns:
        dict: Nested dict {lang: {'train': df, 'test': df}}.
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
def java_model() -> Any:
    """Load the Java CatBoost model.

    Returns:
        CatBoostClassifier: The trained Java CatBoost model loaded from disk.

    Raises:
        pytest.skip: If the model file is not found at the expected path.
    """
    model_path = config.MODELS_DIR / "java" / "embeddings" / "catboost.pkl"
    if not model_path.exists():
        pytest.skip(f"Java model not found at {model_path}")
    return joblib.load(model_path)


@pytest.fixture(scope="module")
def python_model() -> Any:
    """Load the Python CatBoost model.

    Returns:
        CatBoostClassifier: The trained Python CatBoost model loaded from disk.

    Raises:
        pytest.skip: If the model file is not found at the expected path.
    """
    model_path = config.MODELS_DIR / "python" / "embeddings" / "catboost.pkl"
    if not model_path.exists():
        pytest.skip(f"Python model not found at {model_path}")
    return joblib.load(model_path)


@pytest.fixture(scope="module")
def pharo_model() -> Any:
    """Load the Pharo CatBoost model.

    Returns:
        CatBoostClassifier: The trained Pharo CatBoost model loaded from disk.

    Raises:
        pytest.skip: If the model file is not found at the expected path.
    """
    model_path = config.MODELS_DIR / "pharo" / "embeddings" / "catboost.pkl"
    if not model_path.exists():
        pytest.skip(f"Pharo model not found at {model_path}")
    return joblib.load(model_path)


# ============================================================================
# SENTENCE TRANSFORMER MODEL FIXTURES
# ============================================================================


@pytest.fixture(scope="module")
def java_st_model() -> Any:
    """Load the Java Sentence Transformer model.

    Returns:
        SetFitModel: The trained Java Sentence Transformer model loaded from disk.

    Raises:
        pytest.skip: If the model file is not found at the expected path.
    """
    model_path = (
        config.MODELS_DIR
        / "java"
        / "sentence_transformers"
        / "paraphrase-MiniLM-L6-v2"
        / "model.pkl"
    )
    if not model_path.exists():
        pytest.skip(f"Java Sentence Transformer model not found at {model_path}")
    return joblib.load(model_path)


@pytest.fixture(scope="module")
def python_st_model() -> Any:
    """Load the Python Sentence Transformer model.

    Returns:
        SetFitModel: The trained Python Sentence Transformer model loaded from disk.

    Raises:
        pytest.skip: If the model file is not found at the expected path.
    """
    model_path = (
        config.MODELS_DIR
        / "python"
        / "sentence_transformers"
        / "paraphrase-MiniLM-L6-v2"
        / "model.pkl"
    )
    if not model_path.exists():
        pytest.skip(f"Python Sentence Transformer model not found at {model_path}")
    return joblib.load(model_path)


@pytest.fixture(scope="module")
def pharo_st_model() -> Any:
    """Load the Pharo Sentence Transformer model.

    Returns:
        SetFitModel: The trained Pharo Sentence Transformer model loaded from disk.

    Raises:
        pytest.skip: If the model file is not found at the expected path.
    """
    model_path = (
        config.MODELS_DIR
        / "pharo"
        / "sentence_transformers"
        / "paraphrase-MiniLM-L6-v2"
        / "model.pkl"
    )
    if not model_path.exists():
        pytest.skip(f"Pharo Sentence Transformer model not found at {model_path}")
    return joblib.load(model_path)


@pytest.fixture(scope="module")
def java_embedder() -> SetFitModel:
    """Load the Java SetFit embedder.

    Returns:
        SetFitModel: The Java SetFit model for generating embeddings.

    Raises:
        pytest.skip: If the model cannot be loaded from HuggingFace Hub.
    """
    try:
        return SetFitModel.from_pretrained("NLBSE/nlbse26_java")
    except Exception as e:
        pytest.skip(f"Could not load Java embedder: {e}")


@pytest.fixture(scope="module")
def python_embedder() -> SetFitModel:
    """Load the Python SetFit embedder.

    Returns:
        SetFitModel: The Python SetFit model for generating embeddings.

    Raises:
        pytest.skip: If the model cannot be loaded from HuggingFace Hub.
    """
    try:
        return SetFitModel.from_pretrained("NLBSE/nlbse26_python")
    except Exception as e:
        pytest.skip(f"Could not load Python embedder: {e}")


@pytest.fixture(scope="module")
def pharo_embedder() -> SetFitModel:
    """Load the Pharo SetFit embedder.

    Returns:
        SetFitModel: The Pharo SetFit model for generating embeddings.

    Raises:
        pytest.skip: If the model cannot be loaded from HuggingFace Hub.
    """
    try:
        return SetFitModel.from_pretrained("NLBSE/nlbse26_pharo")
    except Exception as e:
        pytest.skip(f"Could not load Pharo embedder: {e}")


@pytest.fixture(scope="module")
def java_test_data() -> pd.DataFrame:
    """Load Java test data from raw parquet file.

    Returns:
        pd.DataFrame: Java test dataset with columns: combo, comment_sentence, labels.

    Raises:
        pytest.skip: If the test data file is not found.
    """
    data_path = config.RAW_DATA_DIR / "java_test-00000-of-00001.parquet"
    if not data_path.exists():
        pytest.skip(f"Java test data not found at {data_path}")
    return pd.read_parquet(data_path)


@pytest.fixture(scope="module")
def python_test_data() -> pd.DataFrame:
    """Load Python test data from raw parquet file.

    Returns:
        pd.DataFrame: Python test dataset with columns: combo, comment_sentence, labels.

    Raises:
        pytest.skip: If the test data file is not found.
    """
    data_path = config.RAW_DATA_DIR / "python_test-00000-of-00001.parquet"
    if not data_path.exists():
        pytest.skip(f"Python test data not found at {data_path}")
    return pd.read_parquet(data_path)


@pytest.fixture(scope="module")
def pharo_test_data() -> pd.DataFrame:
    """Load Pharo test data from raw parquet file.

    Returns:
        pd.DataFrame: Pharo test dataset with columns: combo, comment_sentence, labels.

    Raises:
        pytest.skip: If the test data file is not found.
    """
    data_path = config.RAW_DATA_DIR / "pharo_test-00000-of-00001.parquet"
    if not data_path.exists():
        pytest.skip(f"Pharo test data not found at {data_path}")
    return pd.read_parquet(data_path)


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    """Create a test client for the FastAPI application.

    Yields:
        TestClient: Configured test client with mocked model loading.
    """
    # Import here to avoid circular imports
    from nygaardcodecommentclassification.api.API import _executor

    # Mock the executor to prevent "shutdown" errors during testing
    with patch.object(controller, "startup"):
        with patch.object(controller, "shutdown"):
            with patch.object(_executor, "shutdown"):
                with TestClient(app) as test_client:
                    yield test_client


@pytest.fixture
def mock_prediction_result() -> List[Dict[str, Any]]:
    """Sample prediction result for mocking.

    Returns:
        List of prediction result dictionaries.
    """
    return [
        {
            "text": "This method calculates fibonacci",
            "class_name": "MathUtils",
            "labels": ["summary"],
        },
        {"text": "TODO: fix this bug", "class_name": "Calculator", "labels": ["Expand"]},
    ]


@pytest.fixture
def mock_catboost_predictions() -> np.ndarray:
    """Mock CatBoost model predictions (multi-label binary array).

    Returns:
        numpy array with shape (n_samples, n_labels).
    """
    # Simulating 2 samples with 5 labels (Python has 5 labels)
    return np.array(
        [
            [0, 0, 0, 0, 1],  # Only "Summary" label
            [0, 0, 0, 1, 0],  # Only "Expand" label
        ]
    )
