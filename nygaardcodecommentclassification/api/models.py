"""Model Layer - ML model management and inference.

This module handles the low-level ML operations including:
- Model loading and storage via ModelRegistry
- Custom unpickling for cross-device tensor loading
- Inference execution via ModelPredictor

Architecture:
    - AdaptiveUnpickler: Handles device-agnostic model loading
    - ModelRegistry: Central storage for loaded models with lazy loading
    - ModelPredictor: Executes inference using registered models

Device Support:
    Automatically detects and uses CUDA if available, otherwise falls back to CPU.
"""

import io
import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import torch
from setfit import SetFitModel

from nygaardcodecommentclassification import config

# Configure module logger
logger = logging.getLogger("models")

# Automatically select the best available device (GPU if available, else CPU)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class AdaptiveUnpickler(pickle.Unpickler):
    """Custom unpickler that loads PyTorch tensors on the correct device.

    When loading pickled models that contain PyTorch tensors, this unpickler
    ensures tensors are loaded on the currently available device (CUDA or CPU),
    regardless of where they were originally saved.

    This is essential for portability: models trained on GPU can be loaded
    on CPU-only machines and vice versa.

    Example:
        ```python
        with open("model.pkl", "rb") as f:
            unpickler = AdaptiveUnpickler(f)
            model = unpickler.load()
        ```
    """

    def find_class(self, module: str, name: str) -> Any:
        """Override class lookup to redirect tensor loading to the correct device.

        Args:
            module: The module name where the class is defined
            name: The class name to look up

        Returns:
            The class or a wrapper function for device-agnostic tensor loading
        """
        # Intercept PyTorch tensor loading to ensure correct device placement
        if module == "torch.storage" and name == "_load_from_bytes":
            # Return a lambda that loads tensors on the target device
            return lambda b: torch.load(io.BytesIO(b), map_location=DEVICE)
        return super().find_class(module, name)


class ModelRegistry:
    """Central registry for ML models loaded in memory.

    This class manages the lifecycle of ML models, providing:
    - Automatic discovery and loading of models from the filesystem
    - Organized storage by language and model type
    - Memory management with explicit cleanup

    Attributes:
        _registry: Internal dictionary storing loaded models

    Example:
        ```python
        registry = ModelRegistry()
        registry.load_all_models(Path("./models"))

        # Access a loaded model
        model_entry = registry.get_model("python", "catboost")
        if model_entry:
            model = model_entry["model"]
            embedder = model_entry.get("embedder")
        ```
    """

    def __init__(self) -> None:
        """Initialize an empty model registry."""
        self._registry: Dict[str, Dict[str, Any]] = {}

    def load_all_models(self, models_dir: Path) -> None:
        """Scan and load all available models from the models directory.

        This method iterates through the models directory structure and loads
        all CatBoost models it finds. The expected directory structure is:
            models_dir/{language}/{feature_type}/catboost.pkl

        For embedding-based models, it also loads the corresponding SetFit
        embedder from Hugging Face Hub.

        Args:
            models_dir: Path to the root models directory

        Note:
            - Skips non-existent directories with a warning
            - Continues loading other models if one fails
            - Logs all loading activity for debugging
        """
        if not models_dir.exists():
            logger.error("Models directory not found: %s", models_dir)
            return

        # Iterate through language directories
        for lang_dir in models_dir.iterdir():
            if lang_dir.is_dir():
                lang = lang_dir.name
                if lang not in self._registry:
                    self._registry[lang] = {}
                self._load_catboost_models(lang, lang_dir)

    def _load_catboost_models(self, lang: str, lang_dir: Path) -> None:
        """Load CatBoost models for a specific language.

        Searches for catboost.pkl files in feature type subdirectories
        and loads them along with their associated embedders if needed.

        Args:
            lang: The programming language code (e.g., "python", "java")
            lang_dir: Path to the language-specific model directory
        """
        for feature_dir in lang_dir.iterdir():
            if feature_dir.is_dir() and feature_dir.name in config.FEATURE_TYPES:
                cb_path = feature_dir / "catboost.pkl"
                if cb_path.exists():
                    try:
                        # Load the CatBoost model using joblib
                        model = joblib.load(cb_path)
                        embedder = None

                        # For embedding features, load the sentence transformer
                        if feature_dir.name == "embeddings":
                            # Load language-specific embedder from Hugging Face
                            embedder_name = f"NLBSE/nlbse26_{lang}"
                            embedder = SetFitModel.from_pretrained(embedder_name)
                            logger.info(
                                "Loaded embedder %s for %s", embedder_name, lang
                            )

                        # Register the model with its metadata
                        self._registry[lang]["catboost"] = {
                            "model": model,
                            "feature_type": feature_dir.name,
                            "embedder": embedder,
                        }
                        logger.info("Loaded CatBoost model for %s", lang)

                    except Exception as e:
                        logger.error(
                            "Error loading CatBoost for %s: %s", lang, e
                        )

    def get_model(self, language: str, model_type: str) -> Optional[Dict[str, Any]]:
        """Retrieve a loaded model entry by language and type.

        Args:
            language: The programming language code
            model_type: The type of model

        Returns:
            Dict containing the model and metadata, or None if not found.
            The dict contains:
            - "model": The loaded ML model object
            - "feature_type": Type of features used
            - "embedder": Optional sentence transformer for embedding generation
        """
        return self._registry.get(language, {}).get(model_type)

    def clear(self) -> None:
        """Clear all models from the registry and free memory.

        This method should be called during application shutdown to
        release GPU memory and other resources.
        """
        self._registry.clear()

        # Clear CUDA cache if GPU was used
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info("CUDA cache cleared")


class ModelPredictor:
    """Handles low-level prediction logic.

    Attributes:
        registry: Reference to the ModelRegistry for model access

    Example:
        ```python
        registry = ModelRegistry()
        registry.load_all_models(Path("./models"))

        predictor = ModelPredictor(registry)
        predictions = predictor.predict(
            texts=["# Calculate sum of list"],
            language="python",
            model_type="catboost"
        )
        # predictions: np.ndarray with shape (1, num_labels)
        ```
    """

    def __init__(self, model_registry: ModelRegistry) -> None:
        """Initialize the predictor with a model registry.

        Args:
            model_registry: The ModelRegistry instance containing loaded models
        """
        self.registry = model_registry

    def predict(
        self,
        texts: List[str],
        language: str,
        model_type: str
    ) -> np.ndarray:
        """Execute prediction on a list of texts.

        This method handles the full inference pipeline:
        1. Retrieve the appropriate model from the registry
        2. Extract features (e.g., generate embeddings)
        3. Run model inference
        4. Return raw predictions

        Args:
            texts: List of code comment strings to classify
            language: Programming language context for model selection
            model_type: Type of model to use

        Returns:
            numpy array of predictions with shape (n_samples, n_labels).
            For multi-label classification, each row is a binary array.

        Raises:
            ValueError: If the requested model is not available or
                       if an unsupported feature/model type is specified
        """
        # Retrieve model entry from registry
        model_entry = self.registry.get_model(language, model_type)
        if not model_entry or "model" not in model_entry:
            raise ValueError(
                f"Model {model_type} not available for {language}"
            )

        model = model_entry["model"]

        # Handle CatBoost models
        if model_type == "catboost":
            if model_entry.get("feature_type") == "embeddings":
                # Generate embeddings using the SetFit sentence transformer
                embedder = model_entry.get("embedder")
                if embedder is None:
                    raise ValueError(
                        f"Embedder not loaded for {language}"
                    )

                # Encode texts to dense embeddings (no progress bar for API use)
                embeddings = embedder.encode(texts, show_progress_bar=False)

                # Run CatBoost prediction on embeddings
                return model.predict(embeddings)

            raise ValueError("Unsupported feature type for CatBoost")

        raise ValueError(f"Unknown model type: {model_type}")