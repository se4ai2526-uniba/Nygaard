"""Model Layer - ML model management (MVC architecture).

This module encapsulates all logic related to loading,
initialization, and prediction of machine learning models.
"""

import io
import logging
from pathlib import Path
import pickle
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
from setfit import SetFitModel
import torch

from nygaardcodecommentclassification import config

logger = logging.getLogger("models")

# Determine available device (CUDA if available, otherwise CPU)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Selected device for model loading: {DEVICE}")


class AdaptiveUnpickler(pickle.Unpickler):
    """Custom unpickler that loads on CUDA if available, otherwise on CPU."""

    def find_class(self, module: str, name: str) -> Any:
        """Find and return a class or function for unpickling.

        Overrides the default behavior to ensure PyTorch tensors are loaded
        on the appropriate device (CUDA or CPU).

        Args:
            module: Module name containing the class.
            name: Name of the class or function.

        Returns:
            The class or function object.
        """
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location=DEVICE)
        else:
            return super().find_class(module, name)


class ModelRegistry:
    """Central registry for ML models loaded in memory.

    Structure:
        registry[lang][model_type] = {
            "model": model_instance,
            "feature_type": str,
            "embedder": Optional[SetFitModel],
            "model_name": Optional[str]
        }

    Attributes:
        _registry: Internal dictionary storing all loaded models organized by language and type.
    """

    def __init__(self) -> None:
        """Initialize the ModelRegistry with an empty registry."""
        self._registry: Dict[str, Dict[str, Any]] = {}

    def load_all_models(self, models_dir: Path) -> None:
        """Scan and load all available models.

        Args:
            models_dir: Path to the models directory.
        """
        logger.info("Starting model loading into memory...")

        if not models_dir.exists():
            logger.error(f"Models directory not found: {models_dir}")
            return

        for lang_dir in models_dir.iterdir():
            if not lang_dir.is_dir():
                continue

            lang = lang_dir.name
            if lang not in self._registry:
                self._registry[lang] = {}

            # Load CatBoost models
            self._load_catboost_models(lang, lang_dir)

            # Load Sentence Transformer models
            self._load_sentence_transformer_models(lang, lang_dir)

        logger.info("Model loading completed.")

    def _load_catboost_models(self, lang: str, lang_dir: Path) -> None:
        """Load CatBoost models for a language.

        Args:
            lang: Programming language.
            lang_dir: Path to the language directory.
        """
        for feature_dir in lang_dir.iterdir():
            if feature_dir.is_dir() and feature_dir.name in config.FEATURE_TYPES:
                cb_path = feature_dir / "catboost.pkl"
                if cb_path.exists():
                    logger.info(f"Loading CatBoost for {lang} ({feature_dir.name})...")
                    try:
                        model = joblib.load(cb_path)

                        # Handle embedder for CatBoost
                        embedder = None
                        if feature_dir.name == "embeddings":
                            embedder_name = f"NLBSE/nlbse26_{lang}"
                            logger.info(f"Loading Embedder {embedder_name} for CatBoost...")
                            embedder = SetFitModel.from_pretrained(embedder_name)

                        self._registry[lang]["catboost"] = {
                            "model": model,
                            "feature_type": feature_dir.name,
                            "embedder": embedder,
                        }
                    except Exception as e:
                        logger.error(f"Error loading CatBoost for {lang}: {e}")

    def _load_sentence_transformer_models(self, lang: str, lang_dir: Path) -> None:
        """Load Sentence Transformer models for a language.

        Args:
            lang: Programming language.
            lang_dir: Path to the language directory.
        """
        st_dir = lang_dir / "sentence_transformers"
        if st_dir.exists():
            for model_name in config.SENTENCE_TRANSFORMER_MODELS.keys():
                model_dir = st_dir / model_name
                st_path = model_dir / "model.pkl"
                if st_path.exists():
                    logger.info(f"Loading SentenceTransformer {model_name} for {lang}...")
                    try:
                        # Joblib automatically handles PyTorch tensors and device mapping
                        # Load with joblib which was used to save
                        import joblib.externals.loky.backend.reduction as joblib_reduction

                        # Configure map_location for joblib/torch
                        original_load = torch.load
                        torch.load = lambda *args, **kwargs: original_load(
                            *args, **{**kwargs, "map_location": DEVICE}
                        )

                        try:
                            model = joblib.load(st_path)
                        finally:
                            torch.load = original_load

                        # Move model to appropriate device if it has .to() method
                        if hasattr(model, "to"):
                            model = model.to(DEVICE)

                        self._registry[lang]["sentence_transformer"] = {
                            "model": model,
                            "feature_type": "sentence_transformer",
                            "model_name": model_name,
                        }
                        # Load first available to save memory
                        break
                    except Exception as e:
                        logger.error(f"Error loading ST model for {lang}: {e}")

    def get_model(self, language: str, model_type: str) -> Optional[Dict[str, Any]]:
        """Retrieve a model from the registry.

        Args:
            language: Programming language.
            model_type: Type of model.

        Returns:
            Model entry dict or None if not found.
        """
        return self._registry.get(language, {}).get(model_type)

    def get_available_languages(self) -> List[str]:
        """Get list of available languages.

        Returns:
            List of language names.
        """
        return list(self._registry.keys())

    def get_available_model_types(self, language: str) -> List[str]:
        """Get available model types for a language.

        Args:
            language: Programming language.

        Returns:
            List of model type names.
        """
        return list(self._registry.get(language, {}).keys())

    def clear(self) -> None:
        """Clear the registry."""
        self._registry.clear()


class ModelPredictor:
    """Handles predictions using models from the registry.

    Attributes:
        registry: ModelRegistry instance containing all loaded models.
    """

    def __init__(self, model_registry: ModelRegistry) -> None:
        """Initialize the ModelPredictor.

        Args:
            model_registry: ModelRegistry instance with loaded models.
        """
        self.registry = model_registry

    def predict(self, texts: List[str], language: str, model_type: str) -> np.ndarray:
        """Execute multi-label prediction on texts.

        Args:
            texts: List of texts to classify.
            language: Programming language.
            model_type: Type of model ("catboost", "sentence_transformer").

        Returns:
            Numpy array of binary predictions (n_samples, n_labels).

        Raises:
            ValueError: If model is not available or misconfigured.
        """
        model_entry = self.registry.get_model(language, model_type)

        if not model_entry or "model" not in model_entry:
            raise ValueError(f"Model {model_type} not available for {language}")

        model = model_entry["model"]

        if model_type == "catboost":
            return self._predict_catboost(texts, model_entry)
        elif model_type == "sentence_transformer":
            return self._predict_sentence_transformer(texts, model)
        else:
            raise ValueError(f"Model type not supported: {model_type}")

    def _predict_catboost(self, texts: List[str], model_entry: Dict[str, Any]) -> np.ndarray:
        """Prediction with CatBoost.

        Args:
            texts: List of texts to classify.
            model_entry: Model entry from registry.

        Returns:
            Numpy array of predictions.

        Raises:
            ValueError: If embedder is missing or feature type is unsupported.
        """
        feature_type = model_entry.get("feature_type")

        if feature_type == "embeddings":
            embedder = model_entry.get("embedder")
            if not embedder:
                raise ValueError("Embedder missing for CatBoost with embeddings")

            # Generate embeddings on-the-fly
            embeddings = embedder.encode(texts, show_progress_bar=False)
            return model_entry["model"].predict(embeddings)
        else:
            raise ValueError(f"Feature type {feature_type} not supported via API")

    def _predict_sentence_transformer(self, texts: List[str], model: Any) -> np.ndarray:
        """Prediction with Sentence Transformer.

        Args:
            texts: List of texts to classify.
            model: Sentence transformer model.

        Returns:
            Numpy array of predictions.
        """
        return model.predict(texts)
