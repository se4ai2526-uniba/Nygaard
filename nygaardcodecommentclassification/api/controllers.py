"""Controller Layer - Business logic for predictions (MVC architecture).

This module handles application logic, coordinating the Model layer
and preparing data for the View layer (API).
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from models import ModelPredictor, ModelRegistry
import numpy as np
import torch

from nygaardcodecommentclassification import config

logger = logging.getLogger("controllers")


class InvalidRequestError(Exception):
    """Raised when a prediction request is invalid (language/model not available).

    Attributes:
        message: Human-readable error message.
        details: Optional dictionary with helpful context (e.g., available languages/models).
    """

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        """Initialize error with message and optional details.

        Args:
            message: Human-readable error message.
            details: Optional dictionary with additional context.
        """
        super().__init__(message)
        self.message = message
        self.details = details or {}


class AppController:
    """Main application controller managing lifecycle and dependencies.

    This controller follows the MVC pattern by centralizing application state
    and coordinating between the Model layer (ModelRegistry) and View layer (API).

    Attributes:
        model_registry: Central registry for all ML models.
        prediction_controller: Controller for handling predictions.
    """

    _instance: "AppController | None" = None

    def __new__(cls) -> "AppController":
        """Singleton pattern to ensure single instance across the application."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        """Initialize the AppController (only once due to singleton)."""
        if self._initialized:
            return
        self.model_registry = ModelRegistry()
        self.prediction_controller = PredictionController(self.model_registry)
        self._initialized = True
        logger.info("AppController initialized")

    def startup(self, models_dir: Path) -> None:
        """Application startup - load all models.

        Args:
            models_dir: Path to the models directory.
        """
        logger.info("AppController startup: loading models...")
        self.model_registry.load_all_models(models_dir)

    def shutdown(self) -> None:
        """Application shutdown - release resources."""
        logger.info("AppController shutdown: releasing resources...")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.model_registry.clear()
        logger.info("Resources released and cache cleared.")

    def get_prediction_controller(self) -> "PredictionController":
        """Get the prediction controller instance.

        Returns:
            PredictionController instance.
        """
        return self.prediction_controller


class PredictionController:
    """Controller for handling prediction requests.

    Coordinates model validation, prediction execution, and result formatting.

    Attributes:
        registry: ModelRegistry instance containing loaded models.
        predictor: ModelPredictor instance for executing predictions.
    """

    def __init__(self, model_registry: ModelRegistry) -> None:
        """Initialize the PredictionController.

        Args:
            model_registry: ModelRegistry instance with loaded models.
        """
        self.registry = model_registry
        self.predictor = ModelPredictor(model_registry)

    def validate_request(self, language: str, model_type: str) -> Dict[str, Any]:
        """Validate a prediction request.

        Args:
            language: Requested programming language.
            model_type: Requested model type.

        Returns:
            Dict with "valid": bool and "error": Optional[str].
        """
        # Check if language is available
        available_languages = self.registry.get_available_languages()
        if language not in available_languages:
            return {
                "valid": False,
                "error": f"Language '{language}' not available",
                "available_languages": available_languages,
            }

        # Check if model type is available
        available_types = self.registry.get_available_model_types(language)
        if model_type not in available_types:
            return {
                "valid": False,
                "error": f"Model '{model_type}' not available for {language}",
                "available_models": available_types,
            }

        # Check model integrity
        model_entry = self.registry.get_model(language, model_type)
        if not isinstance(model_entry, dict) or "model" not in model_entry:
            return {"valid": False, "error": "Model not properly initialized"}

        return {"valid": True, "error": None}

    def predict_and_format(
        self, texts: List[str], language: str, model_type: str
    ) -> List[Dict[str, Any]]:
        """Execute prediction and format results with human-readable labels.

        Args:
            texts: List of texts to classify.
            language: Programming language.
            model_type: Type of model to use.

        Returns:
            List of dicts with "text" and "labels" (human-readable strings).

        Raises:
            ValueError: If validation fails.
            KeyError: If labels are not configured.
        """
        # Validation
        validation = self.validate_request(language, model_type)
        if not validation["valid"]:
            # Promote to structured exception with helpful details
            details: Dict[str, Any] = {}
            if "available_languages" in validation:
                details["available_languages"] = validation["available_languages"]
            if "available_models" in validation:
                details["available_models"] = validation["available_models"]
            raise InvalidRequestError(validation["error"], details)

        # Prediction
        try:
            y_pred = self.predictor.predict(texts, language, model_type)
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            raise

        # Map to human-readable labels
        try:
            labels_map = config.LABELS[language]
        except KeyError:
            raise KeyError(f"Labels map missing in config for {language}")

        results = []
        for i, text_input in enumerate(texts):
            # y_pred[i] is the binary array (e.g., [0, 1, 0])
            row_pred = y_pred[i]

            # Indices where there's a 1
            predicted_indices = np.where(row_pred == 1)[0]

            # Get label strings
            predicted_labels = [labels_map[idx] for idx in predicted_indices]

            results.append({"text": text_input, "labels": predicted_labels})

        return results

    def get_health_status(self) -> Dict[str, Any]:
        """Get system health status.

        Returns:
            Dict with status and loaded languages.
        """
        return {"status": "ok", "loaded_languages": self.registry.get_available_languages()}

    def get_models_info(self) -> Dict[str, List[str]]:
        """Get information about loaded models.

        Returns:
            Dict mapping languages to available model types.
        """
        info = {}
        for lang in self.registry.get_available_languages():
            info[lang] = self.registry.get_available_model_types(lang)
        return info
