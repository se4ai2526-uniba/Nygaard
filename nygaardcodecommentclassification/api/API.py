"""View Layer - REST API for code comment classification (MVC architecture).

This module handles HTTP routing, input validation via Pydantic,
and response serialization. Application logic is delegated to the Controller layer.
"""

from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Any, Dict, List, Literal

from controllers import AppController, InvalidRequestError
from fastapi import FastAPI, HTTPException, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from nygaardcodecommentclassification import config

# --- Logging Configuration ---
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("api")

# --- Global Controller (MVC - Singleton) ---
app_controller = AppController()

# --- Pydantic Models (Data Schema - View) ---


class PredictionRequest(BaseModel):
    """Request model for prediction endpoint.

    Attributes:
        texts: List of comments/code snippets to classify.
        language: Programming language of the input.
        model_type: Type of model to use for prediction.
        feature_type: Feature subtype (used if model_type is catboost, e.g., 'embeddings').
    """

    texts: List[str] = Field(..., description="List of comments/code to classify", min_length=1)
    language: Literal["java", "python", "pharo"] = Field(
        ..., description="Programming language of the input"
    )
    model_type: Literal["sentence_transformer", "catboost"] = Field(
        default="sentence_transformer", description="Type of model to use"
    )
    feature_type: str = Field(
        default="sentence_transformer",
        description="Feature subtype (used if model_type is catboost, e.g., 'embeddings')",
    )


class PredictionResult(BaseModel):
    """Single prediction result.

    Attributes:
        text: Input text that was classified.
        labels: Predicted labels for the text.
    """

    text: str
    labels: List[str]


class PredictionResponse(BaseModel):
    """Response model for prediction endpoint.

    Attributes:
        results: List of prediction results.
        model_used: Name of the model used for prediction.
        language: Programming language used.
    """

    results: List[PredictionResult]
    model_used: str
    language: str


# --- Lifecycle Manager ---


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan context manager.

    Handles startup and shutdown operations for the FastAPI application.
    Delegates lifecycle management to the AppController.

    Args:
        app: FastAPI application instance.

    Yields:
        None: Control is yielded back to the application during its lifetime.
    """
    # Startup - delegate to controller
    app_controller.startup(config.MODELS_DIR)
    yield
    # Shutdown - delegate to controller
    app_controller.shutdown()


# --- App Initialization ---

app = FastAPI(
    title="Nygaard Code Comment Classification API",
    description="Multi-label classification API for code comments.",
    version="1.0",
    lifespan=lifespan,
)


# --- Endpoints ---

@app.get("/health", response_model=None)
async def health_check() -> Dict[str, Any]:
    """Health check endpoint.

    Returns:
        Dict with status and list of loaded languages.
    """
    return app_controller.get_prediction_controller().get_health_status()


@app.get("/models", response_model=None)
async def list_models() -> Dict[str, List[str]]:
    """List loaded models endpoint.

    Returns:
        Dict mapping languages to available model types.
    """
    return app_controller.get_prediction_controller().get_models_info()


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest) -> PredictionResponse:
    """Main prediction endpoint (JSON API).

    Accepts raw text without preprocessing and returns human-readable labels.
    Uses async to handle multiple concurrent requests.

    Example with curl::

        curl -X POST "http://localhost:9000/predict" 
             -H "Content-Type: application/json" 
             -d '{"texts": ["This method returns the max value"], "language": "java", "model_type": "catboost"}'

    Args:
        request: PredictionRequest with texts, language, and model type.

    Returns:
        PredictionResponse with predicted labels for each input text.

    Raises:
        HTTPException: 404 for validation errors, 500 for server errors.
    """
    try:
        import asyncio

        loop = asyncio.get_event_loop()
        prediction_ctrl = app_controller.get_prediction_controller()
        results_data = await loop.run_in_executor(
            None, 
            prediction_ctrl.predict_and_format,
            request.texts,
            request.language,
            request.model_type,
        )

        # Convert to Pydantic schema
        results = [PredictionResult(text=r["text"], labels=r["labels"]) for r in results_data]

        return PredictionResponse(
            results=results, model_used=request.model_type, language=request.language
        )

    except InvalidRequestError as e:
        # Client-side input errors with helpful details
        raise HTTPException(status_code=400, detail={"error": e.message, **(e.details or {})})
    except ValueError as e:
        # Generic validation errors
        raise HTTPException(status_code=400, detail=str(e))
    except KeyError as e:
        # Configuration errors
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        # Generic errors
        logger.error(f"Unhandled error in predict: {e}")
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")



if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=9000)
