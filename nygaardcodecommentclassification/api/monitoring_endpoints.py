"""Monitoring API endpoints for drift detection.

This module provides FastAPI endpoints for:
- Simulating drifted data for testing
- Running drift detection using DeepChecks
- Retrieving drift reports
- Managing monitoring data
"""

import logging
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from nygaardcodecommentclassification import config
from nygaardcodecommentclassification.monitoring.drift import (
    clear_monitoring_data,
    run_drift_check,
    simulate_drift_data,
)

router = APIRouter(prefix="/monitoring", tags=["monitoring"])
logger = logging.getLogger(__name__)


@router.post("/drift/{language}/simulate")
async def trigger_drift_simulation(
    language: str,
    n_samples: int = Query(
        default=100, ge=10, le=5000, description="Number of samples to generate"
    ),
    drift_mode: Literal["label_swap", "label_skew", "random_labels"] = Query(
        default="label_swap",
        description="Type of drift to simulate: label_swap (rotate labels), label_skew (bias towards few labels), random_labels (completely random)",
    ),
    drift_intensity: float = Query(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Proportion of samples to apply drift to (0.0 to 1.0)",
    ),
):
    """Generate synthetic drifted data for the specified language to test monitoring.

    Takes real comments from the training dataset and modifies their labels
    to simulate concept drift in a multilabel classification context.

    - **label_swap**: Rotates the label vector, swapping label assignments
    - **label_skew**: Heavily biases labels towards 1-2 dominant classes
    - **random_labels**: Completely random multilabel assignment

    WARNING: This overwrites the current monitoring data for the language.
    """
    if language not in config.LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported language: {language}. Must be one of {config.LANGUAGES}",
        )

    try:
        output_path = simulate_drift_data(
            language=language,
            n_samples=n_samples,
            drift_mode=drift_mode,
            drift_intensity=drift_intensity,
        )
        return {
            "message": f"Generated {n_samples} drifted samples for {language}",
            "drift_mode": drift_mode,
            "drift_intensity": drift_intensity,
            "output_path": str(output_path),
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Drift simulation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/drift/{language}")
async def trigger_drift_check(language: str):
    """Trigger a drift check for the specified language using DeepChecks.

    Compares the current monitoring data against the training data to detect:
    - **Label Drift**: Changes in label distribution
    - **Property Drift**: Changes in text properties (length, vocabulary, etc.)

    Returns a summary with drift scores and generates an HTML report.
    """
    if language not in config.LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported language: {language}. Must be one of {config.LANGUAGES}",
        )

    try:
        results = run_drift_check(language)
        return {
            "message": "Drift check completed",
            "language": language,
            "has_drift": results["has_drift"],
            "label_drift_score": results["label_drift_score"],
            "report_path": results.get("report_path"),
            "details": results.get("details", {}),
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Drift check failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/drift/{language}/report")
async def get_drift_report(language: str):
    """Get the latest drift report for the specified language as an HTML file."""
    if language not in config.LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported language: {language}. Must be one of {config.LANGUAGES}",
        )

    report_path = Path(f"reports/monitoring/{language}_drift_report.html")

    if not report_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Report not found for {language}. Run a drift check first.",
        )

    return FileResponse(
        report_path,
        media_type="text/html",
        filename=f"{language}_drift_report.html",
    )


@router.delete("/drift/{language}/data")
async def clear_drift_data(language: str):
    """Clear all monitoring data for the specified language.

    This removes the current monitoring CSV file and any associated embeddings.
    """
    if language not in config.LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported language: {language}. Must be one of {config.LANGUAGES}",
        )

    try:
        clear_monitoring_data(language)
        return {"message": f"Monitoring data cleared for {language}"}
    except Exception as e:
        logger.error(f"Failed to clear monitoring data: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/languages")
async def get_supported_languages():
    """Get the list of supported programming languages for drift monitoring."""
    return {
        "languages": config.LANGUAGES,
        "labels": config.LABELS,
    }
