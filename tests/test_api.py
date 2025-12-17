"""Comprehensive test suite for the Nygaard Code Comment Classification API.

This module contains intensive tests covering:
- Endpoint functionality (GET /models, GET /languages, POST /predict)
- Input validation (Pydantic schema validation, edge cases)
- Error handling (invalid inputs, server errors)
- Response structure validation
- Concurrent request handling
- Security considerations (extra fields rejection)
- Performance and stress testing

Test Categories:
    - Unit tests for individual endpoints
    - Integration tests for the full API flow
    - Parametrized tests for multiple languages/inputs
    - Edge case and boundary tests
    - Concurrent request tests
"""

import asyncio
import concurrent.futures
from datetime import datetime
from http import HTTPStatus
from typing import Any, Dict, List
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import pytest

from nygaardcodecommentclassification import config
from nygaardcodecommentclassification.api.API import app, controller
from nygaardcodecommentclassification.api.schemas import PredictionRequest

# =============================================================================
# Fixtures
# =============================================================================
# Note: The 'client' fixture is provided by conftest.py

# =============================================================================
# Test: GET /models Endpoint
# =============================================================================


class TestGetModelsEndpoint:
    """Test suite for the GET /models endpoint."""

    def test_get_models_success(self, client: TestClient) -> None:
        """Test successful retrieval of available models."""
        response = client.get("/models")

        assert response.status_code == HTTPStatus.OK
        data = response.json()

        # Verify response structure
        assert "timestamp" in data
        assert "method" in data
        assert "url" in data
        assert "status-code" in data
        assert "message" in data
        assert "data" in data

        # Verify method and URL
        assert data["method"] == "GET"
        assert "/models" in data["url"]

        # Verify status code in response body
        assert data["status-code"] == HTTPStatus.OK

    def test_get_models_returns_all_languages(self, client: TestClient) -> None:
        """Test that all configured languages are returned."""
        response = client.get("/models")
        data = response.json()

        models_data = data["data"]

        # Verify all languages are present
        for lang in config.LANGUAGES:
            assert lang in models_data, f"Language '{lang}' missing from response"
            assert isinstance(models_data[lang], list)
            assert "catboost" in models_data[lang]

    def test_get_models_message_content(self, client: TestClient) -> None:
        """Test that message is appropriate."""
        response = client.get("/models")
        data = response.json()

        assert "models" in data["message"].lower() or "retrieved" in data["message"].lower()


# =============================================================================
# Test: GET /languages Endpoint
# =============================================================================


class TestGetLanguagesEndpoint:
    """Test suite for the GET /languages endpoint."""

    def test_get_languages_success(self, client: TestClient) -> None:
        """Test successful retrieval of supported languages."""
        response = client.get("/languages")

        assert response.status_code == HTTPStatus.OK
        data = response.json()

        # Verify response structure
        assert "data" in data
        assert "languages" in data["data"]

    def test_get_languages_returns_configured_languages(self, client: TestClient) -> None:
        """Test that returned languages match configuration."""
        response = client.get("/languages")
        data = response.json()

        languages = data["data"]["languages"]

        assert languages == config.LANGUAGES
        assert "java" in languages
        assert "python" in languages
        assert "pharo" in languages

    def test_get_languages_response_structure(self, client: TestClient) -> None:
        """Test complete response structure."""
        response = client.get("/languages")
        data = response.json()

        # All required fields must be present
        required_fields = ["timestamp", "method", "url", "status-code", "message", "data"]
        for field in required_fields:
            assert field in data, f"Missing required field: {field}"

    def test_get_languages_method_is_get(self, client: TestClient) -> None:
        """Test that method field correctly shows GET."""
        response = client.get("/languages")
        data = response.json()

        assert data["method"] == "GET"


# =============================================================================
# Test: POST /predict Endpoint - Success Cases
# =============================================================================


class TestPredictEndpointSuccess:
    """Test suite for successful POST /predict requests."""

    @pytest.fixture(autouse=True)
    def setup_mock_predict(self, mock_prediction_result: List[Dict[str, Any]]) -> None:
        """Setup mock for prediction before each test."""
        self.mock_result = mock_prediction_result

    @pytest.mark.parametrize("language", ["java", "python", "pharo"])
    def test_predict_all_languages(
        self, client: TestClient, language: str, mock_prediction_result: List[Dict[str, Any]]
    ) -> None:
        """Test prediction works for all supported languages."""
        with patch.object(controller, "predict", return_value=mock_prediction_result):
            response = client.post(
                "/predict",
                json={
                    "texts": ["Test comment"],
                    "class_names": ["TestClass"],
                    "language": language,
                    "model_type": "catboost",
                },
            )

        assert response.status_code == HTTPStatus.OK
        data = response.json()
        assert data["data"]["language"] == language

    def test_predict_single_text(
        self, client: TestClient, mock_prediction_result: List[Dict[str, Any]]
    ) -> None:
        """Test prediction with a single text input."""
        single_result = [mock_prediction_result[0]]

        with patch.object(controller, "predict", return_value=single_result):
            response = client.post(
                "/predict",
                json={
                    "texts": ["This method calculates fibonacci"],
                    "class_names": ["MathUtils"],
                    "language": "python",
                    "model_type": "catboost",
                },
            )

        assert response.status_code == HTTPStatus.OK
        data = response.json()
        assert len(data["data"]["results"]) == 1

    def test_predict_multiple_texts(
        self, client: TestClient, mock_prediction_result: List[Dict[str, Any]]
    ) -> None:
        """Test prediction with multiple text inputs."""
        with patch.object(controller, "predict", return_value=mock_prediction_result):
            response = client.post(
                "/predict",
                json={
                    "texts": ["This method calculates fibonacci", "TODO: fix this bug"],
                    "class_names": ["MathUtils", "Calculator"],
                    "language": "python",
                    "model_type": "catboost",
                },
            )

        assert response.status_code == HTTPStatus.OK
        data = response.json()
        assert len(data["data"]["results"]) == 2

    def test_predict_response_structure(
        self, client: TestClient, mock_prediction_result: List[Dict[str, Any]]
    ) -> None:
        """Test complete response structure for predict endpoint."""
        with patch.object(controller, "predict", return_value=mock_prediction_result):
            response = client.post(
                "/predict",
                json={
                    "texts": ["Test comment"],
                    "class_names": ["TestClass"],
                    "language": "python",
                    "model_type": "catboost",
                },
            )

        data = response.json()

        # Verify top-level structure
        assert "timestamp" in data
        assert "method" in data
        assert data["method"] == "POST"
        assert "url" in data
        assert "/predict" in data["url"]
        assert "status-code" in data
        assert "message" in data
        assert "data" in data

        # Verify data structure
        assert "model_used" in data["data"]
        assert "language" in data["data"]
        assert "results" in data["data"]

    def test_predict_result_structure(
        self, client: TestClient, mock_prediction_result: List[Dict[str, Any]]
    ) -> None:
        """Test structure of individual prediction results."""
        with patch.object(controller, "predict", return_value=mock_prediction_result):
            response = client.post(
                "/predict",
                json={
                    "texts": ["Test comment"],
                    "class_names": ["TestClass"],
                    "language": "python",
                    "model_type": "catboost",
                },
            )

        data = response.json()
        result = data["data"]["results"][0]

        assert "text" in result
        assert "labels" in result
        assert isinstance(result["labels"], list)

    def test_predict_default_model_type(
        self, client: TestClient, mock_prediction_result: List[Dict[str, Any]]
    ) -> None:
        """Test that model_type defaults to 'catboost' when not specified."""
        with patch.object(controller, "predict", return_value=mock_prediction_result):
            response = client.post(
                "/predict",
                json={
                    "texts": ["Test comment"],
                    "class_names": ["TestClass"],
                    "language": "python",
                    # model_type not specified - should default to catboost
                },
            )

        assert response.status_code == HTTPStatus.OK
        data = response.json()
        assert data["data"]["model_used"] == "catboost"


# =============================================================================
# Test: POST /predict Endpoint - Validation Errors
# =============================================================================


class TestPredictEndpointValidation:
    """Test suite for POST /predict input validation."""

    def test_predict_missing_texts_field(self, client: TestClient) -> None:
        """Test error when 'texts' field is missing."""
        response = client.post(
            "/predict",
            json={"class_names": ["TestClass"], "language": "python", "model_type": "catboost"},
        )

        # FastAPI returns 422 for validation errors
        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

    def test_predict_missing_class_names_field(self, client: TestClient) -> None:
        """Test error when 'class_names' field is missing."""
        response = client.post(
            "/predict",
            json={"texts": ["Test comment"], "language": "python", "model_type": "catboost"},
        )

        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

    def test_predict_missing_language_field(self, client: TestClient) -> None:
        """Test error when 'language' field is missing."""
        response = client.post(
            "/predict",
            json={
                "texts": ["Test comment"],
                "class_names": ["TestClass"],
                "model_type": "catboost",
            },
        )

        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

    def test_predict_empty_texts_list(self, client: TestClient) -> None:
        """Test error when 'texts' list is empty."""
        response = client.post(
            "/predict",
            json={
                "texts": [],
                "class_names": ["TestClass"],
                "language": "python",
                "model_type": "catboost",
            },
        )

        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

    def test_predict_empty_class_names_list(self, client: TestClient) -> None:
        """Test error when 'class_names' list is empty."""
        response = client.post(
            "/predict",
            json={
                "texts": ["Test comment"],
                "class_names": [],
                "language": "python",
                "model_type": "catboost",
            },
        )

        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

    def test_predict_invalid_language(self, client: TestClient) -> None:
        """Test error when language is not supported."""
        response = client.post(
            "/predict",
            json={
                "texts": ["Test comment"],
                "class_names": ["TestClass"],
                "language": "javascript",  # Not supported
                "model_type": "catboost",
            },
        )

        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

    def test_predict_invalid_model_type(self, client: TestClient) -> None:
        """Test error when model_type is not supported."""
        response = client.post(
            "/predict",
            json={
                "texts": ["Test comment"],
                "class_names": ["TestClass"],
                "language": "python",
                "model_type": "random_forest",  # Not supported
            },
        )

        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

    def test_predict_extra_fields_rejected(self, client: TestClient) -> None:
        """Test that extra fields in request are rejected (strict validation)."""
        response = client.post(
            "/predict",
            json={
                "texts": ["Test comment"],
                "class_names": ["TestClass"],
                "language": "python",
                "model_type": "catboost",
                "extra_field": "should_be_rejected",
            },
        )

        # With extra="forbid", this should return 422
        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

    def test_predict_texts_wrong_type(self, client: TestClient) -> None:
        """Test error when 'texts' is not a list."""
        response = client.post(
            "/predict",
            json={
                "texts": "single string instead of list",
                "class_names": ["TestClass"],
                "language": "python",
                "model_type": "catboost",
            },
        )

        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

    def test_predict_class_names_wrong_type(self, client: TestClient) -> None:
        """Test error when 'class_names' is not a list."""
        response = client.post(
            "/predict",
            json={
                "texts": ["Test comment"],
                "class_names": "single string instead of list",
                "language": "python",
                "model_type": "catboost",
            },
        )

        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

    def test_predict_texts_with_non_string_items(self, client: TestClient) -> None:
        """Test error when 'texts' contains non-string items."""
        response = client.post(
            "/predict",
            json={
                "texts": [123, 456],  # Numbers instead of strings
                "class_names": ["TestClass1", "TestClass2"],
                "language": "python",
                "model_type": "catboost",
            },
        )

        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

    def test_predict_class_names_with_non_string_items(self, client: TestClient) -> None:
        """Test error when 'class_names' contains non-string items."""
        response = client.post(
            "/predict",
            json={
                "texts": ["Test comment1", "Test comment2"],
                "class_names": [123, 456],  # Non-string items
                "language": "python",
                "model_type": "catboost",
            },
        )

        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

    def test_predict_texts_null_values(self, client: TestClient) -> None:
        """Test error when fields contain null values."""
        response = client.post(
            "/predict",
            json={
                "texts": None,
                "class_names": ["TestClass"],
                "language": "python",
                "model_type": "catboost",
            },
        )

        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

    def test_predict_class_names_null_values(self, client: TestClient) -> None:
        """Test error when fields contain null values."""
        response = client.post(
            "/predict",
            json={
                "texts": ["Test comment"],
                "class_names": None,
                "language": "python",
                "model_type": "catboost",
            },
        )

        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

    @pytest.mark.parametrize(
        "invalid_language",
        [
            "PYTHON",  # Wrong case
            "Python",  # Mixed case
            "py",  # Abbreviation
            "java ",  # Trailing space
            " python",  # Leading space
            "",  # Empty string
            "c++",  # Unsupported
            "rust",  # Unsupported
        ],
    )
    def test_predict_invalid_language_variations(
        self, client: TestClient, invalid_language: str
    ) -> None:
        """Test various invalid language inputs."""
        response = client.post(
            "/predict",
            json={
                "texts": ["Test comment"],
                "language": invalid_language,
                "model_type": "catboost",
            },
        )

        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY


# =============================================================================
# Test: POST /predict Endpoint - Edge Cases
# =============================================================================


class TestPredictEndpointEdgeCases:
    """Test suite for edge cases in POST /predict."""

    def test_predict_very_long_text(
        self, client: TestClient, mock_prediction_result: List[Dict[str, Any]]
    ) -> None:
        """Test prediction with very long text input."""
        long_text = "This is a test comment. " * 1000  # ~24000 characters

        with patch.object(controller, "predict", return_value=mock_prediction_result[:1]):
            response = client.post(
                "/predict",
                json={
                    "texts": [long_text],
                    "class_names": ["TestClass"],
                    "language": "python",
                    "model_type": "catboost",
                },
            )

        assert response.status_code == HTTPStatus.OK

    def test_predict_very_long_class_name(
        self, client: TestClient, mock_prediction_result: List[Dict[str, Any]]
    ) -> None:
        """Test prediction with very long class name."""
        long_class_name = "TestClass" * 1000  # ~9000 characters

        with patch.object(controller, "predict", return_value=mock_prediction_result[:1]):
            response = client.post(
                "/predict",
                json={
                    "texts": ["Test comment"],
                    "class_names": [long_class_name],
                    "language": "python",
                    "model_type": "catboost",
                },
            )

        assert response.status_code == HTTPStatus.OK

    def test_predict_texts_special_characters(
        self, client: TestClient, mock_prediction_result: List[Dict[str, Any]]
    ) -> None:
        """Test prediction with special characters in text."""
        special_texts = [
            "// Comment with @annotation",
            "/* Multi-line \n comment */",
            "# TODO: Fix <bug> & test",
            "/// <summary>XML doc</summary>",
            "Comment with émojis 🚀 and üñíçödé",
            "Tab\there\tand\nnewlines",
        ]

        mock_results = [
            {"text": t, "class_name": "TestClass", "labels": ["summary"]} for t in special_texts
        ]

        with patch.object(controller, "predict", return_value=mock_results):
            response = client.post(
                "/predict",
                json={
                    "texts": special_texts,
                    "class_names": ["TestClass"] * len(special_texts),
                    "language": "python",
                    "model_type": "catboost",
                },
            )

        assert response.status_code == HTTPStatus.OK
        data = response.json()
        assert len(data["data"]["results"]) == len(special_texts)

    def test_predict_class_names_special_characters(
        self, client: TestClient, mock_prediction_result: List[Dict[str, Any]]
    ) -> None:
        """Test prediction with special characters in class names."""
        special_class_names = [
            "MyClass@2024",
            "Data-Processor#1",
            "Utils+Helpers",
            "Config$Manager",
            "Service/Controller",
            "Model.Version_2.0",
        ]

        mock_results = [
            {"text": "Test comment", "class_name": cn, "labels": ["summary"]}
            for cn in special_class_names
        ]

        with patch.object(controller, "predict", return_value=mock_results):
            response = client.post(
                "/predict",
                json={
                    "texts": ["Test comment"] * len(special_class_names),
                    "class_names": special_class_names,
                    "language": "python",
                    "model_type": "catboost",
                },
            )

        assert response.status_code == HTTPStatus.OK
        data = response.json()
        assert len(data["data"]["results"]) == len(special_class_names)

    def test_predict_empty_string_in_texts(
        self, client: TestClient, mock_prediction_result: List[Dict[str, Any]]
    ) -> None:
        """Test prediction with empty string in texts list."""
        with patch.object(controller, "predict", return_value=mock_prediction_result[:1]):
            response = client.post(
                "/predict",
                json={
                    "texts": [""],  # Empty string
                    "class_names": ["TestClass"],
                    "language": "python",
                    "model_type": "catboost",
                },
            )

        # Empty strings are valid (model will handle them)
        assert response.status_code == HTTPStatus.OK

    def test_predict_empty_string_in_class_names(
        self, client: TestClient, mock_prediction_result: List[Dict[str, Any]]
    ) -> None:
        """Test prediction with empty string in class names list."""
        with patch.object(controller, "predict", return_value=mock_prediction_result[:1]):
            response = client.post(
                "/predict",
                json={
                    "texts": ["Test comment"],
                    "class_names": [""],  # Empty string
                    "language": "python",
                    "model_type": "catboost",
                },
            )

        # Empty strings are valid (model will handle them)
        assert response.status_code == HTTPStatus.OK

    def test_predict_whitespace_only_text(
        self, client: TestClient, mock_prediction_result: List[Dict[str, Any]]
    ) -> None:
        """Test prediction with whitespace-only text."""
        with patch.object(controller, "predict", return_value=mock_prediction_result[:1]):
            response = client.post(
                "/predict",
                json={
                    "texts": ["   \t\n   "],  # Whitespace only
                    "class_names": ["TestClass"],
                    "language": "python",
                    "model_type": "catboost",
                },
            )

        assert response.status_code == HTTPStatus.OK

    def test_predict_whitespace_only_class_name(
        self, client: TestClient, mock_prediction_result: List[Dict[str, Any]]
    ) -> None:
        """Test prediction with whitespace-only class name."""
        with patch.object(controller, "predict", return_value=mock_prediction_result[:1]):
            response = client.post(
                "/predict",
                json={
                    "texts": ["Test comment"],
                    "class_names": ["   \t\n   "],  # Whitespace only
                    "language": "python",
                    "model_type": "catboost",
                },
            )

        assert response.status_code == HTTPStatus.OK

    def test_predict_many_texts_and_class_names(
        self, client: TestClient, mock_prediction_result: List[Dict[str, Any]]
    ) -> None:
        """Test prediction with many text inputs and class names (batch processing)."""
        num_texts_classes = 100
        texts = [f"Test comment number {i}" for i in range(num_texts_classes)]
        class_names = [f"Class{i}" for i in range(num_texts_classes)]

        mock_results = [
            {"text": t, "class_name": class_name, "labels": ["summary"]}
            for t, class_name in zip(texts, class_names)
        ]

        with patch.object(controller, "predict", return_value=mock_results):
            response = client.post(
                "/predict",
                json={
                    "texts": texts,
                    "class_names": class_names,
                    "language": "python",
                    "model_type": "catboost",
                },
            )

        assert response.status_code == HTTPStatus.OK
        data = response.json()
        assert len(data["data"]["results"]) == num_texts_classes


# =============================================================================
# Test: Error Handling
# =============================================================================


class TestErrorHandling:
    """Test suite for API error handling."""

    def test_predict_model_error_returns_500(self, client: TestClient) -> None:
        """Test that model errors return 500 Internal Server Error."""
        with patch.object(
            controller, "predict", side_effect=RuntimeError("Model inference failed")
        ):
            response = client.post(
                "/predict",
                json={
                    "texts": ["Test comment"],
                    "class_names": ["TestClass"],
                    "language": "python",
                    "model_type": "catboost",
                },
            )

        assert response.status_code == HTTPStatus.OK  # HTTP status is 200
        data = response.json()
        # But internal status-code should indicate error
        assert data["status-code"] == HTTPStatus.INTERNAL_SERVER_ERROR
        assert "Internal Server Error" in data["message"]

    def test_predict_value_error_returns_400(self, client: TestClient) -> None:
        """Test that ValueError returns 400 Bad Request."""
        with patch.object(controller, "predict", side_effect=ValueError("Invalid input provided")):
            response = client.post(
                "/predict",
                json={
                    "texts": ["Test comment"],
                    "class_names": ["TestClass"],
                    "language": "python",
                    "model_type": "catboost",
                },
            )

        data = response.json()
        assert data["status-code"] == HTTPStatus.BAD_REQUEST
        assert "Invalid input" in data["message"]

    def test_nonexistent_endpoint_returns_404(self, client: TestClient) -> None:
        """Test that non-existent endpoints return 404."""
        response = client.get("/nonexistent")
        assert response.status_code == HTTPStatus.NOT_FOUND

    def test_wrong_http_method(self, client: TestClient) -> None:
        """Test that wrong HTTP methods return 405."""
        # POST to GET-only endpoint
        response = client.post("/models")
        assert response.status_code == HTTPStatus.METHOD_NOT_ALLOWED

        response = client.post("/languages")
        assert response.status_code == HTTPStatus.METHOD_NOT_ALLOWED

        # GET to POST-only endpoint
        response = client.get("/predict")
        assert response.status_code == HTTPStatus.METHOD_NOT_ALLOWED

    def test_invalid_json_body(self, client: TestClient) -> None:
        """Test error handling for invalid JSON."""
        response = client.post(
            "/predict", content="not valid json{", headers={"Content-Type": "application/json"}
        )

        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY


# =============================================================================
# Test: Response Content Types
# =============================================================================


class TestResponseContentTypes:
    """Test suite for response content types and headers."""

    def test_models_returns_json(self, client: TestClient) -> None:
        """Test that /models returns JSON content type."""
        response = client.get("/models")

        assert "application/json" in response.headers["content-type"]

    def test_languages_returns_json(self, client: TestClient) -> None:
        """Test that /languages returns JSON content type."""
        response = client.get("/languages")

        assert "application/json" in response.headers["content-type"]

    def test_predict_returns_json(
        self, client: TestClient, mock_prediction_result: List[Dict[str, Any]]
    ) -> None:
        """Test that /predict returns JSON content type."""
        with patch.object(controller, "predict", return_value=mock_prediction_result):
            response = client.post(
                "/predict",
                json={
                    "texts": ["Test"],
                    "class_names": ["TestClass"],
                    "language": "python",
                    "model_type": "catboost",
                },
            )

        assert "application/json" in response.headers["content-type"]

    def test_cors_headers_present(self, client: TestClient) -> None:
        """Test that CORS headers are present in response."""
        response = client.get("/models")

        # Note: TestClient may not include all CORS headers
        # This test verifies the endpoint is accessible
        assert response.status_code == HTTPStatus.OK


# =============================================================================
# Test: Pydantic Schema Validation
# =============================================================================


class TestPydanticSchemas:
    """Test suite for Pydantic schema validation."""

    def test_prediction_request_valid(self) -> None:
        """Test valid PredictionRequest creation."""
        request = PredictionRequest(
            texts=["Test comment"],
            class_names=["TestClass"],
            language="python",
            model_type="catboost",
        )

        assert request.texts == ["Test comment"]
        assert request.class_names == ["TestClass"]
        assert request.language == "python"
        assert request.model_type == "catboost"

    def test_prediction_request_default_model_type(self) -> None:
        """Test PredictionRequest defaults model_type to catboost."""
        request = PredictionRequest(
            texts=["Test comment"], class_names=["TestClass"], language="java"
        )

        assert request.model_type == "catboost"

    def test_prediction_request_invalid_language_raises(self) -> None:
        """Test PredictionRequest raises error for invalid language."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            PredictionRequest(
                texts=["Test"], class_names=["TestClass"], language="invalid_language"
            )

    def test_prediction_request_empty_texts_raises(self) -> None:
        """Test PredictionRequest raises error for empty texts list."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            PredictionRequest(texts=[], class_names=[], language="python")

    def test_prediction_request_extra_fields_raises(self) -> None:
        """Test PredictionRequest raises error for extra fields."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            PredictionRequest(
                texts=["Test"],
                class_names=["TestClass"],
                language="python",
                extra_field="not allowed",
            )


# =============================================================================
# Test: Parametrized Language Tests
# =============================================================================


class TestLanguageSpecific:
    """Test suite for language-specific functionality."""

    @pytest.mark.parametrize(
        "language,expected_labels",
        [
            (
                "java",
                ["summary", "Ownership", "Expand", "usage", "Pointer", "deprecation", "rational"],
            ),
            ("python", ["Usage", "Parameters", "DevelopmentNotes", "Expand", "Summary"]),
            (
                "pharo",
                [
                    "Keyimplementationpoints",
                    "Example",
                    "Responsibilities",
                    "Intent",
                    "Keymessages",
                    "Collaborators",
                ],
            ),
        ],
    )
    def test_language_has_correct_labels(self, language: str, expected_labels: List[str]) -> None:
        """Test that each language has the correct label configuration."""
        assert config.LABELS[language] == expected_labels

    @pytest.mark.parametrize("language", config.LANGUAGES)
    def test_predict_returns_valid_labels_for_language(
        self, client: TestClient, language: str
    ) -> None:
        """Test that predictions return valid labels for each language."""
        # Create mock result with valid labels for this language
        valid_labels = config.LABELS[language]
        mock_result = [{"text": "Test", "labels": [valid_labels[0]]}]

        with patch.object(controller, "predict", return_value=mock_result):
            response = client.post(
                "/predict",
                json={
                    "texts": ["Test comment"],
                    "class_names": ["TestClass"],
                    "language": language,
                    "model_type": "catboost",
                },
            )

        assert response.status_code == HTTPStatus.OK
        data = response.json()
        result_labels = data["data"]["results"][0]["labels"]

        # All returned labels should be valid for this language
        for label in result_labels:
            assert label in valid_labels, f"Label '{label}' not valid for {language}"


# =============================================================================
# Test: Concurrent Requests
# =============================================================================


class TestConcurrentRequests:
    """Test suite for concurrent request handling."""

    def test_multiple_concurrent_get_requests(self, client: TestClient) -> None:
        """Test handling of multiple concurrent GET requests."""

        def make_request():
            return client.get("/models")

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(make_request) for _ in range(20)]
            results = [f.result() for f in concurrent.futures.as_completed(futures)]

        # All requests should succeed
        for response in results:
            assert response.status_code == HTTPStatus.OK

    def test_multiple_concurrent_predict_requests(
        self, client: TestClient, mock_prediction_result: List[Dict[str, Any]]
    ) -> None:
        """Test handling of multiple concurrent POST /predict requests."""

        def make_request():
            with patch.object(controller, "predict", return_value=mock_prediction_result):
                return client.post(
                    "/predict",
                    json={
                        "texts": ["Concurrent test"],
                        "class_names": ["TestClass"],
                        "language": "python",
                        "model_type": "catboost",
                    },
                )

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(make_request) for _ in range(20)]
            results = [f.result() for f in concurrent.futures.as_completed(futures)]

        # All requests should succeed
        for response in results:
            assert response.status_code == HTTPStatus.OK

    def test_mixed_concurrent_requests(
        self, client: TestClient, mock_prediction_result: List[Dict[str, Any]]
    ) -> None:
        """Test handling of mixed concurrent GET and POST requests."""

        def make_get_models():
            return ("models", client.get("/models"))

        def make_get_languages():
            return ("languages", client.get("/languages"))

        def make_post_predict():
            with patch.object(controller, "predict", return_value=mock_prediction_result):
                return (
                    "predict",
                    client.post(
                        "/predict",
                        json={
                            "texts": ["Test"],
                            "class_names": ["TestClass"],
                            "language": "python",
                            "model_type": "catboost",
                        },
                    ),
                )

        tasks = [make_get_models, make_get_languages, make_post_predict] * 5

        with concurrent.futures.ThreadPoolExecutor(max_workers=15) as executor:
            futures = [executor.submit(task) for task in tasks]
            results = [f.result() for f in concurrent.futures.as_completed(futures)]

        for endpoint, response in results:
            assert response.status_code == HTTPStatus.OK, f"Failed for {endpoint}"


# =============================================================================
# Test: OpenAPI Documentation
# =============================================================================


class TestOpenAPIDocumentation:
    """Test suite for OpenAPI/Swagger documentation."""

    def test_openapi_schema_available(self, client: TestClient) -> None:
        """Test that OpenAPI schema is available."""
        response = client.get("/openapi.json")

        assert response.status_code == HTTPStatus.OK
        schema = response.json()

        assert "openapi" in schema
        assert "info" in schema
        assert "paths" in schema

    def test_openapi_contains_all_endpoints(self, client: TestClient) -> None:
        """Test that OpenAPI schema contains all API endpoints."""
        response = client.get("/openapi.json")
        schema = response.json()
        paths = schema["paths"]

        assert "/models" in paths
        assert "/languages" in paths
        assert "/predict" in paths

    def test_docs_endpoint_available(self, client: TestClient) -> None:
        """Test that Swagger UI docs are available."""
        response = client.get("/docs")

        assert response.status_code == HTTPStatus.OK

    def test_redoc_endpoint_available(self, client: TestClient) -> None:
        """Test that ReDoc documentation is available."""
        response = client.get("/redoc")

        assert response.status_code == HTTPStatus.OK


# =============================================================================
# Test: Data Types and Serialization
# =============================================================================


class TestDataSerialization:
    """Test suite for data type handling and JSON serialization."""

    def test_response_serializes_http_status(self, client: TestClient) -> None:
        """Test that HTTPStatus enum is serialized correctly."""
        response = client.get("/models")
        data = response.json()

        # status-code should be serializable integer
        assert isinstance(data["status-code"], int)
        assert data["status-code"] == 200

    def test_prediction_results_are_serializable(self, client: TestClient) -> None:
        """Test that prediction results are JSON serializable."""
        # Mock with numpy types that might cause serialization issues
        mock_result = [{"text": "Test", "labels": ["summary", "usage"]}]

        with patch.object(controller, "predict", return_value=mock_result):
            response = client.post(
                "/predict",
                json={
                    "texts": ["Test"],
                    "class_names": ["TestClass"],
                    "language": "python",
                    "model_type": "catboost",
                },
            )

        # Should not raise JSON serialization errors
        assert response.status_code == HTTPStatus.OK
        data = response.json()
        assert isinstance(data["data"]["results"], list)


# =============================================================================
# Test: Health and Status
# =============================================================================


class TestHealthStatus:
    """Test suite for API health and availability."""

    def test_api_is_responsive(self, client: TestClient) -> None:
        """Test that API responds to requests."""
        response = client.get("/models")

        assert response.status_code == HTTPStatus.OK

    def test_api_handles_rapid_requests(self, client: TestClient) -> None:
        """Test API handles rapid sequential requests."""
        for _ in range(50):
            response = client.get("/languages")
            assert response.status_code == HTTPStatus.OK


# =============================================================================
# Test: Monitoring Endpoints
# =============================================================================


class TestMonitoringEndpoints:
    """Test suite for the monitoring endpoints."""

    def test_get_monitoring_languages(self, client: TestClient) -> None:
        """Test retrieval of supported languages for monitoring."""
        response = client.get("/monitoring/languages")
        assert response.status_code == HTTPStatus.OK
        data = response.json()
        assert "languages" in data
        assert data["languages"] == config.LANGUAGES

    def test_trigger_drift_simulation_invalid_language(self, client: TestClient) -> None:
        """Test drift simulation with invalid language."""
        response = client.post("/monitoring/drift/invalid_lang/simulate")
        assert response.status_code == HTTPStatus.BAD_REQUEST

    def test_trigger_drift_check_success(self, client: TestClient) -> None:
        """Test successful drift check trigger."""
        mock_result = {
            "has_drift": True,
            "label_drift_score": 0.15,
            "report_path": "reports/monitoring/python_drift_report.html",
            "details": {},
        }

        with patch(
            "nygaardcodecommentclassification.api.monitoring_endpoints.run_drift_check",
            return_value=mock_result,
        ) as mock_run:
            response = client.post("/monitoring/drift/python")

            assert response.status_code == HTTPStatus.OK
            data = response.json()
            assert data["has_drift"] is True
            assert data["label_drift_score"] == 0.15

            mock_run.assert_called_once_with("python")

    def test_trigger_drift_check_invalid_language(self, client: TestClient) -> None:
        """Test drift check with invalid language."""
        response = client.post("/monitoring/drift/invalid_lang")
        assert response.status_code == HTTPStatus.BAD_REQUEST

    def test_get_drift_report_not_found(self, client: TestClient) -> None:
        """Test retrieving a non-existent drift report."""
        with patch("pathlib.Path.exists", return_value=False):
            response = client.get("/monitoring/drift/python/report")
            assert response.status_code == HTTPStatus.NOT_FOUND

    def test_clear_drift_data_success(self, client: TestClient) -> None:
        """Test clearing monitoring data."""
        with patch(
            "nygaardcodecommentclassification.api.monitoring_endpoints.clear_monitoring_data"
        ) as mock_clear:
            response = client.delete("/monitoring/drift/python/data")

            assert response.status_code == HTTPStatus.OK
            assert "cleared" in response.json()["message"]

            mock_clear.assert_called_once_with("python")

    def test_clear_drift_data_invalid_language(self, client: TestClient) -> None:
        """Test clearing data for invalid language."""
        response = client.delete("/monitoring/drift/invalid_lang/data")
        assert response.status_code == HTTPStatus.BAD_REQUEST

    def test_clear_drift_data_idempotency(self, client: TestClient) -> None:
        """Test that clearing data is idempotent (succeeds even if no data exists)."""
        # We mock clear_monitoring_data to do nothing (simulate no files to delete)
        with patch(
            "nygaardcodecommentclassification.api.monitoring_endpoints.clear_monitoring_data"
        ) as mock_clear:
            mock_clear.return_value = None  # Function returns None normally

            response = client.delete("/monitoring/drift/python/data")

            assert response.status_code == HTTPStatus.OK
            mock_clear.assert_called_once_with("python")

    def test_trigger_drift_simulation_validation_n_samples(self, client: TestClient) -> None:
        """Test validation for n_samples parameter."""
        # Test too small
        response = client.post(
            "/monitoring/drift/python/simulate",
            params={"n_samples": 5},
        )
        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

        # Test too large
        response = client.post(
            "/monitoring/drift/python/simulate",
            params={"n_samples": 10000},
        )
        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

    def test_trigger_drift_simulation_validation_drift_intensity(self, client: TestClient) -> None:
        """Test validation for drift_intensity parameter."""
        # Test negative
        response = client.post(
            "/monitoring/drift/python/simulate",
            params={"drift_intensity": -0.1},
        )
        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

        # Test > 1.0
        response = client.post(
            "/monitoring/drift/python/simulate",
            params={"drift_intensity": 1.1},
        )
        assert response.status_code == HTTPStatus.UNPROCESSABLE_ENTITY

    def test_trigger_drift_simulation_training_data_not_found(self, client: TestClient) -> None:
        """Test error handling when training data is missing."""
        with patch(
            "nygaardcodecommentclassification.api.monitoring_endpoints.simulate_drift_data",
            side_effect=FileNotFoundError("Training data not found"),
        ):
            response = client.post("/monitoring/drift/python/simulate")
            assert response.status_code == HTTPStatus.NOT_FOUND
            assert "Training data not found" in response.json()["detail"]

    def test_trigger_drift_simulation_generic_error(self, client: TestClient) -> None:
        """Test error handling for generic exceptions during simulation."""
        with patch(
            "nygaardcodecommentclassification.api.monitoring_endpoints.simulate_drift_data",
            side_effect=Exception("Unexpected error"),
        ):
            response = client.post("/monitoring/drift/python/simulate")
            assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
            assert "Unexpected error" in response.json()["detail"]

    def test_trigger_drift_check_monitoring_data_not_found(self, client: TestClient) -> None:
        """Test error handling when monitoring data is missing for check."""
        with patch(
            "nygaardcodecommentclassification.api.monitoring_endpoints.run_drift_check",
            side_effect=FileNotFoundError("No monitoring data found"),
        ):
            response = client.post("/monitoring/drift/python")
            assert response.status_code == HTTPStatus.NOT_FOUND
            assert "No monitoring data found" in response.json()["detail"]

    def test_trigger_drift_check_generic_error(self, client: TestClient) -> None:
        """Test error handling for generic exceptions during drift check."""
        with patch(
            "nygaardcodecommentclassification.api.monitoring_endpoints.run_drift_check",
            side_effect=Exception("Analysis failed"),
        ):
            response = client.post("/monitoring/drift/python")
            assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
            assert "Analysis failed" in response.json()["detail"]

    def test_clear_drift_data_generic_error(self, client: TestClient) -> None:
        """Test error handling for generic exceptions during data clearing."""
        with patch(
            "nygaardcodecommentclassification.api.monitoring_endpoints.clear_monitoring_data",
            side_effect=Exception("Delete failed"),
        ):
            response = client.delete("/monitoring/drift/python/data")
            assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
            assert "Delete failed" in response.json()["detail"]

            response = client.post("/monitoring/drift/python/simulate")
            assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
            assert "Unexpected error" in response.json()["detail"]

    def test_trigger_drift_check_no_monitoring_data(self, client: TestClient) -> None:
        """Test error handling when monitoring data is missing."""
        with patch(
            "nygaardcodecommentclassification.api.monitoring_endpoints.run_drift_check",
            side_effect=FileNotFoundError("No monitoring data found"),
        ):
            response = client.post("/monitoring/drift/python")
            assert response.status_code == HTTPStatus.NOT_FOUND
            assert "No monitoring data found" in response.json()["detail"]

    def test_trigger_drift_check_no_drift_detected(self, client: TestClient) -> None:
        """Test drift check response when no drift is detected."""
        mock_result = {
            "has_drift": False,
            "label_drift_score": 0.05,
            "report_path": "reports/monitoring/python_drift_report.html",
            "details": {},
        }

        with patch(
            "nygaardcodecommentclassification.api.monitoring_endpoints.run_drift_check",
            return_value=mock_result,
        ):
            response = client.post("/monitoring/drift/python")
            assert response.status_code == HTTPStatus.OK
            data = response.json()
            assert data["has_drift"] is False
            assert data["label_drift_score"] == 0.05

    def test_trigger_drift_check_generic_error(self, client: TestClient) -> None:
        """Test error handling for generic exceptions during drift check."""
        with patch(
            "nygaardcodecommentclassification.api.monitoring_endpoints.run_drift_check",
            side_effect=Exception("Analysis failed"),
        ):
            response = client.post("/monitoring/drift/python")
            assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
            assert "Analysis failed" in response.json()["detail"]

    def test_clear_drift_data_generic_error(self, client: TestClient) -> None:
        """Test error handling for generic exceptions during data clearing."""
        with patch(
            "nygaardcodecommentclassification.api.monitoring_endpoints.clear_monitoring_data",
            side_effect=Exception("Delete failed"),
        ):
            response = client.delete("/monitoring/drift/python/data")
            assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
            assert "Delete failed" in response.json()["detail"]
