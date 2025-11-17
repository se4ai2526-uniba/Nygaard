"""Model behavior and performance tests.

This module tests trained models on real data to verify:
- Minimum functionality requirements (correct predictions on known examples)
- Invariance properties (robustness to case changes, whitespace, typos)
- Directional expectations (adding keywords increases relevant label scores)

Test Categories
---------------

Minimum Functionality Tests
    Verify models make correct predictions on specific examples from test data.
    Tests both CatBoost and Sentence Transformer models.

Invariance Tests
    Verify models are robust to input perturbations:
    - Case changes (uppercase/lowercase)
    - Whitespace variations (leading/trailing, multiple spaces)
    - Minor typos (single character changes)

Directional Tests
    Verify models respond appropriately to keyword additions:
    - Adding '@deprecated' increases deprecation score (Java)
    - Adding 'If you want to:' increases DevelopmentNotes score (Python)
    - Adding 'example' increases Example score (Pharo)

Note:
----
Sentence Transformer tests are skipped when CUDA is not available.

Available Functions
-------------------
predict_comment_type(model, embedder, text)
    Generate predictions using CatBoost model with SetFit embedder.
predict_comment_type_st(model, text)
    Generate predictions using Sentence Transformer model directly.
"""

from typing import Any

import numpy as np
import pytest
import torch

from nygaardcodecommentclassification import config


def predict_comment_type(model: Any, embedder: Any, text: str) -> np.ndarray:
    """Generate predictions using CatBoost model with SetFit embedder.

    Args:
        model (CatBoostClassifier): The trained classifier.
        embedder (SetFitModel): SetFit model for generating embeddings.
        text (str): Input text to classify.

    Returns:
        numpy.ndarray: Binary predictions, shape (num_labels,).
    """
    embedding = embedder.encode([text], show_progress_bar=False)
    predictions = model.predict(embedding)
    return predictions.flatten()


def predict_comment_type_st(model: Any, text: str) -> np.ndarray:
    """Generate predictions using Sentence Transformer model.

    Args:
        model (SetFitModel): The trained SetFit model.
        text (str): Input text to classify.

    Returns:
        numpy.ndarray: Binary predictions, shape (num_labels,).
    """
    predictions = model.predict([text])
    if len(predictions.shape) == 1:
        return predictions
    return predictions.flatten()


class TestMinimumFunctionalityCatBoost:
    """Minimum functionality tests for CatBoost models."""

    @pytest.mark.parametrize(
        "text, expected_labels",
        [
            ("function that takes an array and return the maximum value", [1, 0, 0, 0, 0, 0, 0]),
            ("This method is deprecated and should not be used", [0, 0, 0, 0, 0, 1, 0]),
            ("test that we can start with namenodes on the same cluster", [1, 0, 1, 0, 0, 0, 0]),
        ],
    )
    def test_minimum_functionality_java(
        self, java_model: Any, java_embedder: Any, text: str, expected_labels: list[int]
    ) -> None:
        """Test Java model on multi-label examples from test dataset."""
        predictions = predict_comment_type(java_model, java_embedder, text)
        # Verify all expected labels are predicted
        ok = True
        for i in range(len(expected_labels)):
            if predictions[i] != expected_labels[i]:
                ok = False
                break
        assert ok, "Predictions do not match expected labels"

    @pytest.mark.parametrize(
        "text, expected_labels",
        [
            ("Param: An int used as a counter", [0, 1, 0, 0, 0]),
            ("Use this class if you want to serialize objects to JSON format", [0, 0, 1, 0, 0]),
            ("response from being loaded in a frame in any site, set the frame", [1, 0, 1, 0, 0]),
        ],
    )
    def test_minimum_functionality_python(
        self, python_model: Any, python_embedder: Any, text: str, expected_labels: list[int]
    ) -> None:
        """Test Python model on multi-label examples from test dataset."""
        predictions = predict_comment_type(python_model, python_embedder, text)
        # Verify all expected labels are predicted
        ok = True
        for i in range(len(expected_labels)):
            if predictions[i] != expected_labels[i]:
                ok = False
                break
        assert ok, "Predictions do not match expected labels"

    @pytest.mark.parametrize(
        "text, expected_labels",
        [
            ("This example shows how to use", [0, 1, 0, 0, 0, 0]),
            (
                "i allow elements to optimize working with children for different cases",
                [0, 0, 1, 0, 0, 0],
            ),
            ("then i execute those methods with the example as a receiver", [1, 1, 0, 0, 0, 0]),
        ],
    )
    def test_minimum_functionality_pharo(
        self, pharo_model: Any, pharo_embedder: Any, text: str, expected_labels: list[int]
    ) -> None:
        """Test Pharo model on multi-label examples from test dataset."""
        predictions = predict_comment_type(pharo_model, pharo_embedder, text)
        # Verify all expected labels are predicted
        ok = True
        for i in range(len(expected_labels)):
            if predictions[i] != expected_labels[i]:
                ok = False
                break
        assert ok, "Predictions do not match expected labels"


class TestMinimumFunctionalitySentenceTransformer:
    """Minimum functionality tests for Sentence Transformer models."""

    @pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="CUDA is not available - Sentence Transformer models require GPU",
    )
    @pytest.mark.parametrize(
        "text, expected_labels",
        [
            ("function that takes an array and return the maximum value", [1, 0, 0, 0, 0, 0, 0]),
            ("This method is deprecated and should not be used", [0, 0, 0, 0, 0, 1, 0]),
            ("test that we can start with namenodes on the same cluster", [1, 0, 1, 0, 0, 0, 0]),
        ],
    )
    def test_minimum_functionality_java_st(
        self, java_st_model: Any, text: str, expected_labels: list[int]
    ) -> None:
        """Test Java Sentence Transformer model on multi-label examples from the test dataset."""
        predictions = predict_comment_type_st(java_st_model, text)
        # Verify all expected labels are predicted
        ok = True
        for i in range(len(expected_labels)):
            if predictions[i] != expected_labels[i]:
                ok = False
                break
        assert ok, "Predictions do not match expected labels"

    @pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="CUDA is not available - Sentence Transformer models require GPU",
    )
    @pytest.mark.parametrize(
        "text, expected_labels",
        [
            ("Param: An int used as a counter", [0, 1, 0, 0, 0]),
            ("Use this class if you want to serialize objects to JSON format", [0, 0, 1, 0, 0]),
            ("response from being loaded in a frame in any site, set the frame", [1, 0, 1, 0, 0]),
        ],
    )
    def test_minimum_functionality_python_st(
        self, python_st_model: Any, text: str, expected_labels: list[int]
    ) -> None:
        """Test Python Sentence Transformer model on multi-label examples from the test dataset."""
        predictions = predict_comment_type_st(python_st_model, text)
        # Verify all expected labels are predicted
        ok = True
        for i in range(len(expected_labels)):
            if predictions[i] != expected_labels[i]:
                ok = False
                break
        assert ok, "Predictions do not match expected labels"

    @pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="CUDA is not available - Sentence Transformer models require GPU",
    )
    @pytest.mark.parametrize(
        "text, expected_labels",
        [
            ("This example shows how to use", [0, 1, 0, 0, 0, 0]),
            (
                "i allow elements to optimize working with children for different cases",
                [0, 0, 1, 0, 0, 0],
            ),
            ("then i execute those methods with the example as a receiver", [1, 1, 0, 0, 0, 0]),
        ],
    )
    def test_minimum_functionality_pharo_st(
        self, pharo_st_model: Any, text: str, expected_labels: list[int]
    ) -> None:
        """Test Pharo Sentence Transformer model on multi-label examples from the test dataset."""
        predictions = predict_comment_type_st(pharo_st_model, text)
        # Verify all expected labels are predicted
        ok = True
        for i in range(len(expected_labels)):
            if predictions[i] != expected_labels[i]:
                ok = False
                break
        assert ok, "Predictions do not match expected labels"


class TestInvarianceCatBoost:
    """Invariance tests for CatBoost models."""

    @pytest.mark.parametrize(
        "model_fixture,embedder_fixture,data_fixture,language",
        [
            ("java_model", "java_embedder", "java_test_data", "Java"),
            ("python_model", "python_embedder", "python_test_data", "Python"),
            ("pharo_model", "pharo_embedder", "pharo_test_data", "Pharo"),
        ],
    )
    def test_invariance_case_changes(
        self,
        model_fixture: str,
        embedder_fixture: str,
        data_fixture: str,
        language: str,
        request: Any,
    ) -> None:
        """Test that case changes don't significantly affect classification."""
        model = request.getfixturevalue(model_fixture)
        embedder = request.getfixturevalue(embedder_fixture)
        test_data = request.getfixturevalue(data_fixture)

        sample = test_data.iloc[0]
        base_text = sample["comment_sentence"]

        base_pred = predict_comment_type(model, embedder, base_text)
        upper_pred = predict_comment_type(model, embedder, base_text.upper())
        lower_pred = predict_comment_type(model, embedder, base_text.lower())

        okUpper = True
        for i in range(len(base_pred)):
            if base_pred[i] == 1 and upper_pred[i] != 1:
                okUpper = False
                break
        okLower = True
        for i in range(len(base_pred)):
            if base_pred[i] == 1 and lower_pred[i] != 1:
                okLower = False
                break
        assert okUpper, f"{language}: Uppercase changed all predictions"
        assert okLower, f"{language}: Lowercase changed all predictions"

    @pytest.mark.parametrize(
        "model_fixture,embedder_fixture,data_fixture,language",
        [
            ("java_model", "java_embedder", "java_test_data", "Java"),
            ("python_model", "python_embedder", "python_test_data", "Python"),
            ("pharo_model", "pharo_embedder", "pharo_test_data", "Pharo"),
        ],
    )
    def test_invariance_whitespace(
        self,
        model_fixture: str,
        embedder_fixture: str,
        data_fixture: str,
        language: str,
        request: Any,
    ) -> None:
        """Test that whitespace changes don't significantly affect classification."""
        model = request.getfixturevalue(model_fixture)
        embedder = request.getfixturevalue(embedder_fixture)
        test_data = request.getfixturevalue(data_fixture)

        sample = test_data.iloc[0]
        base_text = sample["comment_sentence"]

        base_pred = predict_comment_type(model, embedder, base_text)

        spaced_text = "  " + base_text + "  "
        spaced_pred = predict_comment_type(model, embedder, spaced_text)

        multi_space_text = base_text.replace(" ", "  ")
        multi_pred = predict_comment_type(model, embedder, multi_space_text)

        ok_spaced = True
        for i in range(len(base_pred)):
            if base_pred[i] == 1 and spaced_pred[i] != 1:
                ok_spaced = False
                break
        ok_multi = True
        for i in range(len(base_pred)):
            if base_pred[i] == 1 and multi_pred[i] != 1:
                ok_multi = False
                break
        assert ok_spaced, f"{language}: Leading/trailing whitespace changed all predictions"
        assert ok_multi, f"{language}: Multiple spaces changed all predictions"

    @pytest.mark.parametrize(
        "model_fixture,embedder_fixture,data_fixture,language",
        [
            ("java_model", "java_embedder", "java_test_data", "Java"),
            ("python_model", "python_embedder", "python_test_data", "Python"),
            ("pharo_model", "pharo_embedder", "pharo_test_data", "Pharo"),
        ],
    )
    def test_invariance_minor_typos(
        self,
        model_fixture: str,
        embedder_fixture: str,
        data_fixture: str,
        language: str,
        request: Any,
    ) -> None:
        """Test that minor typos don't completely change classification."""
        model = request.getfixturevalue(model_fixture)
        embedder = request.getfixturevalue(embedder_fixture)
        test_data = request.getfixturevalue(data_fixture)

        sample = test_data[
            test_data["comment_sentence"].str.contains("the", case=False, na=False)
        ].iloc[0]
        base_text = sample["comment_sentence"]
        _ = sample["labels"]

        base_pred = predict_comment_type(model, embedder, base_text)

        typo_text = base_text.replace("the", "teh", 1)
        typo_pred = predict_comment_type(model, embedder, typo_text)

        ok = True
        for i in range(len(base_pred)):
            if base_pred[i] == 1 and typo_pred[i] != 1:
                ok = False
                break
        assert ok, f"{language}: Single typo changed all predictions"


class TestInvarianceSentenceTransformer:
    """Invariance tests for Sentence Transformer models."""

    @pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="CUDA is not available - Sentence Transformer models require GPU",
    )
    @pytest.mark.parametrize(
        "model_fixture,data_fixture,language",
        [
            ("java_st_model", "java_test_data", "Java"),
            ("python_st_model", "python_test_data", "Python"),
            ("pharo_st_model", "pharo_test_data", "Pharo"),
        ],
    )
    def test_invariance_case_changes_st(
        self, model_fixture: str, data_fixture: str, language: str, request: Any
    ) -> None:
        """Test that case changes don't significantly affect Sentence Transformer classification."""
        # Get the model and data fixtures dynamically at runtime, in this way we can parametrize on the fixture names
        model = request.getfixturevalue(model_fixture)
        test_data = request.getfixturevalue(data_fixture)

        sample = test_data.iloc[0]
        base_text = sample["comment_sentence"]

        base_pred = predict_comment_type_st(model, base_text)
        upper_pred = predict_comment_type_st(model, base_text.upper())
        lower_pred = predict_comment_type_st(model, base_text.lower())

        okUpper = True
        for i in range(len(base_pred)):
            if base_pred[i] == 1 and upper_pred[i] != 1:
                okUpper = False
                break
        okLower = True
        for i in range(len(base_pred)):
            if base_pred[i] == 1 and lower_pred[i] != 1:
                okLower = False
                break
        assert okUpper, f"{language}: Uppercase changed all predictions"
        assert okLower, f"{language}: Lowercase changed all predictions"

    @pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="CUDA is not available - Sentence Transformer models require GPU",
    )
    @pytest.mark.parametrize(
        "model_fixture,data_fixture,language",
        [
            ("java_st_model", "java_test_data", "Java"),
            ("python_st_model", "python_test_data", "Python"),
            ("pharo_st_model", "pharo_test_data", "Pharo"),
        ],
    )
    def test_invariance_whitespace_st(
        self, model_fixture: str, data_fixture: str, language: str, request: Any
    ) -> None:
        """Test that whitespace changes don't significantly affect Sentence Transformer classification."""
        model = request.getfixturevalue(model_fixture)
        test_data = request.getfixturevalue(data_fixture)

        sample = test_data.iloc[0]
        base_text = sample["comment_sentence"]

        base_pred = predict_comment_type_st(model, base_text)

        spaced_text = "  " + base_text + "  "
        spaced_pred = predict_comment_type_st(model, spaced_text)

        multi_space_text = base_text.replace(" ", "  ")
        multi_pred = predict_comment_type_st(model, multi_space_text)

        ok_spaced = True
        for i in range(len(base_pred)):
            if base_pred[i] == 1 and spaced_pred[i] != 1:
                ok_spaced = False
                break
        ok_multi = True
        for i in range(len(base_pred)):
            if base_pred[i] == 1 and multi_pred[i] != 1:
                ok_multi = False
                break
        assert ok_spaced, f"{language}: Leading/trailing whitespace changed all predictions"
        assert ok_multi, f"{language}: Multiple spaces changed all predictions"

    @pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="CUDA is not available - Sentence Transformer models require GPU",
    )
    @pytest.mark.parametrize(
        "model_fixture,data_fixture,language",
        [
            ("java_st_model", "java_test_data", "Java"),
            ("python_st_model", "python_test_data", "Python"),
            ("pharo_st_model", "pharo_test_data", "Pharo"),
        ],
    )
    def test_invariance_minor_typos_st(
        self, model_fixture: str, data_fixture: str, language: str, request: Any
    ) -> None:
        """Test that minor typos don't completely change Sentence Transformer classification."""
        model = request.getfixturevalue(model_fixture)
        test_data = request.getfixturevalue(data_fixture)

        sample = test_data[
            test_data["comment_sentence"].str.contains("the", case=False, na=False)
        ].iloc[0]
        base_text = sample["comment_sentence"]
        _ = sample["labels"]

        base_pred = predict_comment_type_st(model, base_text)

        typo_text = base_text.replace("the", "teh", 1)
        typo_pred = predict_comment_type_st(model, typo_text)

        ok = True
        for i in range(len(base_pred)):
            if base_pred[i] == 1 and typo_pred[i] != 1:
                ok = False
                break
        assert ok, f"{language}: Single typo changed all predictions"


class TestDirectionalCatBoost:
    """Directional tests for CatBoost models."""

    @pytest.mark.parametrize(
        "model_fixture,embedder_fixture,data_fixture,language,text_modifier,label_name",
        [
            (
                "java_model",
                "java_embedder",
                "java_test_data",
                "Java",
                lambda text: f"@deprecated {text}",
                "deprecation",
            ),
            (
                "python_model",
                "python_embedder",
                "python_test_data",
                "Python",
                lambda text: f"If you want to: {text}",
                "DevelopmentNotes",
            ),
            (
                "pharo_model",
                "pharo_embedder",
                "pharo_test_data",
                "Pharo",
                lambda text: f"example {text}",
                "Example",
            ),
        ],
    )
    def test_directional_add_keyword(
        self,
        model_fixture: str,
        embedder_fixture: str,
        data_fixture: str,
        language: str,
        text_modifier: Any,
        label_name: str,
        request: Any,
    ) -> None:
        """Test that adding specific keywords increases corresponding label prediction."""
        model = request.getfixturevalue(model_fixture)
        embedder = request.getfixturevalue(embedder_fixture)
        test_data = request.getfixturevalue(data_fixture)

        # For Java deprecation test, filter for specific sample
        if language == "Java":
            sample = test_data[test_data["labels"].apply(lambda x: x[0] == 1)].iloc[0]
        else:
            sample = test_data.iloc[0]

        base_text = sample["comment_sentence"]
        base_pred = predict_comment_type(model, embedder, base_text)

        modified_text = text_modifier(base_text)
        modified_pred = predict_comment_type(model, embedder, modified_text)

        label_idx = config.LABELS[language.lower()].index(label_name)

        assert modified_pred[label_idx] == 1, (
            f"{language}: The {label_name} prediction did not increase as expected"
        )
        assert modified_pred[:label_idx].all() == base_pred[:label_idx].all(), (
            f"{language}: The predictions before {label_name} index changed unexpectedly"
        )
        assert modified_pred[label_idx + 1 :].all() == base_pred[label_idx + 1 :].all(), (
            f"{language}: The predictions after {label_name} index changed unexpectedly"
        )


class TestDirectionalSentenceTransformer:
    """Directional tests for Sentence Transformer models."""

    @pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="CUDA is not available - Sentence Transformer models require GPU",
    )
    @pytest.mark.parametrize(
        "model_fixture,data_fixture,language,text_modifier,label_name",
        [
            (
                "java_st_model",
                "java_test_data",
                "Java",
                lambda text: f"@deprecated {text}",
                "deprecation",
            ),
            (
                "python_st_model",
                "python_test_data",
                "Python",
                lambda text: f"If you want to: {text}",
                "DevelopmentNotes",
            ),
            (
                "pharo_st_model",
                "pharo_test_data",
                "Pharo",
                lambda text: f"example {text}",
                "Example",
            ),
        ],
    )
    def test_directional_add_keyword_st(
        self,
        model_fixture: str,
        data_fixture: str,
        language: str,
        text_modifier: Any,
        label_name: str,
        request: Any,
    ) -> None:
        """Test that adding specific keywords increases corresponding label prediction for Sentence Transformer."""
        model = request.getfixturevalue(model_fixture)
        test_data = request.getfixturevalue(data_fixture)

        # For Java deprecation test, filter for specific sample
        if language == "Java":
            sample = test_data[test_data["labels"].apply(lambda x: x[0] == 1)].iloc[0]
        else:
            sample = test_data.iloc[0]

        base_text = sample["comment_sentence"]
        base_pred = predict_comment_type_st(model, base_text)

        modified_text = text_modifier(base_text)
        modified_pred = predict_comment_type_st(model, modified_text)

        label_idx = config.LABELS[language.lower()].index(label_name)

        assert modified_pred[label_idx] == 1, (
            f"{language}: The {label_name} prediction did not increase as expected"
        )
        assert modified_pred[:label_idx].all() == base_pred[:label_idx].all(), (
            f"{language}: The predictions before {label_name} index changed unexpectedly"
        )
        assert modified_pred[label_idx + 1 :].all() == base_pred[label_idx + 1 :].all(), (
            f"{language}: The predictions after {label_name} index changed unexpectedly"
        )
