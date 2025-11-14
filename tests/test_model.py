import pytest

from nygaardcodecommentclassification import config

# ============================================================================
# CUDA AVAILABILITY CHECK
# ============================================================================


def _is_cuda_available():
    """Check if CUDA is available by attempting to import torch and checking cuda."""
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def predict_comment_type(model, embedder, text):
    """Generate predictions for a given text using the model and embedder.

    Args:
        model: The trained CatBoost classifier
        embedder: The SetFit model for generating embeddings
        text: Input text to classify

    Returns:
        numpy.ndarray: Binary predictions for each category (multi-label)
    """
    embedding = embedder.encode([text], show_progress_bar=False)
    predictions = model.predict(embedding)
    return predictions.flatten()


def predict_comment_type_st(model, text):
    """Generate predictions for a given text using the Sentence Transformer model.

    Args:
        model: The trained SetFit model (Sentence Transformer)
        text: Input text to classify

    Returns:
        numpy.ndarray: Binary predictions for each category (multi-label)
    """
    predictions = model.predict([text])
    if len(predictions.shape) == 1:
        return predictions
    return predictions.flatten()


# ===============================
# MINIMUM FUNCTIONALITY TESTS
# ===============================

# --- CatBoost Tests ---


@pytest.mark.parametrize(
    "text, expected_labels",
    [
        ("function that takes an array and return the maximum value", [1, 0, 0, 0, 0, 0, 0]),
        ("This method is deprecated and should not be used", [0, 0, 0, 0, 0, 1, 0]),
        ("test that we can start with namenodes on the same cluster", [1, 0, 1, 0, 0, 0, 0]),
    ],
)
def test_minimum_functionality_java(java_model, java_embedder, text, expected_labels):
    """Test Java model on multi-label examples from the test dataset."""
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
def test_minimum_functionality_python(python_model, python_embedder, text, expected_labels):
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
def test_minimum_functionality_pharo(pharo_model, pharo_embedder, text, expected_labels):
    predictions = predict_comment_type(pharo_model, pharo_embedder, text)
    # Verify all expected labels are predicted
    ok = True
    for i in range(len(expected_labels)):
        if predictions[i] != expected_labels[i]:
            ok = False
            break
    assert ok, "Predictions do not match expected labels"


# --- Sentence Transformer Tests ---


@pytest.mark.skipif(
    not _is_cuda_available(),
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
def test_minimum_functionality_java_st(java_st_model, text, expected_labels):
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
    not _is_cuda_available(),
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
def test_minimum_functionality_python_st(python_st_model, text, expected_labels):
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
    not _is_cuda_available(),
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
def test_minimum_functionality_pharo_st(pharo_st_model, text, expected_labels):
    """Test Pharo Sentence Transformer model on multi-label examples from the test dataset."""
    predictions = predict_comment_type_st(pharo_st_model, text)
    # Verify all expected labels are predicted
    ok = True
    for i in range(len(expected_labels)):
        if predictions[i] != expected_labels[i]:
            ok = False
            break
    assert ok, "Predictions do not match expected labels"


# ============================================================================
# INVARIANCE TESTS
# ============================================================================

# --- CatBoost Tests ---


def test_invariance_java_case_changes(java_model, java_embedder, java_test_data):
    """Test that case changes don't significantly affect Java classification."""
    sample = java_test_data.iloc[0]
    base_text = sample["comment_sentence"]

    base_pred = predict_comment_type(java_model, java_embedder, base_text)
    upper_pred = predict_comment_type(java_model, java_embedder, base_text.upper())
    lower_pred = predict_comment_type(java_model, java_embedder, base_text.lower())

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
    assert okUpper, "Uppercase changed all predictions"
    assert okLower, "Lowercase changed all predictions"


def test_invariance_python_case_changes(python_model, python_embedder, python_test_data):
    """Test that case changes don't significantly affect Python classification."""
    sample = python_test_data.iloc[0]
    base_text = sample["comment_sentence"]

    base_pred = predict_comment_type(python_model, python_embedder, base_text)
    upper_pred = predict_comment_type(python_model, python_embedder, base_text.upper())
    lower_pred = predict_comment_type(python_model, python_embedder, base_text.lower())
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
    assert okUpper, "Uppercase changed all predictions"
    assert okLower, "Lowercase changed all predictions"


def test_invariance_pharo_case_changes(pharo_model, pharo_embedder, pharo_test_data):
    """Test that case changes don't significantly affect Pharo classification."""
    sample = pharo_test_data.iloc[0]
    base_text = sample["comment_sentence"]

    base_pred = predict_comment_type(pharo_model, pharo_embedder, base_text)
    upper_pred = predict_comment_type(pharo_model, pharo_embedder, base_text.upper())
    lower_pred = predict_comment_type(pharo_model, pharo_embedder, base_text.lower())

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
    assert okUpper, "Uppercase changed all predictions"
    assert okLower, "Lowercase changed all predictions"


# --- Sentence Transformer Tests ---


@pytest.mark.skipif(
    not _is_cuda_available(),
    reason="CUDA is not available - Sentence Transformer models require GPU",
)
def test_invariance_java_case_changes_st(java_st_model, java_test_data):
    """Test that case changes don't significantly affect Java Sentence Transformer classification."""
    sample = java_test_data.iloc[0]
    base_text = sample["comment_sentence"]

    base_pred = predict_comment_type_st(java_st_model, base_text)
    upper_pred = predict_comment_type_st(java_st_model, base_text.upper())
    lower_pred = predict_comment_type_st(java_st_model, base_text.lower())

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
    assert okUpper, "Uppercase changed all predictions"
    assert okLower, "Lowercase changed all predictions"


@pytest.mark.skipif(
    not _is_cuda_available(),
    reason="CUDA is not available - Sentence Transformer models require GPU",
)
def test_invariance_python_case_changes_st(python_st_model, python_test_data):
    """Test that case changes don't significantly affect Python Sentence Transformer classification."""
    sample = python_test_data.iloc[0]
    base_text = sample["comment_sentence"]

    base_pred = predict_comment_type_st(python_st_model, base_text)
    upper_pred = predict_comment_type_st(python_st_model, base_text.upper())
    lower_pred = predict_comment_type_st(python_st_model, base_text.lower())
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
    assert okUpper, "Uppercase changed all predictions"
    assert okLower, "Lowercase changed all predictions"


@pytest.mark.skipif(
    not _is_cuda_available(),
    reason="CUDA is not available - Sentence Transformer models require GPU",
)
def test_invariance_pharo_case_changes_st(pharo_st_model, pharo_test_data):
    """Test that case changes don't significantly affect Pharo Sentence Transformer classification."""
    sample = pharo_test_data.iloc[0]
    base_text = sample["comment_sentence"]

    base_pred = predict_comment_type_st(pharo_st_model, base_text)
    upper_pred = predict_comment_type_st(pharo_st_model, base_text.upper())
    lower_pred = predict_comment_type_st(pharo_st_model, base_text.lower())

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
    assert okUpper, "Uppercase changed all predictions"
    assert okLower, "Lowercase changed all predictions"


def test_invariance_java_whitespace(java_model, java_embedder, java_test_data):
    """Test that whitespace changes don't significantly affect Java classification."""
    sample = java_test_data.iloc[0]
    base_text = sample["comment_sentence"]

    base_pred = predict_comment_type(java_model, java_embedder, base_text)

    spaced_text = "  " + base_text + "  "
    spaced_pred = predict_comment_type(java_model, java_embedder, spaced_text)

    multi_space_text = base_text.replace(" ", "  ")
    multi_pred = predict_comment_type(java_model, java_embedder, multi_space_text)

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
    assert ok_spaced, "Leading/trailing whitespace changed all predictions"
    assert ok_multi, "Multiple spaces changed all predictions"


def test_invariance_python_whitespace(python_model, python_embedder, python_test_data):
    """Test that whitespace changes don't significantly affect Python classification."""
    sample = python_test_data.iloc[0]
    base_text = sample["comment_sentence"]

    base_pred = predict_comment_type(python_model, python_embedder, base_text)

    spaced_text = "  " + base_text + "  "
    spaced_pred = predict_comment_type(python_model, python_embedder, spaced_text)

    multi_space_text = base_text.replace(" ", "  ")
    multi_pred = predict_comment_type(python_model, python_embedder, multi_space_text)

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
    assert ok_spaced, "Leading/trailing whitespace changed all predictions"
    assert ok_multi, "Multiple spaces changed all predictions"


def test_invariance_pharo_whitespace(pharo_model, pharo_embedder, pharo_test_data):
    """Test that whitespace changes don't significantly affect Pharo classification."""
    sample = pharo_test_data.iloc[0]
    base_text = sample["comment_sentence"]

    base_pred = predict_comment_type(pharo_model, pharo_embedder, base_text)

    spaced_text = "  " + base_text + "  "
    spaced_pred = predict_comment_type(pharo_model, pharo_embedder, spaced_text)

    multi_space_text = base_text.replace(" ", "  ")
    multi_pred = predict_comment_type(pharo_model, pharo_embedder, multi_space_text)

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
    assert ok_spaced, "Leading/trailing whitespace changed all predictions"
    assert ok_multi, "Multiple spaces changed all predictions"


@pytest.mark.skipif(
    not _is_cuda_available(),
    reason="CUDA is not available - Sentence Transformer models require GPU",
)
def test_invariance_java_whitespace_st(java_st_model, java_test_data):
    """Test that whitespace changes don't significantly affect Java Sentence Transformer classification."""
    sample = java_test_data.iloc[0]
    base_text = sample["comment_sentence"]

    base_pred = predict_comment_type_st(java_st_model, base_text)

    spaced_text = "  " + base_text + "  "
    spaced_pred = predict_comment_type_st(java_st_model, spaced_text)

    multi_space_text = base_text.replace(" ", "  ")
    multi_pred = predict_comment_type_st(java_st_model, multi_space_text)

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
    assert ok_spaced, "Leading/trailing whitespace changed all predictions"
    assert ok_multi, "Multiple spaces changed all predictions"


@pytest.mark.skipif(
    not _is_cuda_available(),
    reason="CUDA is not available - Sentence Transformer models require GPU",
)
def test_invariance_python_whitespace_st(python_st_model, python_test_data):
    """Test that whitespace changes don't significantly affect Python Sentence Transformer classification."""
    sample = python_test_data.iloc[0]
    base_text = sample["comment_sentence"]

    base_pred = predict_comment_type_st(python_st_model, base_text)

    spaced_text = "  " + base_text + "  "
    spaced_pred = predict_comment_type_st(python_st_model, spaced_text)

    multi_space_text = base_text.replace(" ", "  ")
    multi_pred = predict_comment_type_st(python_st_model, multi_space_text)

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
    assert ok_spaced, "Leading/trailing whitespace changed all predictions"
    assert ok_multi, "Multiple spaces changed all predictions"


@pytest.mark.skipif(
    not _is_cuda_available(),
    reason="CUDA is not available - Sentence Transformer models require GPU",
)
def test_invariance_pharo_whitespace_st(pharo_st_model, pharo_test_data):
    """Test that whitespace changes don't significantly affect Pharo Sentence Transformer classification."""
    sample = pharo_test_data.iloc[0]
    base_text = sample["comment_sentence"]

    base_pred = predict_comment_type_st(pharo_st_model, base_text)

    spaced_text = "  " + base_text + "  "
    spaced_pred = predict_comment_type_st(pharo_st_model, spaced_text)

    multi_space_text = base_text.replace(" ", "  ")
    multi_pred = predict_comment_type_st(pharo_st_model, multi_space_text)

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
    assert ok_spaced, "Leading/trailing whitespace changed all predictions"
    assert ok_multi, "Multiple spaces changed all predictions"


def test_invariance_java_minor_typos(java_model, java_embedder, java_test_data):
    """Test that minor typos don't completely change Java classification."""

    sample = java_test_data[
        java_test_data["comment_sentence"].str.contains("the", case=False, na=False)
    ].iloc[0]
    base_text = sample["comment_sentence"]
    _ = sample["labels"]

    base_pred = predict_comment_type(java_model, java_embedder, base_text)

    typo_text = base_text.replace("the", "teh", 1)
    typo_pred = predict_comment_type(java_model, java_embedder, typo_text)
    ok = True
    for i in range(len(base_pred)):
        if base_pred[i] == 1 and typo_pred[i] != 1:
            ok = False
            break
    assert ok, "Single typo changed all predictions"


def test_invariance_python_minor_typos(python_model, python_embedder, python_test_data):
    """Test that minor typos don't completely change Python classification."""
    sample = python_test_data[
        python_test_data["comment_sentence"].str.contains("the", case=False, na=False)
    ].iloc[0]
    base_text = sample["comment_sentence"]
    _ = sample["labels"]

    base_pred = predict_comment_type(python_model, python_embedder, base_text)

    typo_text = base_text.replace("the", "teh", 1)
    typo_pred = predict_comment_type(python_model, python_embedder, typo_text)

    ok = True
    for i in range(len(base_pred)):
        if base_pred[i] == 1 and typo_pred[i] != 1:
            ok = False
            break
    assert ok, "Single typo changed all predictions"


def test_invariance_pharo_minor_typos(pharo_model, pharo_embedder, pharo_test_data):
    """Test that minor typos don't completely change Pharo classification."""
    sample = pharo_test_data[
        pharo_test_data["comment_sentence"].str.contains("the", case=False, na=False)
    ].iloc[0]
    base_text = sample["comment_sentence"]
    _ = sample["labels"]

    base_pred = predict_comment_type(pharo_model, pharo_embedder, base_text)

    typo_text = base_text.replace("the", "teh", 1)
    typo_pred = predict_comment_type(pharo_model, pharo_embedder, typo_text)

    ok = True
    for i in range(len(base_pred)):
        if base_pred[i] == 1 and typo_pred[i] != 1:
            ok = False
            break
    assert ok, "Single typo changed all predictions"


@pytest.mark.skipif(
    not _is_cuda_available(),
    reason="CUDA is not available - Sentence Transformer models require GPU",
)
def test_invariance_java_minor_typos_st(java_st_model, java_test_data):
    """Test that minor typos don't completely change Java Sentence Transformer classification."""

    sample = java_test_data[
        java_test_data["comment_sentence"].str.contains("the", case=False, na=False)
    ].iloc[0]
    base_text = sample["comment_sentence"]
    _ = sample["labels"]

    base_pred = predict_comment_type_st(java_st_model, base_text)

    typo_text = base_text.replace("the", "teh", 1)
    typo_pred = predict_comment_type_st(java_st_model, typo_text)
    ok = True
    for i in range(len(base_pred)):
        if base_pred[i] == 1 and typo_pred[i] != 1:
            ok = False
            break
    assert ok, "Single typo changed all predictions"


@pytest.mark.skipif(
    not _is_cuda_available(),
    reason="CUDA is not available - Sentence Transformer models require GPU",
)
def test_invariance_python_minor_typos_st(python_st_model, python_test_data):
    """Test that minor typos don't completely change Python Sentence Transformer classification."""
    sample = python_test_data[
        python_test_data["comment_sentence"].str.contains("the", case=False, na=False)
    ].iloc[0]
    base_text = sample["comment_sentence"]
    _ = sample["labels"]

    base_pred = predict_comment_type_st(python_st_model, base_text)

    typo_text = base_text.replace("the", "teh", 1)
    typo_pred = predict_comment_type_st(python_st_model, typo_text)

    ok = True
    for i in range(len(base_pred)):
        if base_pred[i] == 1 and typo_pred[i] != 1:
            ok = False
            break
    assert ok, "Single typo changed all predictions"


@pytest.mark.skipif(
    not _is_cuda_available(),
    reason="CUDA is not available - Sentence Transformer models require GPU",
)
def test_invariance_pharo_minor_typos_st(pharo_st_model, pharo_test_data):
    """Test that minor typos don't completely change Pharo Sentence Transformer classification."""
    sample = pharo_test_data[
        pharo_test_data["comment_sentence"].str.contains("the", case=False, na=False)
    ].iloc[0]
    base_text = sample["comment_sentence"]
    _ = sample["labels"]

    base_pred = predict_comment_type_st(pharo_st_model, base_text)

    typo_text = base_text.replace("the", "teh", 1)
    typo_pred = predict_comment_type_st(pharo_st_model, typo_text)

    ok = True
    for i in range(len(base_pred)):
        if base_pred[i] == 1 and typo_pred[i] != 1:
            ok = False
            break
    assert ok, "Single typo changed all predictions"


# ============================================================================
# DIRECTIONAL TESTS
# ============================================================================

# --- CatBoost Tests ---


def test_directional_java_add_deprecation(java_model, java_embedder, java_test_data):
    """Test that adding deprecation keywords increases deprecation prediction."""

    sample = java_test_data[java_test_data["labels"].apply(lambda x: x[0] == 1)].iloc[0]
    base_text = sample["comment_sentence"]

    base_pred = predict_comment_type(java_model, java_embedder, base_text)

    deprecated_text = f"@deprecated {base_text}"
    deprecated_pred = predict_comment_type(java_model, java_embedder, deprecated_text)

    deprecation_idx = config.LABELS["java"].index("deprecation")

    assert deprecated_pred[deprecation_idx] == 1, (
        "The deprecation prediction did not increase as expected"
    )
    assert deprecated_pred[:deprecation_idx].all() == base_pred[:deprecation_idx].all(), (
        "The predictions before deprecation index changed unexpectedly"
    )
    assert (
        deprecated_pred[deprecation_idx + 1 :].all() == base_pred[deprecation_idx + 1 :].all()
    ), "The predictions after deprecation index changed unexpectedly"


def test_directional_python_add_developmentnotes(python_model, python_embedder, python_test_data):
    """Test that adding 'DevelopmentNotes' keyword increases DevelopmentNotes prediction."""
    sample = python_test_data.iloc[0]
    base_text = sample["comment_sentence"]

    base_pred = predict_comment_type(python_model, python_embedder, base_text)

    devnotes_text = f"If you want to: {base_text}"
    devnotes_pred = predict_comment_type(python_model, python_embedder, devnotes_text)

    devnotes_idx = config.LABELS["python"].index("DevelopmentNotes")

    assert devnotes_pred[devnotes_idx] == 1, (
        "The DevelopmentNotes prediction did not increase as expected"
    )
    assert devnotes_pred[:devnotes_idx].all() == base_pred[:devnotes_idx].all(), (
        "The predictions before DevelopmentNotes index changed unexpectedly"
    )
    assert devnotes_pred[devnotes_idx + 1 :].all() == base_pred[devnotes_idx + 1 :].all(), (
        "The predictions after DevelopmentNotes index changed unexpectedly"
    )


def test_directional_pharo_add_example(pharo_model, pharo_embedder, pharo_test_data):
    """Test that adding example code increases Example prediction."""
    sample = pharo_test_data.iloc[0]
    base_text = sample["comment_sentence"]

    base_pred = predict_comment_type(pharo_model, pharo_embedder, base_text)

    example_text = f"example {base_text}"
    example_pred = predict_comment_type(pharo_model, pharo_embedder, example_text)

    example_idx = config.LABELS["pharo"].index("Example")

    assert example_pred[example_idx] == 1, "The Example prediction did not increase as expected"
    assert example_pred[:example_idx].all() == base_pred[:example_idx].all(), (
        "The predictions before Example index changed unexpectedly"
    )
    assert example_pred[example_idx + 1 :].all() == base_pred[example_idx + 1 :].all(), (
        "The predictions after Example index changed unexpectedly"
    )


# --- Sentence Transformer Tests ---


@pytest.mark.skipif(
    not _is_cuda_available(),
    reason="CUDA is not available - Sentence Transformer models require GPU",
)
def test_directional_java_add_deprecation_st(java_st_model, java_test_data):
    """Test that adding deprecation keywords increases deprecation prediction for Sentence Transformer."""

    sample = java_test_data[java_test_data["labels"].apply(lambda x: x[0] == 1)].iloc[0]
    base_text = sample["comment_sentence"]

    base_pred = predict_comment_type_st(java_st_model, base_text)

    deprecated_text = f"@deprecated {base_text}"
    deprecated_pred = predict_comment_type_st(java_st_model, deprecated_text)

    deprecation_idx = config.LABELS["java"].index("deprecation")

    assert deprecated_pred[deprecation_idx] == 1, (
        "The deprecation prediction did not increase as expected"
    )
    assert deprecated_pred[:deprecation_idx].all() == base_pred[:deprecation_idx].all(), (
        "The predictions before deprecation index changed unexpectedly"
    )
    assert (
        deprecated_pred[deprecation_idx + 1 :].all() == base_pred[deprecation_idx + 1 :].all()
    ), "The predictions after deprecation index changed unexpectedly"


@pytest.mark.skipif(
    not _is_cuda_available(),
    reason="CUDA is not available - Sentence Transformer models require GPU",
)
def test_directional_python_add_developmentnotes_st(python_st_model, python_test_data):
    """Test that adding 'DevelopmentNotes' keyword increases DevelopmentNotes prediction for Sentence Transformer."""
    sample = python_test_data.iloc[0]
    base_text = sample["comment_sentence"]

    base_pred = predict_comment_type_st(python_st_model, base_text)

    devnotes_text = f"If you want to: {base_text}"
    devnotes_pred = predict_comment_type_st(python_st_model, devnotes_text)

    devnotes_idx = config.LABELS["python"].index("DevelopmentNotes")

    assert devnotes_pred[devnotes_idx] == 1, (
        "The DevelopmentNotes prediction did not increase as expected"
    )
    assert devnotes_pred[:devnotes_idx].all() == base_pred[:devnotes_idx].all(), (
        "The predictions before DevelopmentNotes index changed unexpectedly"
    )
    assert devnotes_pred[devnotes_idx + 1 :].all() == base_pred[devnotes_idx + 1 :].all(), (
        "The predictions after DevelopmentNotes index changed unexpectedly"
    )


@pytest.mark.skipif(
    not _is_cuda_available(),
    reason="CUDA is not available - Sentence Transformer models require GPU",
)
def test_directional_pharo_add_example_st(pharo_st_model, pharo_test_data):
    """Test that adding example code increases Example prediction for Sentence Transformer."""
    sample = pharo_test_data.iloc[0]
    base_text = sample["comment_sentence"]

    base_pred = predict_comment_type_st(pharo_st_model, base_text)

    example_text = f"example {base_text}"
    example_pred = predict_comment_type_st(pharo_st_model, example_text)

    example_idx = config.LABELS["pharo"].index("Example")

    assert example_pred[example_idx] == 1, "The Example prediction did not increase as expected"
    assert example_pred[:example_idx].all() == base_pred[:example_idx].all(), (
        "The predictions before Example index changed unexpectedly"
    )
    assert example_pred[example_idx + 1 :].all() == base_pred[example_idx + 1 :].all(), (
        "The predictions after Example index changed unexpectedly"
    )
