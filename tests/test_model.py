import pytest


from nygaardcodecommentclassification import config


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

@pytest.mark.parametrize("text, expected_labels",[
    ("function that takes an array and return the maximum value",[1,0,0,0,0,0,0]),
    ("This method is deprecated and should not be used",[0,0,0,0,0,1,0]),
    ("test that we can start with namenodes on the same cluster",[1,0,1,0,0,0,0]),
    ])
def test_minimum_functionality_java(java_model, java_embedder,text, expected_labels):
    """Test Java model on multi-label examples from the test dataset."""
    predictions = predict_comment_type(java_model, java_embedder, text)
    # Verify all expected labels are predicted
    ok=True
    for i in range(len(expected_labels)):
        if predictions[i]!=expected_labels[i]:
            ok=False
            break
    assert ok, "Predictions do not match expected labels"



@pytest.mark.parametrize("text, expected_labels",[
    ("Param: An int used as a counter",[0,1,0,0,0]),
    ("Use this class if you want to serialize objects to JSON format",[0,0,1,0,0]),
    ("response from being loaded in a frame in any site, set the frame",[1,0,1,0,0]),
    ])

def test_minimum_functionality_python(python_model, python_embedder,text, expected_labels):
    predictions = predict_comment_type(python_model, python_embedder, text)
    # Verify all expected labels are predicted
    ok=True
    for i in range(len(expected_labels)):
        if predictions[i]!=expected_labels[i]:
            ok=False
            break
    assert ok, "Predictions do not match expected labels"



@pytest.mark.parametrize("text, expected_labels",[
    ("This example shows how to use",[0,1,0,0,0,0]),
    ("i allow elements to optimize working with children for different cases",[0,0,1,0,0,0]),
    ("then i execute those methods with the example as a receiver",[1,1,0,0,0,0])
    ])
def test_minimum_functionality_pharo(pharo_model, pharo_embedder,text, expected_labels):
    predictions = predict_comment_type(pharo_model, pharo_embedder, text)
    # Verify all expected labels are predicted
    ok=True
    for i in range(len(expected_labels)):
        if predictions[i]!=expected_labels[i]:
            ok=False
            break
    assert ok, "Predictions do not match expected labels"


# --- Sentence Transformer Tests ---

@pytest.mark.parametrize("text, expected_labels",[
    ("function that takes an array and return the maximum value",[1,0,0,0,0,0,0]),
    ("This method is deprecated and should not be used",[0,0,0,0,0,1,0]),
    ("test that we can start with namenodes on the same cluster",[1,0,1,0,0,0,0]),
    ])
def test_minimum_functionality_java_st(java_st_model, text, expected_labels):
    """Test Java Sentence Transformer model on multi-label examples from the test dataset."""
    predictions = predict_comment_type_st(java_st_model, text)
    # Verify all expected labels are predicted
    ok=True
    for i in range(len(expected_labels)):
        if predictions[i]!=expected_labels[i]:
            ok=False
            break
    assert ok, "Predictions do not match expected labels"



@pytest.mark.parametrize("text, expected_labels",[
    ("Param: An int used as a counter",[0,1,0,0,0]),
    ("Use this class if you want to serialize objects to JSON format",[0,0,1,0,0]),
    ("response from being loaded in a frame in any site, set the frame",[1,0,1,0,0]),
    ])
def test_minimum_functionality_python_st(python_st_model, text, expected_labels):
    """Test Python Sentence Transformer model on multi-label examples from the test dataset."""
    predictions = predict_comment_type_st(python_st_model, text)
    # Verify all expected labels are predicted
    ok=True
    for i in range(len(expected_labels)):
        if predictions[i]!=expected_labels[i]:
            ok=False
            break
    assert ok, "Predictions do not match expected labels"



@pytest.mark.parametrize("text, expected_labels",[
    ("This example shows how to use",[0,1,0,0,0,0]),
    ("i allow elements to optimize working with children for different cases",[0,0,1,0,0,0]),
    ("then i execute those methods with the example as a receiver",[1,1,0,0,0,0])
    ])
def test_minimum_functionality_pharo_st(pharo_st_model, text, expected_labels):
    """Test Pharo Sentence Transformer model on multi-label examples from the test dataset."""
    predictions = predict_comment_type_st(pharo_st_model, text)
    # Verify all expected labels are predicted
    ok=True
    for i in range(len(expected_labels)):
        if predictions[i]!=expected_labels[i]:
            ok=False
            break
    assert ok, "Predictions do not match expected labels"

