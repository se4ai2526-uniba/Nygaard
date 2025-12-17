# Data Pipeline

This page describes the data processing pipeline used in Nygaard.

## Data Sources

The project uses the [NLBSE/nlbse26-code-comment-classification](https://huggingface.co/datasets/NLBSE/nlbse26-code-comment-classification) dataset from Hugging Face, which contains code comment classification data for three programming languages.

## Pipeline Stages

### 1. Data Acquisition

```python
# Download raw datasets
from datasets import load_dataset
ds = load_dataset("NLBSE/nlbse26-code-comment-classification")
```

Raw data is saved as parquet files in `data/raw/`:
- `java_train-00000-of-00001.parquet`
- `java_test-00000-of-00001.parquet`
- `python_train-00000-of-00001.parquet`
- `python_test-00000-of-00001.parquet`
- `pharo_train-00000-of-00001.parquet`
- `pharo_test-00000-of-00001.parquet`

### 2. Data Cleaning

The cleaning pipeline applies several transformations:

#### Cleaning Steps

1. **Squash Conflicting Labels**: Merge multi-label targets for duplicate `combo` values using logical OR
2. **Remove Duplicate Combos**: Drop remaining duplicate `combo` rows
3. **Remove Short Comments**: Filter comments shorter than 5 characters
4. **Clean Combo Whitespace**: Normalize whitespace in `combo` field
5. **Remove Java Extension**: Strip `.java` suffix from Java combos
6. **Remove Duplicates Again**: Final deduplication

#### Example Cleaning Functions
```python
def remove_short_comments(dataset, min_length=5):
    """Remove comments shorter than minimum length."""
    return dataset[dataset["comment_sentence"].str.len() >= min_length]

def clean_whitespace_in_combo(dataset):
    """Normalize whitespace in combo field."""
    # Remove tabs, collapse spaces, remove empty lines
    pass
```

Cleaned data is stored in `data/interim/` as parquet files.

### 3. Feature Extraction

Features are extracted using sentence transformers:

```python
from setfit import SetFitModel

# Load pre-trained model
model = SetFitModel.from_pretrained("sentence-transformers/paraphrase-MiniLM-L6-v2")

# Generate embeddings
embeddings = model.encode(texts)
```

#### Feature Types

- **Embeddings**: 384-dimensional vectors from paraphrase-MiniLM-L6-v2
- **Labels**: Multi-hot encoded arrays for each language's categories

Processed features are saved as NumPy arrays in `data/processed/`:

- `embeddings_java_train.npy`
- `labels_java_train.npy`
- etc.

### 4. Data Quality Tests

The pipeline includes comprehensive data quality validation:

- **Completeness**: Check for missing values
- **Uniqueness**: Verify no duplicate entries
- **Validity**: Ensure labels are within expected ranges
- **Consistency**: Cross-field validation

## Language-Specific Details

### Java

- **Categories**: summary, Ownership, Expand, usage, Pointer, deprecation, rational
- **Combo Format**: Class/method identifiers, often with `.java` extension
- **Cleaning**: Special handling for Java file extensions

### Python

- **Categories**: Usage, Parameters, DevelopmentNotes, Expand, Summary
- **Combo Format**: Function/class names with module paths
- **Cleaning**: Standard whitespace normalization

### Pharo

- **Categories**: Keyimplementationpoints, Example, Responsibilities, Intent, Keymessages, Collaborators
- **Combo Format**: Class>>method syntax
- **Cleaning**: Standard processing

## Data Versioning

All data artifacts are versioned using DVC:

- Raw data: `dvc add data/raw/*.parquet`
- Processed data: `dvc add data/processed/*.npy`
- Pipeline: `dvc.yaml` defines reproduction steps

## Quality Metrics

After cleaning:

- Java: ~10k training samples
- Python: ~8k training samples  
- Pharo: ~6k training samples

All datasets maintain train/test splits for evaluation.