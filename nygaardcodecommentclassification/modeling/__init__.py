"""Model training and evaluation for code-comment classification.

This package contains the training and inference entry points used in the
project:

- `train`: scripts and utilities to train models (e.g., CatBoost over
        embeddings and SetFit sentence-transformer variants) with MLflow logging.
- `predict`: utilities to discover trained artifacts, run evaluation on test
        splits across languages, compute metrics, and log results to MLflow.

Model artifacts are stored under `models/`, and datasets/labels are expected
under `data/` as configured in `nygaardcodecommentclassification.config`.
"""
