# Architecture Overview

This page provides a high-level overview of the Nygaard Code Comment Classification system architecture.

## System Components

The system is organized into several key components following a data science project structure:

### 1. Data Pipeline (`nygaardcodecommentclassification/dataset.py`, `features.py`)

- **Data Acquisition**: Downloads datasets from Hugging Face
- **Data Cleaning**: Applies quality filters and normalization
- **Feature Extraction**: Generates sentence embeddings using pre-trained transformers
- **Data Storage**: Processed data stored in `data/` directory with DVC versioning

### 2. Model Training (`nygaardcodecommentclassification/modeling/`)

- **CatBoost Models**: Gradient boosting on pre-computed embeddings
- **SetFit Models**: Fine-tuned sentence transformers for end-to-end classification
- **Hyperparameter Tuning**: Optuna-based optimization
- **Experiment Tracking**: MLflow logging and model registry

### 3. API Service (`nygaardcodecommentclassification/api/`)

- **FastAPI Application**: RESTful API for predictions
- **Prediction Controller**: Manages model loading and inference
- **Monitoring**: Prometheus metrics and health endpoints

### 4. Deployment Infrastructure

- **Docker Containers**: Backend, frontend, and monitoring services
- **Docker Compose**: Orchestration of multi-container application
- **CI/CD**: GitHub Actions for automated testing and deployment
- **Cloud Hosting**: Hugging Face Spaces for public access

### 5. Monitoring and Observability

- **Prometheus**: Metrics collection
- **Grafana**: Dashboard visualization
- **Model Drift Detection**: Monitoring for prediction quality

## Workflow

```
Raw Data (HF) → Cleaning → Feature Extraction → Model Training → API Deployment → Monitoring
```

## Supported Languages

- **Java**: 7 classification categories (summary, Ownership, Expand, usage, Pointer, deprecation, rational)
- **Python**: 5 categories (Usage, Parameters, DevelopmentNotes, Expand, Summary)
- **Pharo**: 6 categories (Keyimplementationpoints, Example, Responsibilities, Intent, Keymessages, Collaborators)

## Model Types

- **CatBoost**: Traditional ML on embeddings
- **Sentence Transformers**: Fine-tuned for specific languages

## API Endpoints

- `GET /models`: List available models
- `GET /languages`: List supported languages
- `POST /predict`: Classify code comments
- Health and metrics endpoints

## Directory Structure

```
├── data/                 # Raw, interim, and processed data
├── models/              # Trained model artifacts
├── nygaardcodecommentclassification/
│   ├── config.py        # Configuration and constants
│   ├── dataset.py       # Data acquisition and cleaning
│   ├── features.py      # Feature extraction
│   ├── modeling/        # Training scripts
│   ├── api/            # API implementation
│   └── monitoring/     # Drift detection
├── docs/               # Documentation
├── tests/              # Test suite
└── docker/             # Container definitions
```