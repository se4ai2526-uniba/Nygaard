# Getting Started

This guide will walk you through setting up and running the Nygaard Code Comment Classification system from scratch.

## Prerequisites

- Python 3.12
- [uv](https://github.com/astral-sh/uv) package manager
- Git
- (Optional) Docker for containerized deployment

## Installation

### Clone the Repository

```bash
git clone https://github.com/se4ai2526-uniba/Nygaard.git
cd Nygaard
```

### Install Dependencies

Install all project dependencies using uv:

```bash
uv sync --all-extras
```

This will create a virtual environment and install all required packages.

### Activate the Environment

```bash
# On Windows
.venv\Scripts\activate

# On Unix/Mac
source .venv/bin/activate
```

## Data Pipeline

### Download Raw Data

Download the dataset from Hugging Face:

```bash
uv run python -m nygaardcodecommentclassification.dataset download
```

This downloads the raw parquet files to `data/raw/`.

### Clean the Data

Apply data cleaning transformations:

```bash
uv run python -m nygaardcodecommentclassification.dataset clean
```

This processes the raw data and saves cleaned versions to `data/interim/`.

### Extract Features

Generate embeddings for model training:

```bash
uv run python -m nygaardcodecommentclassification.features
```

This creates NumPy arrays with embeddings and labels in `data/processed/`.

## Model Training

### Train Models

Train CatBoost and SetFit models for all languages:

```bash
uv run python -m nygaardcodecommentclassification.modeling.train
```

For training with cleaned data:

```bash
uv run python -m nygaardcodecommentclassification.modeling.train --input-dir clean
```

Trained models are saved to `models/{language}/`.

## API Deployment

### Start the API Server

Launch the FastAPI server:

```bash
uv run uvicorn nygaardcodecommentclassification.api.API:app --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`.

### Access API Documentation

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **OpenAPI Schema**: http://localhost:8000/openapi.json

## DVC and DagsHub Integration

Nygaard integrates with [DVC (Data Version Control)](https://dvc.org/) and [DagsHub](https://dagshub.com/) for data and model versioning, enabling reproducible ML pipelines and collaboration.

#### Initialize DVC Remote

```bash
# Initialize DVC (if not already done)
dvc init

# Add DagsHub as remote
dvc remote add origin https://dagshub.com/se4ai2526-uniba/Nygaard

# Configure credentials
dvc remote modify origin --local auth basic
dvc remote modify origin --local user your_username
dvc remote modify origin --local password $DAGSHUB_TOKEN
```

### Using DVC for Data Pipeline

Instead of running individual commands, you can use DVC pipelines:

```bash
# Reproduce the entire pipeline
dvc repro

# Push data and models to DagsHub
dvc push
```

#### Pull from DagsHub

For a fresh clone:

```bash
git clone https://github.com/se4ai2526-uniba/Nygaard.git
cd Nygaard

# Pull actual data and models
dvc pull
```

### Experiment Tracking with DagsHub

DagsHub provides experiment tracking integrated with DVC:

#### Configure MLflow Remote

```bash
# Set DagsHub as MLflow tracking server
export MLFLOW_TRACKING_URI=https://dagshub.com/se4ai2526-uniba/Nygaard.mlflow
```

#### View Experiments

Access your DagsHub repository to see:
- Experiment runs and metrics
- Model artifacts
- Data versions
- Pipeline DAG visualization

## Docker Deployment

### Build and Run with Docker Compose

For a complete deployment with monitoring:

```bash
# Build all services
docker-compose build

# Start all services
docker-compose up -d

# View logs
docker-compose logs -f
```

Services will be available at:
- **API**: http://localhost:8000
- **Frontend**: http://localhost:8501
- **Grafana**: http://localhost:3000
- **Prometheus**: http://localhost:9090
- **Locust**: http://localhost:8089

## Development Workflow

### Quick Setup (for development)

If you just want to test the API without training models:

```bash
# Install dependencies
uv sync

# Start API (models will be loaded from pre-trained artifacts on DagsHub)
uv run uvicorn nygaardcodecommentclassification.api.API:app --host 0.0.0.0 --port 8000
```

### Getting Help

- Check the [API Reference](../api/overview.md) for detailed endpoint documentation
- Review the [Architecture](../architecture/overview.md) for system understanding
- Run tests with `uv run pytest` to verify installation

## Next Steps

- Explore the [Dataset Card](../project-docs/DATASET_CARD.md) to understand the data
- Review the [Model Card](../project-docs/MODEL_CARD.md) for model details
- Check the [Reports](../reports/test_report.md) for test results
- Learn about the [Methodology](../project-docs/MLCanvas.md) and project approach
