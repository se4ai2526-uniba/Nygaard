# NygaardCodeCommentClassification

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

This task is about Code Comment Classification for 3 different programming languages. This task is inspired by a challenge and will be used for the SEAES course


## Milestone 1: Inception

In Milestone 1 we set up the project structure by using the [Cookiecutter Data Science template](https://cookiecutter-data-science.drivendata.org/#quickstart). We also created the MLCanvas file describing the project.

---

## Milestone 2: Reproducibility

### Initial Setup
We created a virtual environment with <b>uv</b> and installed all necessary dependencies.

### DVC Integration
We configured all necessary files for DVC integration and created a reproducible pipeline for our experiments

### MLFlow Integration
Within our code we integrated MLFlow to track experiments and log parameters, metrics, and artifacts.

### Code Implementation
  - Downloading the raw dataset
  - Extracting feature from the raw dataset
  - Training the model
  - Evaluating the model

Link to the (final) pull request: <https://github.com/se4ai2526-uniba/Nygaard/pull/8>

---

## Milestone 3: Quality Assurance

**Previous Milestone feedback**

* Updated [README](https://github.com/se4ai2526-uniba/Nygaard/tree/Milestone3/README.md) with Milestone 1 and Milestone 2 details.
* [MLFlow Revising](https://github.com/se4ai2526-uniba/Nygaard/pull/17): we grouped evaluation experiments to easily compare them with eachother.

### [Code Quality Tests](https://github.com/se4ai2526-uniba/Nygaard/pull/19)

- Created tests for code quality.

### [Docstring and Type Hinting](https://github.com/se4ai2526-uniba/Nygaard/pull/28)

- Added docstrings and type hinting to all functions and methods in the codebase.

### [Data Quality Tests](https://github.com/se4ai2526-uniba/Nygaard/pull/21)

- Created tests for data quality.

### [Dataset Cleaning](https://github.com/se4ai2526-uniba/Nygaard/pull/23)

- Implemented functions to clean the dataset according to the data quality tests result.

### [Model Quality Tests](https://github.com/se4ai2526-uniba/Nygaard/pull/26)

- Created tests for model quality.

- [Tests Report](https://github.com/se4ai2526-uniba/Nygaard/pull/30) in [test_report.md](https://github.com/se4ai2526-uniba/Nygaard/blob/Milestone3/reports/test_report.md)




Link to the (final) pull request: <https://github.com/se4ai2526-uniba/Nygaard/pull/31>

---

## Milestone 4: API

**Previous Milestone feedback**
- [Data Quality Tests Update](https://github.com/se4ai2526-uniba/Nygaard/pull/39): Updated test for data quality

### [ML Pipeline Update](https://github.com/se4ai2526-uniba/Nygaard/pull/44)
- Fixed some issues in the ML Pipeline to use the cleaned dataset and improved model training.

### [Model Card Creation](https://github.com/se4ai2526-uniba/Nygaard/pull/43)
- Created a model card to document the model's details, intended use, and limitations.

### [Dataset Card Creation](https://github.com/se4ai2526-uniba/Nygaard/pull/40)
- Created a dataset card to document the dataset's details, collection process, and potential biases.

### [API Implementation](https://github.com/se4ai2526-uniba/Nygaard/pull/41)
- Developed an API using FastAPI to serve the trained model for predictions. 
- Developed test cases for the API endpoints to ensure functionality and reliability.


Link to the (final) pull request: <https://github.com/se4ai2526-uniba/Nygaard/pull/45>

---

## Milestone 5: Deployment

### [Previous Milestone Feedback](https://github.com/se4ai2526-uniba/Nygaard/pull/47) 
- Applied feedback

### [README Update](https://github.com/se4ai2526-uniba/Nygaard/pull/56) 
- Updated README with Milestone4 Info

### [API Dockerfile](https://github.com/se4ai2526-uniba/Nygaard/pull/54) 
- Created Docker for Backend

### [GUI Dockerfile](https://github.com/se4ai2526-uniba/Nygaard/pull/57) 
- Created Docker for Frontend

### [GitHub Actions](https://github.com/se4ai2526-uniba/Nygaard/pull/60) 
- Created GitHub Actions

### [Frontend](https://github.com/se4ai2526-uniba/Nygaard/pull/59) 
- Created Frontend

### [Docker Compose](https://github.com/se4ai2526-uniba/Nygaard/pull/58) 
- Created Docker Compose

### Final Deployment
Deploy [backend](https://huggingface.co/spaces/se4ai2526-uniba-nygaard/NygaardCodeComment-backend) and [frontend](https://huggingface.co/spaces/se4ai2526-uniba-nygaard/NygaardCodeComment-frontend) on Hugging Face Spaces

Link to the (final) pull request: <https://github.com/se4ai2526-uniba/Nygaard/pull/61>

---
## Milestone 6: Monitoring

### [Locust](https://github.com/se4ai2526-uniba/Nygaard/pull/70)
- Created Locust files for loading test for resource monitoring

### [Prometheus](https://github.com/se4ai2526-uniba/Nygaard/pull/73)
- Created Prometheus configuration files to collect metrics for resource monitoring

### [Grafana](https://github.com/se4ai2526-uniba/Nygaard/pull/72)
- Created Grafana configuration files to visualize metrics for resource monitoring

### [Docker Compose](https://github.com/se4ai2526-uniba/Nygaard/pull/74)
- Updated Docker Compose to include new services for resource monitoring

### [Performance Monitoring](https://github.com/se4ai2526-uniba/Nygaard/pull/75)
- Created files and tests to simulate data drift for performance monitoring

### [Project Documentation](https://github.com/se4ai2526-uniba/Nygaard/pull/77)
- Created project documentation file

### [MKDocs](https://github.com/se4ai2526-uniba/Nygaard/pull/78)
- Created files to populated MKDocs documentation

### [Github Actions Bug Fixes](https://github.com/se4ai2526-uniba/Nygaard/pull/79)
- Solved bugs in Github Actions

Link to the (final) pull request: <https://github.com/se4ai2526-uniba/Nygaard/pull/83>

---

## Project Organization

```
├── Makefile                   <- Makefile with convenience commands
├── docker-compose.yml         <- Docker Compose configuration for multi-container setup
├── Dockerfile.backend         <- Dockerfile for the backend API service
├── Dockerfile.frontend        <- Dockerfile for the frontend service
├── Dockerfile.locust          <- Dockerfile for Locust load testing
├── dvc.yaml                   <- DVC pipeline configuration
├── mkdocs.yml                 <- MkDocs configuration for documentation
├── prometheus.yml             <- Prometheus monitoring configuration
├── pyproject.toml             <- Project configuration file with package metadata
├── data
│   ├── interim                <- Intermediate data that has been transformed
│   ├── processed              <- The final, canonical data sets for modeling
│   └── raw                    <- The original, immutable data dump
├── docs                       <- MkDocs documentation source
│   ├── api                    <- API documentation
│   ├── architecture           <- Architecture documentation
│   ├── docs                   <- Documentation guides
│   ├── project-docs           <- Project documentation
│   ├── reference              <- Code reference documentation
│   └── reports                <- Reports and test results
│       |── test_report.md         <- Test reports
│       └── documentation.md       <- Project documentation 👈
├── Grafana                    <- Grafana dashboard configurations
│   ├── dashboards
│   └── datasources
├── models                     <- Trained and serialized models
├── notebooks                  <- Jupyter notebooks
├── nygaardcodecommentclassification  <- Source code for use in this project
│   ├── api                    <- API-related modules
│   │   ├── API.py             <- FastAPI application
│   │   ├── controllers.py     <- API controllers
│   │   ├── frontend.py        <- Streamlit frontend
│   │   ├── locustfile.py      <- Locust load testing
│   │   ├── models.py          <- API models/schemas
│   │   ├── monitoring_endpoints.py
│   │   ├── monitoring.py      <- API monitoring
│   │   └── schemas.py         <- Pydantic schemas
│   ├── config.py              <- Configuration variables
│   ├── dataset.py             <- Data downloading and processing
│   ├── features.py            <- Feature extraction code
│   ├── modeling               <- ML modeling code
│   │   ├── predict.py         <- Model inference code
│   │   └── train.py           <- Model training code
│   └── monitoring             <- Monitoring and drift detection
│       └── drift.py           <- Drift detection code
├── references                 <- Data dictionaries and manuals
├── site                       <- Built MkDocs site
├── tests                      <- Test suite
└── uv.lock                    <- UV lock file
```

--------

<div align="center">🚀</div>
