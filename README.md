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

###  [ML Pipeline Update](https://github.com/se4ai2526-uniba/Nygaard/pull/44):
- Fixed some issues in the ML Pipeline to use the cleaned dataset and improved model training.

### [Model Card Creation](https://github.com/se4ai2526-uniba/Nygaard/pull/43):
- Created a model card to document the model's details, intended use, and limitations.

### [Dataset Card Creation](https://github.com/se4ai2526-uniba/Nygaard/pull/40):
- Created a dataset card to document the dataset's details, collection process, and potential biases.

### [API Implementation](https://github.com/se4ai2526-uniba/Nygaard/pull/41):
- Developed an API using FastAPI to serve the trained model for predictions. 
- Developed test cases for the API endpoints to ensure functionality and reliability.


Link to the (final) pull request: <https://github.com/se4ai2526-uniba/Nygaard/pull/45>

---

## Milestone 5: Deployment

### [Previous Milestone Feedback](https://github.com/se4ai2526-uniba/Nygaard/pull/47): 
- applied feedback

### [ReadME Update](https://github.com/se4ai2526-uniba/Nygaard/pull/56): 
- updated ReadMe with Milestone4 Info

### [API DockerFile](https://github.com/se4ai2526-uniba/Nygaard/pull/54): 
- created docker for backend

### [GUI DockerFile](https://github.com/se4ai2526-uniba/Nygaard/pull/57): 
- created docker for fronted

### [GitHub Actions](https://github.com/se4ai2526-uniba/Nygaard/pull/60): 
- created github actions

### [FrontEnd](https://github.com/se4ai2526-uniba/Nygaard/pull/59): 
- created front end

### [Docker Compose](https://github.com/se4ai2526-uniba/Nygaard/pull/58): 
- created docker compose

### Final Deployment
Deploy [backend](https://huggingface.co/spaces/se4ai2526-uniba-nygaard/NygaardCodeComment-backend) and [frontend](https://huggingface.co/spaces/se4ai2526-uniba-nygaard/NygaardCodeComment-frontend) on Hugging Face Spaces


---
## Milestone6: Monitoring

### [Locust](https://github.com/se4ai2526-uniba/Nygaard/pull/70):
- Created locust files for loading test for resource monitoring

### [Prometheus](https://github.com/se4ai2526-uniba/Nygaard/pull/73):
- Created prometheus configuration files to collect metrics for resource monitoring

### [Grafana](https://github.com/se4ai2526-uniba/Nygaard/pull/72):
- Created grafana configuration files to visualize metrics for resource monitoring

### [Docker compose](https://github.com/se4ai2526-uniba/Nygaard/pull/74):
- Updated docker compose to include newn images

### [Performance Monitoring](https://github.com/se4ai2526-uniba/Nygaard/pull/75):
- Created files and tests to simulate data drift for performance monitoring

### [Project Documentation](https://github.com/se4ai2526-uniba/Nygaard/pull/77):
- Created project documentation file

### [MKDocs](https://github.com/se4ai2526-uniba/Nygaard/pull/78):
- Created files to populated MKDocs documentation

### [BugFixes](https://github.com/se4ai2526-uniba/Nygaard/pull/79):
- Updated files to solve some bug fixes related di GitHub Actions


---

## Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
│   └── MLCanvas.md    <- ML Canvas about the project
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         nygaardcodecommentclassification and configuration for tools like black
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
├── setup.cfg          <- Configuration file for flake8
│
└── nygaardcodecommentclassification   <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes nygaardcodecommentclassification a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset.py              <- Scripts to download or generate data
    │
    ├── features.py             <- Code to create features for modeling
    │
    ├── modeling                
    │   ├── __init__.py 
    │   ├── predict.py          <- Code to run model inference with trained models          
    │   └── train.py            <- Code to train models
    │
    └── plots.py                <- Code to create visualizations
```

--------

<div align="center">🚀</div>
