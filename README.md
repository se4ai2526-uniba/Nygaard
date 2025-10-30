# NygaardCodeCommentClassification

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

This task is about Code Comment Classification for 3 different programming languages. This task is inspired by a challenge and will be used for the SEAES course


## Milestone 1: Inception

In Milestone 1 we set up the project structure by using the [Cookiecutter Data Science template](https://cookiecutter-data-science.drivendata.org/#quickstart). We also created the MLCanvas file describing the project.


## Milestone 2: Reproducibility

### Initial Setup
 We created a virtual environment with <b>uv</b> and installed all necessary dependencies.

### DVC Integration
We configured all necessary files for DVC integration and created a reproducible pipeline for our experiments

### MFLow Integration
Within our code we integrated MLFlow to track experiments and log parameters, metrics, and artifacts.

### Code Implementation
  - Downloading the raw dataset
  - Extracting feature from the raw dataset
  - Training the model
  - Evaluating the model

Link to the (final) pull request: <https://github.com/se4ai2526-uniba/Nygaard/pull/8>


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

