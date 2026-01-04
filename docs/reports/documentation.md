# Nygaard Team Report (Code Comment Classification)

## Index
- [Nygaard Group](#nygaard-group)
    - [**Davide Cirilli**](#davide-cirilli)
    - [**Mattia Curri** ](#mattia-curri)
    - [**Emanuele Fontana**](#emanuele-fontana)
    - [**Angelantonio Fedele Murolo**](#angelantonio-fedele-murolo)
- [Introduction](#1-introduction)
- [Milestone1: Inception](#2-milestone1-inception)
- [Milestone2: Reproducibility](#3-milestone2-reproducibility)
- [Milestone3: Quality Assurance](#4-milestone3-quality-assurance)
- [Milestone4: API](#5-milestone4-api)
- [Milestone5: Deployment](#6-milestone5-deployment)
- [Milestone6: Monitoring](#7-milestone6-monitoring)


## Nygaard group




### [**Davide Cirilli**](https://github.com/Davy592)

23 y.o., Molfetta (BA) <br>
d.cirilli2@studenti.uniba.it

<br>



### [**Mattia Curri**](https://github.com/mattiacurri)

23 y.o., Ceglie Messapica (BR) <br>
m.curri8@studenti.uniba.it

<br>



### [**Emanuele Fontana**](https://github.com/Fonty02)

23 y.o., Matera (MT) <br>
e.fontana7@studenti.uniba.it

<br>



### [**Angelantonio Fedele Murolo**](https://github.com/AngeloTetro)

23 y.o., Giovinazzo (BA)  <br>
a.murolo7@studenti.uniba.it



---

# 1. Introduction

In this report we present the most important design choices of our project for the course "Software Engineering For AI-Enabled Systems" at the University of Bari "Aldo Moro". The project is focused on the classification of code comments using machine learning techniques, based on the [NLBSE2026 challenge](https://nlbse2026.github.io/tools/)

![Milestones](figures/Milestones.png)  
<sub>Project Milestones</sub>

---

# 2. Milestone1: Inception

Milestone1 was focused on the inception phase of the project. During this phase we defined the [MLCanvas](../project-docs/MLCanvas.md) for our project and the creation of the repository structure following the [cookie-cutter-data-science](https://drivendata.github.io/cookiecutter-data-science/) template. We decided to use [uv](https://docs.astral.sh/uv/) instead of pip for dependency management, due to its simplicity and ease of use.

---

# 3. Milestone2: Reproducibility

Milestone2 was focused on the reproducibility of our experiments. To ensure reproducibility we relied on the use of [Dagshub](https://dagshub.com/) platform, which allows us to track our experiments and manage our data and code versions. We created a [DagsHub repository](https://dagshub.com/se4ai2526-uniba/Nygaard) for our project and integrated it with our [GitHub repository](https://github.com/se4ai2526-uniba/Nygaard). Dagshub also allows us to create [MLFlow](https://mlflow.org/) experiments and track our model performance over time and [DVC](https://dvc.org/) for data versioning.

![Final pipeline](figures/Pipeline.png)  
<sub>Final pipeline architecture</sub>

With dvc.yaml we defined the pipeline of our project, which is composed of the following stages:

- **Data download**: download the dataset from the source.
- **Data cleaning**: clean the dataset and prepare it for the model training (this was introduced after Milestone3).
- **Feature engineering**: extract features from the code comments. We decided to use the baseline model of the challenge to extract emebeddings.
- **Model training**: train the machine learning model. We decided to train CatBoost model on the extracted embeddings with hyperparameter tuning using Optuna and also to finetune a [SentenceTransformer](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L6-v2) model.
- **Model evaluation**: evaluate the model performance using the metrics defined in the challenge (F1-score, GFLOPS, Time).

Concerning experiments tracking both training and evaluation. For the training we have separated experiments based on the pair (model, language) used so that we can easily watch the training process of each model on each language.
 For the evaluation we have created a single experiment that tracks all the evaluation metrics for each model trained so that we can easily compare the performance of different models.



---

# 4. Milestone3: Quality Assurance

Milestone3 was focused on the quality assurance of our project. To ensure the quality of our code we used [pre-commit](https://pre-commit.com/) hooks to automatically format and check our code using [ruff](https://docs.astral.sh/ruff/)

To ensure the quality of data we have implemented a data validation test-suite (`tests/test_data.py`) both using [Deepchecks](https://deepchecks.com/) and custom tests to check for data consistency and correctness that allowed us to identify and fix data issues during the data cleaning stage.

To ensure the quality of our models we have implemented a model validation test-suite (`tests/test_model.py`) that checks for model performance and robustness. At the end, despite better performance of the SentenceTransformer model, we decided to use the CatBoost model as our final model because tests showed that it was more robust to data variations.


For testing our project we used pytest framework. The tests are located in the folder `tests/` at the root of the repository.
You can check the report about tests [here](test_report.md).


---

# 5. Milestone4: API

Milestone4 was focused on the creation of a REST API to serve our model. We used [FastAPI](https://fastapi.tiangolo.com/) to create the API. The API exposes an endpoint that takes as input the language, the code comment and the class name and returns the predicted classes of the code comment. 

The [DATASET_CARD.md](../project-docs/DATASET_CARD.md) and the [MODEL_CARD.md](../project-docs/MODEL_CARD.md) were created to document the dataset used and the model trained.



---


# 6. Milestone5: Deployment

Milestone5 was focused on the deployment of our API. We used [Docker](https://www.docker.com/) to containerize our backend and our frontend in a microservice fashion, orchestrated using [Docker Compose](https://docs.docker.com/compose/).

For Continuous Integration and Continuous Deployment (CI/CD), we utilized GitHub Actions to automate the building of Docker images, code quality checks with Ruff, and the execution of test suites via Pytest. Additionally, we developed an MKDocs site to document both the project's design choices and the code. The documentation is automatically deployed to GitHub Pages through GitHub Actions.

Note: Some GitHub Actions tests may fail due to issues with the original dataset and tests related to the SentenceTransformer model's behavior, which was not retrained as we selected CatBoost as the final model.

Note: The MKDocs documentation may contain sensitive project information. The public deployment on GitHub Pages is intended for demonstration purposes only. In a production environment, access should be restricted or the documentation deployed on a private server accessible only to the team, similar to the API deployment.

The final *CatBoost* model deployed is dinamically selected based on the best model from the MLFlow experiments tracking.

Two different applications were deployed.

The primary deployment is hosted on **Hugging Face Spaces**. The architecture consists of two distinct microservices:
* **Frontend Interface**: Accessible [here](https://se4ai2526-uniba-nygaard-nygaardcodecomment-frontend.hf.space/), providing a user-friendly environment for submitting requests.
* **Backend API**: Available [here](https://se4ai2526-uniba-nygaard-nygaardcodecomment-backend.hf.space/), where users can consult the FastAPI documentation or perform programmatic requests (e.g., via `curl`) using dedicated endpoints.

> **Note**: Due to Hugging Face's resource management policy, the instances may require a brief initialization period if they have transitioned into an idle state.

The second one is deployed on a private server of a team member. The frontend is reachable [here](http://cirillinet.ddns.net:9001). (Note: the server could be offline sometimes due to it being a personal server).



---


# 7. Milestone6: Monitoring


Milestone6 was focused on the monitoring of our deployed API. We used [Prometheus](https://prometheus.io/) to collect metrics from our API and [Grafana](https://grafana.com/) to visualize the metrics collected. We created a dashboard in Grafana to monitor the our resources usage (CPU, GPU). To test the monitoring system we used [Locust](https://locust.io/) to simulate load on our API and check how it behaves under stress.

For what concerning performance monitoring of the model, we used Alibi-Detect to check for data drift over time and a manual script for detecting label drift over time. To simulate data drift we created a [custom script](../reference/monitoring/drift.md) that modifies the input data and checks how the model performance changes over time.


## Load Testing

[Here](Locust-se4ai2526-uniba-nygaard-nygaardcodecomment-backend.hf.space.html) you can find the result of Locust load testing on our deployed API on HuggingFace spaces


[Here](Locust_davide.html) you can find the result of Locust load testing on our deployed API on private server

This is an example of what Grafana dashboard looks like during the load testing on our private server:
![Grafana Dashboard](figures/GrafanaHardware.png)

![Grafana Dashboard2](figures/GrafanaRichieste.png)


## Label Drift Monitoring

To monitor the performance of our deployed model over time, we implemented a label drift detection system using the [custom drift monitoring script](../reference/monitoring/drift.md). Label drift occurs when the distribution of labels changes significantly between the training data and new incoming data in production, which can indicate concept drift and model degradation.

### Label drift simulation

The drift monitoring system operates through the following workflow:

1. **Data Loading**: The system loads the real training dataset for a specific programming language. This training data serves as the reference distribution against which all future data is compared.

2. **Synthetic Drift Simulation**: To test and monitor the system, synthetic drifted data is generated by:
   - Sampling real code comments from the training set (with replacement if needed)
   - Replacing their original labels with completely random label assignments
   - The `drift_intensity` parameter controls the proportion of samples affected (e.g., 0.8 = 80% of samples have random labels)
   - Since our problem is multilabel, random labels are generated by randomly selecting 1 to N/2 active classes for each affected sample

3. **Drift Detection**: The actual drift check compares the label distributions between:
   - **Training data** (reference distribution): Statistical baseline from the original training set
   - **Current monitoring data** (production distribution): Real predictions or simulated drifted data
   
   The drift score is calculated as the **maximum absolute difference** in label frequencies across all classes:
   ```
   drift_score = max(|frequency_train[i] - frequency_current[i]|) for all classes i
   ```

4. **Significance Threshold**: A drift is considered significant if the score exceeds **0.1** (10% maximum change in any label frequency). When exceeded, a warning is logged and the drift status is set to `DETECTED`.

5. **HTML Report Generation**: A comprehensive HTML report is generated showing:
   - Drift status (detected or not)
   - Label drift score value
   - All labels used for the language
   - Detailed frequency distributions for both training and current data
   - Timestamp of report generation


### Data Drift Monitoring

In addition to label drift, we also monitor **Data Drift**, which refers to changes in the distribution of the input data (code comments) themselves. This is crucial because if the input data distribution changes significantly (e.g., new coding styles, different vocabulary), the model's performance may degrade even if the label distribution remains constant.

We use the **Alibi Detect** library to perform data drift detection.

#### Data Drift Simulation and Detection

1.  **Embeddings as Input**: Instead of monitoring raw text, we monitor the **embeddings** generated by our SentenceTransformer model. This allows us to detect semantic changes in the data.
2.  **Drift Simulation**: To test the monitoring system, we simulate data drift by adding **Gaussian noise** to the embeddings of the training data. This simulates a shift in the feature space.
3.  **Detection Method**: We use the **Maximum Mean Discrepancy (MMD)** method (`MMDDrift` in Alibi Detect). MMD is a statistical test that measures the distance between two probability distributions (reference vs. current).
4.  **Significance Threshold**: The detector calculates a **p-value**. If the p-value is below the threshold of **0.05**, we reject the null hypothesis (that the distributions are the same) and flag that **Data Drift is DETECTED**.

Examples of generated reports are available in the `reports/monitoring/` folder under the name `<language>_drift_report.html`


---



