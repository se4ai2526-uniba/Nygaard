"""Locust performance testing file for Nygaard API."""

import random

from datasets import load_dataset
from locust import HttpUser, between, task

# Load dataset
java_dataset = load_dataset("NLBSE/nlbse26-code-comment-classification", split="java_train")
python_dataset = load_dataset("NLBSE/nlbse26-code-comment-classification", split="python_train")
pharo_dataset = load_dataset("NLBSE/nlbse26-code-comment-classification", split="pharo_train")

# Filter texts by language
java_texts = [item["combo"] for item in java_dataset]
python_texts = [item["combo"] for item in python_dataset]
pharo_texts = [item["combo"] for item in pharo_dataset]


class NygaardUser(HttpUser):
    """Simulated user for Nygaard API performance testing.

    The user performs various tasks such as predicting code comment classifications.
    """

    wait_time = between(5, 10)

    @task(10)
    def predict_python(self):
        """Task to send prediction requests for Python code comments."""
        self.client.post(
            "/predict",
            json={
                "texts": [random.choice(python_texts)],
                "language": "python",
                "model_type": "catboost",
                "class_names": ["user"],
            },
        )

    @task(10)
    def predict_java(self):
        """Task to send prediction requests for Java code comments."""
        self.client.post(
            "/predict",
            json={
                "texts": [random.choice(java_texts)],
                "language": "java",
                "model_type": "catboost",
                "class_names": ["user"],
            },
        )

    @task(10)
    def predict_pharo(self):
        """Task to send prediction requests for Pharo code comments."""
        self.client.post(
            "/predict",
            json={
                "texts": [random.choice(pharo_texts)],
                "language": "pharo",
                "model_type": "catboost",
                "class_names": ["user"],
            },
        )

    @task
    def get_models(self):
        """Task to get available models from the API."""
        self.client.get("/models")

    @task
    def get_languages(self):
        """Task to get supported languages from the API."""
        self.client.get("/languages")
