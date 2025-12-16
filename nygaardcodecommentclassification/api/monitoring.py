"""Monitoring setup for Nygaard API using Prometheus."""

import os
from typing import Callable

from prometheus_client import Counter
from prometheus_fastapi_instrumentator import Instrumentator, metrics
from prometheus_fastapi_instrumentator.metrics import Info

# Let's use environment variables METRICS_NAMESPACE and METRICS_SUBSYSTEM for logical grouping of metrics
NAMESPACE = os.environ.get("METRICS_NAMESPACE", "nygaard")
SUBSYSTEM = os.environ.get("METRICS_SUBSYSTEM", "api")

instrumentator = Instrumentator(
    should_group_status_codes=True,
    should_ignore_untemplated=True,
    should_instrument_requests_inprogress=True,
    excluded_handlers=["/metrics"],
    inprogress_name="nygaard_inprogress",
    inprogress_labels=True,
)

# ----- add metrics -----

instrumentator.add(
    metrics.request_size(
        should_include_handler=True,
        should_include_method=True,
        should_include_status=True,
        metric_namespace=NAMESPACE,
        metric_subsystem=SUBSYSTEM,
    )
)
instrumentator.add(
    metrics.response_size(
        should_include_handler=True,
        should_include_method=True,
        should_include_status=True,
        metric_namespace=NAMESPACE,
        metric_subsystem=SUBSYSTEM,
    )
)
instrumentator.add(
    metrics.latency(
        should_include_handler=True,
        should_include_method=True,
        should_include_status=True,
        metric_namespace=NAMESPACE,
        metric_subsystem=SUBSYSTEM,
    )
)


# ----- custom metrics -----
def http_requests_total_custom(
    metric_name: str = "http_requests_total",
    metric_doc: str = "Total HTTP Requests",
) -> Callable[[Info], None]:
    """Docstring per http_requests_total_custom.

    :param metric_name: Descrizione
    :type metric_name: str
    :param metric_doc: Descrizione
    :type metric_doc: str
    :return: Descrizione
    :rtype: Callable[[Info], None]
    """
    METRIC = Counter(
        metric_name,
        metric_doc,
        labelnames=["method", "endpoint", "status", "model", "language"],
    )

    def instrumentation(info: Info) -> None:
        model = ''
        language = ''
        if info.modified_handler == "/predict":
            model = info.response.headers.get("X-model", '')
            language = info.response.headers.get("X-language", '')
        METRIC.labels(
            method=info.method,
            endpoint=info.modified_handler,
            status=str(info.response.status_code),
            model=model,
            language=language
        ).inc()

    return instrumentation

import json

from prometheus_client import Counter

from nygaardcodecommentclassification.api.schemas import PredictionRequest
from nygaardcodecommentclassification.config import LABELS


def catboost_model_output(
    metric_name: str = "catboost_model_output",
    metric_doc: str = "Output value of model",
) -> Callable[[Info], None]:
    """Docstring per catboost_model_output.
    
    :param metric_name: Descrizione
    :type metric_name: str
    :param metric_doc: Descrizione
    :type metric_doc: str
    :return: Descrizione
    :rtype: Callable[[Info], None]
    """
    METRIC = Counter(
        metric_name,
        metric_doc,
        labelnames=["language", "label"],
        namespace=NAMESPACE,
        subsystem=SUBSYSTEM,
    )

    def instrumentation(info: Info) -> None:
        if info.modified_handler == "/predict":
            try:
                language = info.response.headers.get("X-language", "")
                predicted_labels_str = info.response.headers.get("X-predicted-labels", "[]")
                predicted_labels = json.loads(predicted_labels_str)
            except (json.JSONDecodeError, AttributeError):
                predicted_labels = []
                language = ""

            if predicted_labels and language:
                # Get possible labels for the language from config
                possible_labels = LABELS.get(language, [])
                for label in predicted_labels:
                    if label in possible_labels:
                        METRIC.labels(language=language, label=label).inc()

    return instrumentation

instrumentator.add(http_requests_total_custom())
instrumentator.add(catboost_model_output())

