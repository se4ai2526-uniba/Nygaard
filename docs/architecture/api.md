# API Architecture

This page describes the REST API implementation for model serving and predictions.

## FastAPI Application

The API is built with FastAPI for high-performance asynchronous serving:

```python
from fastapi import FastAPI

app = FastAPI(
    title="Nygaard Code Comment Classification API",
    description="Multi-label classification API for code comments",
    version="1.0",
)
```

## Core Components

### Prediction Controller

Manages model loading and inference:

```python
class PredictionController:
    def __init__(self):
        self.models = {}  # Cache loaded models
        
    def startup(self):
        # Load all models into memory
        
    def predict(self, texts, class_names, language, model_type):
        # Run inference
        pass
```

## API Endpoints

### GET /models
Returns available models grouped by language:

```json
{
  "java": ["catboost"],
  "python": ["catboost"], 
  "pharo": ["catboost"]
}
```

### GET /languages
Returns supported programming languages:

```json
{
  "languages": ["java", "python", "pharo"]
}
```

### POST /predict
Main prediction endpoint:

**Request Body:**
```json
{
  "texts": ["This method calculates fibonacci"],
  "class_names": ["MathUtils"],
  "language": "java",
  "model_type": "catboost"
}
```

**Response:**
```json
{
  "status-code": 200,
  "message": "Prediction successful",
  "data": {
    "model_used": "catboost",
    "language": "java",
    "results": [
      {
        "text": "This method calculates fibonacci",
        "class_name": "MathUtils", 
        "labels": ["summary"]
      }
    ]
  }
}
```

### Response Standardization
All endpoints return consistent JSON structure:
```json
{
  "timestamp": "ISO 8601 timestamp",
  "method": "HTTP method",
  "url": "Request URL", 
  "status-code": "HTTP status",
  "message": "Status message",
  "data": "Response payload"
}
```

### Error Handling
- **ValueError**: Client errors (400)
- **Exception**: Server errors (500)

## Monitoring Integration

### Prometheus Metrics
```python
from nygaardcodecommentclassification.api.monitoring import instrumentator

instrumentator.instrument(app).expose(app, include_in_schema=False)
```

### Health Endpoints
- `/health`: Basic health check
- `/metrics`: Prometheus metrics
- `/monitoring/endpoints`: Custom monitoring endpoints

## Testing

Comprehensive API testing with pytest:

- Unit tests for controllers
- Integration tests for endpoints
- Load testing with Locust
- Health check validation