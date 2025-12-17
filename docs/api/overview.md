# API Reference

This page provides detailed documentation for the Nygaard Code Comment Classification API.

## Swagger Documentation

FastAPI automatically generates interactive Swagger UI documentation:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **OpenAPI JSON**: http://localhost:8000/openapi.json

## Authentication

No authentication required for current deployment.

## Response Format

All API responses follow a consistent structure:

```json
{
  "timestamp": "2025-12-17T17:42:00.000Z",
  "method": "POST",
  "url": "http://localhost:8000/predict",
  "status-code": 200,
  "message": "Prediction successful",
  "data": { ... }
}
```

## Endpoints

### GET /models

Retrieve available models for each supported language.

**Response:**
```json
{
  "status-code": 200,
  "message": "Available models retrieved",
  "data": {
    "java": ["catboost"],
    "python": ["catboost"],
    "pharo": ["catboost"]
  }
}
```

### GET /languages

Retrieve the list of supported programming languages.

**Response:**
```json
{
  "status-code": 200,
  "message": "Supported languages retrieved",
  "data": {
    "languages": ["java", "python", "pharo"]
  }
}
```

### POST /predict

Classify code comments using multi-label classification.

**Request Body:**
```json
{
  "texts": ["string"],
  "class_names": ["string"],
  "language": "java",
  "model_type": "catboost"
}
```

**Parameters:**
- `texts` (array of strings): Code comment texts to classify
- `class_names` (array of strings): Corresponding class/method names
- `language` (string): Programming language ("java", "python", "pharo")
- `model_type` (string): Model to use ("catboost")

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

**Error Responses:**

**400 Bad Request:**
```json
{
  "status-code": 400,
  "message": "Unsupported language: xyz",
  "data": null
}
```

**500 Internal Server Error:**
```json
{
  "status-code": 500,
  "message": "Internal Server Error: Model loading failed",
  "data": null
}
```

## Language Categories

### Java
- `summary`: Summary of functionality
- `Ownership`: Author or ownership information
- `Expand`: Expanded description
- `usage`: Usage instructions
- `Pointer`: References to other code
- `deprecation`: Deprecation notices
- `rational`: Rationale or design decisions

### Python
- `Usage`: Usage examples
- `Parameters`: Parameter descriptions
- `DevelopmentNotes`: Development-related notes
- `Expand`: Additional information
- `Summary`: Brief summaries

### Pharo
- `Keyimplementationpoints`: Key implementation details
- `Example`: Usage examples
- `Responsibilities`: Component responsibilities
- `Intent`: Design intent
- `Keymessages`: Important messages
- `Collaborators`: Related components

## Monitoring Endpoints

### GET /health

Basic health check endpoint.

**Response:**
```json
{
  "status-code": 200,
  "message": "Service is healthy",
  "data": {
    "status": "ok",
    "timestamp": "2025-12-17T17:42:00.000Z"
  }
}
```

### GET /metrics

Prometheus metrics endpoint.

### GET /monitoring/endpoints

Custom monitoring information.

## Examples

### Python Example
```python
import requests

url = "http://localhost:8000/predict"
data = {
    "texts": ["This function parses JSON data"],
    "class_names": ["JsonParser"],
    "language": "python",
    "model_type": "catboost"
}

response = requests.post(url, json=data)
result = response.json()
print(result["data"]["results"][0]["labels"])
```

### cURL Example
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "texts": ["Calculate the sum of two numbers"],
    "class_names": ["Calculator"],
    "language": "java",
    "model_type": "catboost"
  }'
```

## Error Handling

The API provides detailed error messages for troubleshooting:

- **Invalid language**: Check supported languages via `/languages`
- **Model not found**: Verify model availability via `/models`
- **Empty input**: Provide at least one text to classify
- **Server errors**: Check server logs for detailed error information

## OpenAPI Schema

The API follows the OpenAPI 3.0 standard. You can get the complete JSON schema from:

```
GET /openapi.json
```