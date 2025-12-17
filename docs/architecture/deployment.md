# Deployment Architecture

This page describes the deployment infrastructure and containerization strategy.

## Docker Architecture

The system uses multi-container deployment with Docker Compose:

### Services
- **backend**: FastAPI prediction service
- **frontend**: Streamlit web interface  
- **prometheus**: Metrics collection
- **grafana**: Dashboard visualization
- **locust**: Load testing (optional)

## Dockerfiles

### Backend Dockerfile
```dockerfile
FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY pyproject.toml .
RUN pip install --no-cache-dir -e .

# Copy source code
COPY nygaardcodecommentclassification/ nygaardcodecommentclassification/

EXPOSE 8000

CMD ["uvicorn", "nygaardcodecommentclassification.api.API:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Frontend Dockerfile
```dockerfile
FROM python:3.9-slim

WORKDIR /app

COPY requirements-frontend.txt .
RUN pip install --no-cache-dir -r requirements-frontend.txt

COPY nygaardcodecommentclassification/api/frontend.py .

EXPOSE 8501

CMD ["streamlit", "run", "frontend.py", "--server.address", "0.0.0.0"]
```

## Docker Compose Configuration

```yaml
version: '3.8'

services:
  backend:
    build:
      context: .
      dockerfile: Dockerfile.backend
    ports:
      - "8000:8000"
    volumes:
      - ./models:/app/models:ro
    environment:
      - CUDA_VISIBLE_DEVICES=""
      
  frontend:
    build:
      context: .
      dockerfile: Dockerfile.frontend
    ports:
      - "8501:8501"
    depends_on:
      - backend
    environment:
      - BACKEND_URL=http://backend:8000
      
  prometheus:
    image: prom/prometheus
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml:ro
      
  grafana:
    image: grafana/grafana
    ports:
      - "3000:3000"
    volumes:
      - ./Grafana/datasources:/etc/grafana/provisioning/datasources:ro
      - ./Grafana/dashboards:/etc/grafana/provisioning/dashboards:ro
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin
```

## Monitoring Stack

### Prometheus Configuration
```yaml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'nygaard-backend'
    static_configs:
      - targets: ['backend:8000']
    metrics_path: '/metrics'
```

### Grafana Dashboards
- **System Metrics**: CPU, memory, request rates
- **Model Performance**: Prediction latency, error rates
- **Data Drift**: Input distribution monitoring

## CI/CD Pipeline

### GitHub Actions
```yaml
name: CI/CD

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.9'
      - name: Install dependencies
        run: |
          pip install -e .
          pip install pytest
      - name: Run tests
        run: pytest
      
  build-and-push:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - name: Build and push Docker images
        run: |
          docker build -f Dockerfile.backend -t nygaard-backend .
          docker build -f Dockerfile.frontend -t nygaard-frontend .
          # Push to registry
```

## Cloud Deployment

### Hugging Face Spaces
- **Backend**: Deployed as API space
- **Frontend**: Deployed as web app space
- **Zero-config**: Automatic scaling and SSL

### Local Development
```bash
# Start all services
docker-compose up -d

# View logs
docker-compose logs -f backend

# Stop services
docker-compose down
```

## Environment Management

### Production Environment Variables
```bash
# Backend
BACKEND_URL=https://api.example.com
MODEL_CACHE_SIZE=4

# Frontend  
API_BASE_URL=https://api.example.com

# Monitoring
PROMETHEUS_URL=https://prometheus.example.com
GRAFANA_URL=https://grafana.example.com
```

### GPU Support
```bash
# Enable GPU in docker-compose
backend:
  deploy:
    resources:
      reservations:
        devices:
          - driver: nvidia
            count: 1
            capabilities: [gpu]
```

## Scaling Considerations

### Horizontal Scaling
- **Backend**: Multiple replicas behind load balancer
- **Database**: External PostgreSQL for model metadata
- **Caching**: Redis for model cache distribution

### Performance Optimization
- **Model Quantization**: Reduce model size for deployment
- **Batch Inference**: Process multiple requests together
- **CDN**: Static assets served via CDN

## Security

### Container Security
- **Non-root user**: Run containers as non-privileged user
- **Minimal base images**: Use slim/distroless images
- **Vulnerability scanning**: Regular security scans

### API Security
- **Rate limiting**: Prevent abuse
- **Input validation**: Sanitize all inputs
- **HTTPS only**: Enforce encrypted connections

## Backup and Recovery

### Model Artifacts
- **Versioned storage**: Models stored with DVC
- **Backup**: Regular backups to cloud storage
- **Rollback**: Quick rollback to previous versions

### Monitoring Data
- **Metrics retention**: Configure Prometheus storage
- **Log aggregation**: Centralized logging with ELK stack