"""API module for Nygaard Code Comment Classification.

This module provides the REST API endpoints and web interface for the
code comment classification system. It includes FastAPI application setup,
Streamlit frontend, API controllers, monitoring endpoints, and data models.

The API supports:
- Model inference for code comment classification
- Batch processing of code comments
- Real-time monitoring and metrics
- Interactive web interface for testing

Typical usage example:
    from nygaardcodecommentclassification.api import API
    app = API.create_app()
"""
