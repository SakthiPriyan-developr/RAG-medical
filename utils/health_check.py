"""
Health check utilities for Medical RAG System
"""
import json
from datetime import datetime
from typing import Dict, Any

def get_system_health() -> Dict[str, Any]:
    """Get comprehensive system health status"""
    health_status = {
        "timestamp": datetime.now().isoformat(),
        "status": "healthy",
        "services": {},
        "dependencies": {}
    }
    
    # Check Qdrant connection
    try:
        from qdrant_client import QdrantClient
        from config.settings import get_config
        
        config = get_config()
        qdrant_config = config["qdrant"]
        
        client = QdrantClient(
            host=qdrant_config["host"],
            port=qdrant_config["port"],
            timeout=5
        )
        
        # Test basic connectivity
        collections = client.get_collections()
        health_status["services"]["qdrant"] = {
            "status": "healthy",
            "collections_count": len(collections.collections)
        }
        
    except Exception as e:
        health_status["services"]["qdrant"] = {
            "status": "unhealthy",
            "error": str(e)
        }
        health_status["status"] = "degraded"
    
    # Check Ollama connection
    try:
        import ollama
        from config.settings import get_config
        
        config = get_config()
        ollama_config = config["ollama"]
        
        # Test Ollama connectivity
        client = ollama.Client(host=ollama_config["base_url"])
        models = client.list()
        
        health_status["services"]["ollama"] = {
            "status": "healthy",
            "models_count": len(models["models"]) if models else 0,
            "base_url": ollama_config["base_url"]
        }
        
    except Exception as e:
        health_status["services"]["ollama"] = {
            "status": "unhealthy",
            "error": str(e)
        }
        health_status["status"] = "degraded"
    
    # Check dependencies
    try:
        import streamlit
        health_status["dependencies"]["streamlit"] = {
            "status": "available",
            "version": streamlit.__version__
        }
    except Exception as e:
        health_status["dependencies"]["streamlit"] = {
            "status": "unavailable",
            "error": str(e)
        }
    
    try:
        import qdrant_client
        health_status["dependencies"]["qdrant_client"] = {
            "status": "available",
            "version": qdrant_client.__version__
        }
    except Exception as e:
        health_status["dependencies"]["qdrant_client"] = {
            "status": "unavailable",
            "error": str(e)
        }
    
    return health_status

def health_check_endpoint():
    """Simple health check endpoint for containers"""
    try:
        health = get_system_health()
        if health["status"] in ["healthy", "degraded"]:
            return {"status": "ok", "timestamp": health["timestamp"]}
        else:
            return {"status": "error", "timestamp": health["timestamp"]}, 503
    except Exception as e:
        return {"status": "error", "error": str(e)}, 503
