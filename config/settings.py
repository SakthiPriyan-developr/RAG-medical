"""
Configuration settings for the Medical RAG System
"""
import os
from typing import Dict, List
from pathlib import Path

# Base Configuration
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
VECTOR_DB_DIR = BASE_DIR / "vector_db"
LOGS_DIR = BASE_DIR / "logs"

# Create directories if they don't exist
for dir_path in [DATA_DIR, VECTOR_DB_DIR, LOGS_DIR]:
    dir_path.mkdir(exist_ok=True)

# Ollama Configuration
OLLAMA_CONFIG = {
    "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    "embedding_model": "nomic-embed-text",
    "chat_models": [
        "llama3.2:latest",
        "mistral:7b", 
        "medalpaca:7b",
        "llama3.1:latest"
    ],
    "default_chat_model": "llama3.2:latest",
    "timeout": 300
}

# Qdrant Configuration
QDRANT_CONFIG = {
    "host": os.getenv("QDRANT_HOST", "localhost"),
    "port": int(os.getenv("QDRANT_PORT", "6333")),
    "collection_name": "medical_documents",
    "vector_size": 768,  # nomic-embed-text dimension
    "distance": "cosine",
    "timeout": 30,
    "prefer_grpc": False,
    "api_key": None,  # For Qdrant Cloud
    "prefix": None,   # For API key authentication
}

# PDF Processing Configuration
PDF_CONFIG = {
    "max_file_size_mb": 100,
    "supported_formats": [".pdf"],
    "chunk_size": 1000,
    "chunk_overlap": 200,
    "extract_images": True,
    "extract_tables": True,
    "ocr_confidence_threshold": 0.7
}

# OCR Configuration
OCR_CONFIG = {
    "use_angle_cls": True,
    "lang": "en",
    "confidence_threshold": 0.7,
    "enable_mkldnn": True,  # CPU optimization
    "cpu_threads": 4
}

# Medical Domain Configuration
MEDICAL_CONFIG = {
    "medical_abbreviations": {
        "BP": "blood pressure",
        "HR": "heart rate",
        "RR": "respiratory rate", 
        "O2": "oxygen",
        "Dx": "diagnosis",
        "Rx": "prescription",
        "Hx": "history",
        "PE": "physical examination",
        "CC": "chief complaint",
        "HPI": "history of present illness",
        "PMH": "past medical history",
        "PSH": "past surgical history",
        "FH": "family history",
        "SH": "social history",
        "ROS": "review of systems",
        "A&P": "assessment and plan"
    },
    "medical_stop_words": [
        "patient", "year", "old", "male", "female", "reports", "states",
        "denies", "admits", "complains", "presents", "appears", "seems"
    ],
    "preserve_medical_entities": True,
    "expand_abbreviations": True
}

# Retrieval Configuration
RETRIEVAL_CONFIG = {
    "top_k": 5,
    "similarity_threshold": 0.7,
    "max_context_length": 4000,
    "enable_reranking": True,
    "cross_document_search": True
}

# Chat Configuration  
CHAT_CONFIG = {
    "max_conversation_length": 10,
    "system_prompt": """You are a helpful medical AI assistant. You have access to medical documents and can provide information based on the retrieved context. Always cite your sources and indicate when information comes from the provided documents. Be precise with medical terminology and acknowledge when you need more information.""",
    "temperature": 0.3,
    "max_tokens": 2000,
    "stream_response": True
}

# Logging Configuration
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} | {message}",
    "rotation": "10 MB",
    "retention": "30 days",
    "log_file": str(LOGS_DIR / "medical_rag.log")
}

# Performance Configuration
PERFORMANCE_CONFIG = {
    "batch_size": 32,
    "max_workers": 4,
    "cache_embeddings": True,
    "lazy_loading": True,
    "memory_limit_mb": 2048
}

# Security Configuration
SECURITY_CONFIG = {
    "anonymize_patients": False,  # Set to True for production
    "allowed_file_types": [".pdf"],
    "max_upload_size": 100 * 1024 * 1024,  # 100MB
    "sanitize_filenames": True
}

def get_config() -> Dict:
    """Get complete configuration dictionary"""
    return {
        "ollama": OLLAMA_CONFIG,
        "qdrant": QDRANT_CONFIG,
        "pdf": PDF_CONFIG,
        "ocr": OCR_CONFIG,
        "medical": MEDICAL_CONFIG,
        "retrieval": RETRIEVAL_CONFIG,
        "chat": CHAT_CONFIG,
        "logging": LOGGING_CONFIG,
        "performance": PERFORMANCE_CONFIG,
        "security": SECURITY_CONFIG
    }

def validate_ollama_models() -> List[str]:
    """Validate that required Ollama models are available"""
    try:
        import ollama
        available_models = [model.model for model in ollama.list().models]
        
        required_models = [OLLAMA_CONFIG["embedding_model"]] + OLLAMA_CONFIG["chat_models"]
        missing_models = []
        
        for required in required_models:
            # Check for exact match or partial match (e.g., llama3.2:latest matches llama3.2)
            if not any(required in available or available.startswith(required.split(':')[0]) for available in available_models):
                missing_models.append(required)
        
        return missing_models
    except Exception as e:
        print(f"Warning: Could not validate Ollama models: {e}")
        return []
