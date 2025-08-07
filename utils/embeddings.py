"""
Embedding generation utilities using Ollama
"""
import os
import logging
from typing import List, Dict, Any, Optional, Tuple
import time
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False
    logging.warning("Ollama not available. Embedding generation will be limited.")

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logging.warning("sentence-transformers not available. Fallback embeddings disabled.")

import numpy as np
from config.settings import OLLAMA_CONFIG, PERFORMANCE_CONFIG

logger = logging.getLogger(__name__)

class EmbeddingGenerator:
    """Generate embeddings for medical documents using Ollama or fallback methods"""
    
    def __init__(self):
        self.ollama_config = OLLAMA_CONFIG
        self.performance_config = PERFORMANCE_CONFIG
        self.embedding_model = self.ollama_config["embedding_model"]
        self.fallback_model = None
        self._embedding_cache = {}
        
        # Configure Ollama client with Docker support
        self._setup_ollama_client()
        self._initialize_models()
    
    def _setup_ollama_client(self):
        """Setup Ollama client with environment variable support"""
        self.ollama_host = os.getenv("OLLAMA_HOST", "localhost")
        self.ollama_port = os.getenv("OLLAMA_PORT", "11434")
        
        # Set Ollama host for the module
        if self.ollama_host != "localhost":
            ollama_url = f"http://{self.ollama_host}:{self.ollama_port}"
            os.environ["OLLAMA_HOST"] = ollama_url
            logger.info(f"Configured Ollama client for Docker host: {ollama_url}")
    
    def _initialize_models(self):
        """Initialize embedding models"""
        
        # Test Ollama connection
        if OLLAMA_AVAILABLE:
            try:
                # Test connection and model availability
                models = ollama.list()
                available_models = [model.model for model in models.models]
                
                if any(self.embedding_model in model for model in available_models):
                    logger.info(f"Ollama embedding model '{self.embedding_model}' is available")
                else:
                    logger.warning(f"Ollama embedding model '{self.embedding_model}' not found. Available models: {available_models}")
                    
            except Exception as e:
                logger.error(f"Failed to connect to Ollama: {e}")
                # Don't modify global variable, use instance variable instead
                self.ollama_available = False
        else:
            self.ollama_available = False
        
        # Initialize fallback model
        if SENTENCE_TRANSFORMERS_AVAILABLE and not getattr(self, 'ollama_available', OLLAMA_AVAILABLE):
            try:
                self.fallback_model = SentenceTransformer('all-MiniLM-L6-v2')
                logger.info("Initialized sentence-transformers fallback model")
            except Exception as e:
                logger.error(f"Failed to initialize fallback model: {e}")
    
    def generate_embeddings(self, texts: List[str], batch_size: Optional[int] = None) -> List[List[float]]:
        """
        Generate embeddings for a list of texts
        
        Args:
            texts: List of text strings to embed
            batch_size: Batch size for processing
            
        Returns:
            List of embedding vectors
        """
        batch_size = batch_size or self.performance_config["batch_size"]
        
        if not texts:
            return []
        
        logger.info(f"Generating embeddings for {len(texts)} texts using batch size {batch_size}")
        
        embeddings = []
        
        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            if getattr(self, 'ollama_available', OLLAMA_AVAILABLE):
                batch_embeddings = self._generate_ollama_embeddings(batch)
            elif self.fallback_model:
                batch_embeddings = self._generate_fallback_embeddings(batch)
            else:
                logger.error("No embedding model available")
                batch_embeddings = [[0.0] * 384 for _ in batch]  # Return zero embeddings
            
            embeddings.extend(batch_embeddings)
            
            logger.debug(f"Processed batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}")
        
        logger.info(f"Generated {len(embeddings)} embeddings")
        return embeddings
    
    def _generate_ollama_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using Ollama"""
        embeddings = []
        
        for text in texts:
            try:
                # Check cache first
                if self.performance_config["cache_embeddings"]:
                    cached_embedding = self._get_cached_embedding(text)
                    if cached_embedding is not None:
                        embeddings.append(cached_embedding)
                        continue
                
                # Generate embedding
                response = ollama.embeddings(
                    model=self.embedding_model,
                    prompt=text
                )
                
                embedding = response["embedding"]
                embeddings.append(embedding)
                
                # Cache the result
                if self.performance_config["cache_embeddings"]:
                    self._cache_embedding(text, embedding)
                
            except Exception as e:
                logger.error(f"Error generating Ollama embedding: {e}")
                # Return zero embedding as fallback (correct dimension for nomic-embed-text)
                embeddings.append([0.0] * 384)
        
        return embeddings
    
    def _generate_fallback_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using sentence-transformers fallback"""
        try:
            embeddings = self.fallback_model.encode(texts, convert_to_numpy=True)
            return embeddings.tolist()
        except Exception as e:
            logger.error(f"Error generating fallback embeddings: {e}")
            return [[0.0] * 384 for _ in texts]  # Return zero embeddings
    
    def generate_embeddings_parallel(self, texts: List[str], max_workers: Optional[int] = None) -> List[List[float]]:
        """
        Generate embeddings in parallel for better performance
        
        Args:
            texts: List of text strings to embed
            max_workers: Maximum number of worker threads
            
        Returns:
            List of embedding vectors
        """
        max_workers = max_workers or self.performance_config["max_workers"]
        
        if len(texts) < max_workers * 2:  # Not worth parallelizing small batches
            return self.generate_embeddings(texts)
        
        logger.info(f"Generating embeddings in parallel with {max_workers} workers")
        
        # Split texts into chunks
        chunk_size = len(texts) // max_workers
        chunks = [texts[i:i + chunk_size] for i in range(0, len(texts), chunk_size)]
        
        embeddings = [None] * len(texts)
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit tasks
            future_to_chunk = {}
            start_idx = 0
            
            for chunk in chunks:
                if chunk:  # Only submit non-empty chunks
                    future = executor.submit(self.generate_embeddings, chunk)
                    future_to_chunk[future] = (start_idx, chunk)
                    start_idx += len(chunk)
            
            # Collect results
            for future in as_completed(future_to_chunk):
                start_idx, chunk = future_to_chunk[future]
                try:
                    chunk_embeddings = future.result()
                    for i, embedding in enumerate(chunk_embeddings):
                        embeddings[start_idx + i] = embedding
                except Exception as e:
                    logger.error(f"Error in parallel embedding generation: {e}")
                    # Fill with zero embeddings
                    for i in range(len(chunk)):
                        embeddings[start_idx + i] = [0.0] * 384
        
        return [emb for emb in embeddings if emb is not None]
    
    def generate_query_embedding(self, query: str) -> List[float]:
        """
        Generate embedding for a single query string
        
        Args:
            query: Query text
            
        Returns:
            Embedding vector
        """
        embeddings = self.generate_embeddings([query])
        return embeddings[0] if embeddings else [0.0] * 384
    
    def _get_cached_embedding(self, text: str) -> Optional[List[float]]:
        """Get cached embedding for text"""
        text_hash = hash(text)
        return self._embedding_cache.get(text_hash)
    
    def _cache_embedding(self, text: str, embedding: List[float]):
        """Cache embedding for text"""
        text_hash = hash(text)
        
        # Limit cache size to prevent memory issues
        if len(self._embedding_cache) > 1000:
            # Remove oldest entries (simple FIFO)
            oldest_keys = list(self._embedding_cache.keys())[:100]
            for key in oldest_keys:
                del self._embedding_cache[key]
        
        self._embedding_cache[text_hash] = embedding
    
    def preprocess_text_for_embedding(self, text: str) -> str:
        """
        Preprocess text for better embedding generation
        
        Args:
            text: Raw text
            
        Returns:
            Preprocessed text
        """
        # Remove excessive whitespace
        import re
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Limit length to prevent token limit issues
        max_length = 8000  # Conservative limit
        if len(text) > max_length:
            text = text[:max_length]
            logger.warning(f"Text truncated to {max_length} characters for embedding")
        
        # Medical-specific preprocessing
        text = self._preprocess_medical_text(text)
        
        return text
    
    def _preprocess_medical_text(self, text: str) -> str:
        """Medical domain-specific text preprocessing"""
        
        # Normalize medical abbreviations for consistent embeddings
        from config.settings import MEDICAL_CONFIG
        
        medical_abbrevs = MEDICAL_CONFIG["medical_abbreviations"]
        
        # Expand abbreviations for better semantic understanding
        for abbrev, expansion in medical_abbrevs.items():
            import re
            pattern = r'\b' + re.escape(abbrev) + r'\b'
            text = re.sub(pattern, f"{abbrev} ({expansion})", text, flags=re.IGNORECASE)
        
        # Normalize medical units
        text = re.sub(r'\bmg/dl\b', 'milligrams per deciliter', text, flags=re.IGNORECASE)
        text = re.sub(r'\bmmHg\b', 'millimeters of mercury', text, flags=re.IGNORECASE)
        text = re.sub(r'\bbpm\b', 'beats per minute', text, flags=re.IGNORECASE)
        
        return text
    
    def calculate_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """
        Calculate cosine similarity between two embeddings
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score
        """
        try:
            # Convert to numpy arrays
            vec1 = np.array(embedding1)
            vec2 = np.array(embedding2)
            
            # Calculate cosine similarity
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = dot_product / (norm1 * norm2)
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Error calculating similarity: {e}")
            return 0.0
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current embedding model"""
        info = {
            "primary_model": self.embedding_model,
            "ollama_available": OLLAMA_AVAILABLE,
            "fallback_available": self.fallback_model is not None,
            "cache_size": len(self._embedding_cache),
            "performance_config": self.performance_config
        }
        
        if OLLAMA_AVAILABLE:
            try:
                models = ollama.list()
                info["available_ollama_models"] = [model["name"] for model in models["models"]]
            except:
                info["ollama_connection_error"] = True
        
        return info
    
    def clear_cache(self):
        """Clear the embedding cache"""
        self._embedding_cache.clear()
        logger.info("Embedding cache cleared")
    
    def validate_embeddings(self, embeddings: List[List[float]]) -> Dict[str, Any]:
        """
        Validate generated embeddings
        
        Args:
            embeddings: List of embedding vectors
            
        Returns:
            Validation report
        """
        if not embeddings:
            return {"valid": False, "error": "No embeddings provided"}
        
        try:
            # Check dimensions consistency
            dimensions = [len(emb) for emb in embeddings]
            unique_dims = set(dimensions)
            
            if len(unique_dims) > 1:
                return {
                    "valid": False,
                    "error": f"Inconsistent dimensions: {unique_dims}"
                }
            
            # Check for zero/invalid embeddings
            zero_embeddings = 0
            invalid_embeddings = 0
            
            for emb in embeddings:
                if all(val == 0.0 for val in emb):
                    zero_embeddings += 1
                if any(not isinstance(val, (int, float)) or np.isnan(val) or np.isinf(val) for val in emb):
                    invalid_embeddings += 1
            
            return {
                "valid": True,
                "dimension": dimensions[0],
                "count": len(embeddings),
                "zero_embeddings": zero_embeddings,
                "invalid_embeddings": invalid_embeddings,
                "quality_score": 1.0 - (zero_embeddings + invalid_embeddings) / len(embeddings)
            }
            
        except Exception as e:
            return {
                "valid": False,
                "error": f"Validation error: {e}"
            }

@lru_cache(maxsize=128)
def get_embedding_generator() -> EmbeddingGenerator:
    """Get a cached instance of EmbeddingGenerator"""
    return EmbeddingGenerator()
