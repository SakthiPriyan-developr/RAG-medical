"""
Qdrant Vector Store Implementation for Medical RAG System
High-performance, production-ready vector database
"""
import os
import uuid
from typing import List, Dict, Any, Optional, Tuple
import json
from pathlib import Path

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import VectorParams, Distance, PointStruct, Filter, FieldCondition, MatchValue
    from qdrant_client.http import models
    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False

from loguru import logger
from .visual_content import VisualContentExtractor

class QdrantVectorStore:
    """Production-grade vector store using Qdrant for medical documents"""
    
    def __init__(self, 
                 collection_name: str = "medical_documents",
                 embedding_model: str = "nomic-embed-text",
                 qdrant_path: str = "./data/qdrant_db",
                 qdrant_url: Optional[str] = None):
        
        if not QDRANT_AVAILABLE:
            raise ImportError("qdrant-client not available. Install with: pip install qdrant-client")
        
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model
        
        # Initialize Qdrant client - support both local and server modes
        if qdrant_url or os.getenv("QDRANT_URL"):
            # Server mode (Docker/remote)
            server_url = qdrant_url or os.getenv("QDRANT_URL", "http://localhost:6333")
            self.client = QdrantClient(url=server_url)
            self.mode = "server"
            logger.info(f"Using Qdrant server at {server_url}")
        elif os.getenv("DOCKER_ENV") == "true":
            # Docker all-in-one mode - connect to embedded Qdrant
            self.client = QdrantClient(url="http://localhost:6333")
            self.mode = "docker"
            logger.info("Using embedded Qdrant server in Docker")
        else:
            # Local file mode
            self.qdrant_path = Path(qdrant_path)
            self.qdrant_path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(self.qdrant_path))
            self.mode = "local"
            logger.info(f"Using local Qdrant at {self.qdrant_path}")
        
        # Initialize embedding model
        self._init_embedding_model()
        
        # Initialize collection
        self._init_collection()
        
        # Initialize visual content extractor
        self.visual_extractor = VisualContentExtractor()
        
        logger.info(f"Initialized QdrantVectorStore with collection '{collection_name}' in {self.mode} mode")
    
    def _init_embedding_model(self):
        """Initialize the embedding model with fallback options"""
        self.embedding_model = None
        self.embedding_dim = 384  # Default for nomic-embed-text (correct dimension)
        
        # Configure Ollama client with Docker support
        self._setup_ollama_client()
        
        # Try Ollama first for nomic-embed-text (best quality for medical)
        if self.embedding_model_name == "nomic-embed-text" and OLLAMA_AVAILABLE:
            try:
                # Test Ollama connection
                test_embedding = ollama.embeddings(model="nomic-embed-text", prompt="test")
                self.embedding_dim = len(test_embedding['embedding'])
                self.embedding_type = "ollama"
                logger.info(f"Using Ollama embeddings: nomic-embed-text (dimension: {self.embedding_dim})")
                return
            except Exception as e:
                logger.warning(f"Failed to connect to Ollama: {e}")
        
        # Try Sentence Transformers (for all-MiniLM models or as fallback)
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                # Use fallback model for sentence transformers
                fallback_model = os.getenv("FALLBACK_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
                self.embedding_model = SentenceTransformer(fallback_model)
                self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
                self.embedding_type = "sentence_transformers"
                logger.info(f"Using Sentence Transformers model: {fallback_model}")
                return
            except Exception as e:
                logger.warning(f"Failed to load Sentence Transformers: {e}")
        
        raise RuntimeError("No embedding model available. Install sentence-transformers or ensure Ollama is running.")
    
    def _setup_ollama_client(self):
        """Setup Ollama client with environment variable support"""
        ollama_host = os.getenv("OLLAMA_HOST", "localhost")
        ollama_port = os.getenv("OLLAMA_PORT", "11434")
        
        # Set Ollama host for the module (only if it's not already a full URL)
        if ollama_host != "localhost" and not ollama_host.startswith("http"):
            ollama_url = f"http://{ollama_host}:{ollama_port}"
            os.environ["OLLAMA_HOST"] = ollama_url
            logger.info(f"Configured Ollama client for Docker host: {ollama_url}")
        elif ollama_host.startswith("http"):
            # Already a full URL, use as is
            os.environ["OLLAMA_HOST"] = ollama_host
            logger.info(f"Using existing Ollama URL: {ollama_host}")
        else:
            # Local host, use default
            ollama_url = f"http://{ollama_host}:{ollama_port}"
            logger.info(f"Using local Ollama host: {ollama_url}")
    
    
    def close(self):
        """Properly close the Qdrant client connection"""
        try:
            if hasattr(self, 'client') and self.client:
                # Close any open connections
                self.client.close()
                self.client = None
                logger.info("Qdrant client connection closed")
        except Exception as e:
            logger.warning(f"Error closing Qdrant client: {e}")
    
    def __del__(self):
        """Destructor to ensure cleanup"""
        try:
            self.close()
        except:
            pass
    
    def _init_collection(self):
        """Initialize or create the Qdrant collection"""
        try:
            # Check if collection exists
            collections = self.client.get_collections().collections
            collection_exists = any(c.name == self.collection_name for c in collections)
            
            if not collection_exists:
                # Create collection with vector configuration
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.embedding_dim,
                        distance=Distance.COSINE
                    )
                )
                logger.info(f"Created new collection: {self.collection_name}")
            else:
                logger.info(f"Using existing collection: {self.collection_name}")
                
        except Exception as e:
            logger.error(f"Failed to initialize collection: {e}")
            raise
    
    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for texts"""
        try:
            if self.embedding_type == "sentence_transformers":
                embeddings = self.embedding_model.encode(texts, convert_to_tensor=False)
                return embeddings.tolist()
            
            elif self.embedding_type == "ollama":
                embeddings = []
                for text in texts:
                    response = ollama.embeddings(model="nomic-embed-text", prompt=text)
                    embeddings.append(response['embedding'])
                return embeddings
            
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise
    
    def add_documents(self, texts: List[str], metadatas: List[Dict[str, Any]]) -> List[str]:
        """Add documents to the vector store"""
        try:
            # Generate embeddings
            embeddings = self.get_embeddings(texts)
            
            # Create points for Qdrant
            points = []
            doc_ids = []
            
            for i, (text, metadata, embedding) in enumerate(zip(texts, metadatas, embeddings)):
                doc_id = str(uuid.uuid4())
                doc_ids.append(doc_id)
                
                # Prepare payload with metadata
                payload = {
                    "text": text,
                    "source_file": metadata.get("source_file", ""),
                    "page_number": metadata.get("page_number", 0),
                    "chunk_id": metadata.get("chunk_id", i),
                    "file_type": metadata.get("file_type", "pdf"),
                    **metadata  # Include all additional metadata
                }
                
                point = PointStruct(
                    id=doc_id,
                    vector=embedding,
                    payload=payload
                )
                points.append(point)
            
            # Insert points into Qdrant
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            
            logger.info(f"Added {len(points)} documents to Qdrant")
            return doc_ids
            
        except Exception as e:
            logger.error(f"Error adding documents: {e}")
            raise
    
    def search(self, query: str, top_k: int = 5, filter_dict: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """Search for similar documents"""
        try:
            # Generate query embedding
            query_embedding = self.get_embeddings([query])[0]
            
            # Prepare filter if provided
            query_filter = None
            if filter_dict:
                conditions = []
                for key, value in filter_dict.items():
                    conditions.append(
                        FieldCondition(
                            key=key,
                            match=MatchValue(value=value)
                        )
                    )
                query_filter = Filter(must=conditions)
            
            # Search in Qdrant
            search_results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True
            )
            
            # Format results
            results = []
            for result in search_results:
                doc = {
                    "id": result.id,
                    "text": result.payload.get("text", ""),
                    "source_file": result.payload.get("source_file", ""),
                    "page_number": result.payload.get("page_number", 0),
                    "chunk_id": result.payload.get("chunk_id", ""),
                    "similarity": float(result.score),
                    "page_range": [result.payload.get("page_number", 0)]  # For compatibility
                }
                results.append(doc)
            
            logger.info(f"Found {len(results)} results for query")
            return results
            
        except Exception as e:
            logger.error(f"Error searching documents: {e}")
            return []
    
    def search_cross_document(self, query: str, top_k: int = 10) -> Dict[str, Any]:
        """Advanced cross-document search with analysis"""
        try:
            # Get more results for cross-document analysis
            all_results = self.search(query, top_k=top_k * 2)
            
            # Group by source file
            documents_by_source = {}
            for result in all_results:
                source = result["source_file"]
                if source not in documents_by_source:
                    documents_by_source[source] = []
                documents_by_source[source].append(result)
            
            # Select best results per document
            final_results = []
            for source, docs in documents_by_source.items():
                # Take top results from each document
                docs_sorted = sorted(docs, key=lambda x: x["similarity"], reverse=True)
                final_results.extend(docs_sorted[:max(1, top_k // len(documents_by_source))])
            
            # Sort final results by similarity
            final_results = sorted(final_results, key=lambda x: x["similarity"], reverse=True)[:top_k]
            
            # Document connections analysis
            document_connections = []
            sources = list(documents_by_source.keys())
            for i in range(len(sources)):
                for j in range(i + 1, len(sources)):
                    connection = {
                        "doc1": sources[i],
                        "doc2": sources[j],
                        "common_entities": [],  # Could be enhanced with NER
                        "connection_strength": len(documents_by_source[sources[i]]) * len(documents_by_source[sources[j]]) / 10
                    }
                    document_connections.append(connection)
            
            return {
                "results": final_results,
                "cross_document_analysis": {
                    "document_connections": document_connections[:5]  # Top 5 connections
                }
            }
            
        except Exception as e:
            logger.error(f"Error in cross-document search: {e}")
            return {"results": self.search(query, top_k), "cross_document_analysis": {}}
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection"""
        try:
            info = self.client.get_collection(self.collection_name)
            
            # Get unique source files
            scroll_result = self.client.scroll(
                collection_name=self.collection_name,
                limit=1000,  # Adjust if you have more documents
                with_payload=["source_file"]
            )
            
            source_files = set()
            for point in scroll_result[0]:
                if point.payload and "source_file" in point.payload:
                    source_files.add(point.payload["source_file"])
            
            return {
                "document_count": info.points_count,
                "unique_files": len(source_files),
                "source_files": list(source_files),
                "vector_size": info.config.params.vectors.size,
                "distance_metric": info.config.params.vectors.distance.value
            }
            
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {"document_count": 0, "unique_files": 0, "source_files": []}
    
    def delete_collection(self):
        """Delete the entire collection"""
        try:
            self.client.delete_collection(self.collection_name)
            logger.info(f"Deleted collection: {self.collection_name}")
        except Exception as e:
            logger.error(f"Error deleting collection: {e}")
    
    def process_documents_with_visual_content(self, file_paths: List[str]) -> Dict[str, Any]:
        """Process documents and extract visual content"""
        try:
            logger.info(f"Starting document processing for {len(file_paths)} files")
            all_texts = []
            all_metadatas = []
            processing_stats = {
                "total_chunks": 0,
                "visual_content": {
                    "images_extracted": 0,
                    "tables_extracted": 0,
                    "previews_created": 0
                },
                "files_processed": []
            }
            
            for file_path in file_paths:
                logger.info(f"Processing file: {file_path}")
                
                try:
                    # Extract text chunks
                    logger.info(f"Extracting text chunks from {file_path}")
                    file_texts, file_metadatas = self._extract_text_chunks(file_path)
                    logger.info(f"Extracted {len(file_texts)} text chunks")
                    all_texts.extend(file_texts)
                    all_metadatas.extend(file_metadatas)
                    
                    # Extract visual content
                    logger.info(f"Extracting visual content from {file_path}")
                    visual_content = self.visual_extractor.extract_all_visual_content(file_path)
                    logger.info(f"Visual content extracted: {type(visual_content)}")
                    
                    # Count visual items (extract_all_visual_content returns lists, not counts)
                    visual_stats = {"images": 0, "tables": 0, "previews": 0}
                    if isinstance(visual_content, dict):
                        images_list = visual_content.get("images", [])
                        tables_list = visual_content.get("tables", [])
                        previews_list = visual_content.get("page_previews", [])
                        
                        # Count the items in each list
                        visual_stats["images"] = len(images_list) if isinstance(images_list, list) else 0
                        visual_stats["tables"] = len(tables_list) if isinstance(tables_list, list) else 0
                        visual_stats["previews"] = len(previews_list) if isinstance(previews_list, list) else 0
                        
                        # Update processing stats with counts
                        processing_stats["visual_content"]["images_extracted"] += visual_stats["images"]
                        processing_stats["visual_content"]["tables_extracted"] += visual_stats["tables"]
                        processing_stats["visual_content"]["previews_created"] += visual_stats["previews"]
                        
                        logger.info(f"Visual stats: {visual_stats}")
                    
                    processing_stats["files_processed"].append({
                        "filename": os.path.basename(file_path),
                        "chunks": len(file_texts),
                        "visual_items": visual_stats
                    })
                    
                except Exception as file_error:
                    logger.error(f"Error processing file {file_path}: {file_error}")
                    raise file_error
            
            # Add to vector store
            if all_texts:
                logger.info(f"Adding {len(all_texts)} text chunks to vector store")
                doc_ids = self.add_documents(all_texts, all_metadatas)
                processing_stats["total_chunks"] = len(doc_ids)
                logger.info(f"Successfully added {len(doc_ids)} documents to vector store")
            else:
                logger.warning("No text chunks to add to vector store")
            
            logger.info(f"Completed processing {len(file_paths)} files")
            return processing_stats
            
        except Exception as e:
            logger.error(f"Error processing documents: {e}")
            logger.error(f"Exception type: {type(e)}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            raise
    
    def _extract_text_chunks(self, file_path: str) -> Tuple[List[str], List[Dict]]:
        """Extract text chunks from a PDF file"""
        # This is a simplified version - you can enhance with your existing PDF processing
        try:
            import fitz  # PyMuPDF
            
            doc = fitz.open(file_path)
            texts = []
            metadatas = []
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text()
                
                if text.strip():
                    # Simple chunking - you can enhance this
                    chunks = self._chunk_text(text, chunk_size=1000, overlap=200)
                    
                    for i, chunk in enumerate(chunks):
                        texts.append(chunk)
                        metadatas.append({
                            "source_file": os.path.basename(file_path),
                            "page_number": page_num + 1,
                            "chunk_id": f"{page_num}_{i}",
                            "file_type": "pdf"
                        })
            
            doc.close()
            return texts, metadatas
            
        except Exception as e:
            logger.error(f"Error extracting text from {file_path}: {e}")
            return [], []
    
    def _chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """Simple text chunking"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk = " ".join(words[i:i + chunk_size])
            if chunk.strip():
                chunks.append(chunk)
        
        return chunks

def get_qdrant_store() -> QdrantVectorStore:
    """Get a properly configured QdrantVectorStore instance"""
    from config.settings import get_config
    
    config = get_config()
    qdrant_config = config["qdrant"]
    
    # Check if we're running in Docker or have custom host
    qdrant_host = qdrant_config["host"]
    qdrant_port = qdrant_config["port"]
    qdrant_env = os.getenv("QDRANT_HOST")
    
    logger.info(f"get_qdrant_store: host='{qdrant_host}', env='{qdrant_env}'")
    
    # Use URL if host is not localhost or if QDRANT_HOST env var is set
    if qdrant_host != "localhost" or qdrant_env:
        qdrant_url = f"http://{qdrant_host}:{qdrant_port}"
        logger.info(f"Using Qdrant server at {qdrant_url}")
        return QdrantVectorStore(
            collection_name=qdrant_config["collection_name"],
            qdrant_url=qdrant_url,
            qdrant_path=None
        )
    else:
        # Use local file storage
        logger.info("Using local Qdrant file storage")
        return QdrantVectorStore(
            collection_name=qdrant_config["collection_name"],
            qdrant_url=None,
            qdrant_path="./data/qdrant_db"
        )

# Test function
def test_qdrant_store():
    """Test Qdrant vector store functionality"""
    try:
        store = QdrantVectorStore()
        
        # Test data
        test_texts = [
            "The brain consists of the cerebrum, cerebellum, and brainstem.",
            "Dural venous sinuses drain blood from the brain.",
            "The lateral ventricles contain cerebrospinal fluid."
        ]
        
        test_metadata = [
            {"source_file": "test.pdf", "page_number": 1, "chunk_id": "1_0"},
            {"source_file": "test.pdf", "page_number": 2, "chunk_id": "2_0"},
            {"source_file": "test.pdf", "page_number": 3, "chunk_id": "3_0"}
        ]
        
        # Add documents
        doc_ids = store.add_documents(test_texts, test_metadata)
        print(f"Added documents with IDs: {doc_ids}")
        
        # Test search
        results = store.search("brain anatomy", top_k=2)
        print(f"Search results: {len(results)}")
        for result in results:
            print(f"- {result['text'][:50]}... (similarity: {result['similarity']:.3f})")
        
        # Test stats
        stats = store.get_collection_stats()
        print(f"Collection stats: {stats}")
        
        print("✅ Qdrant store test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Qdrant store test failed: {e}")
        return False

if __name__ == "__main__":
    test_qdrant_store()
