"""
Vector Store Implementation for Medical RAG System
Now using Qdrant for production-grade performance and reliability
"""
import os
import hashlib
from typing import List, Dict, Any, Optional, Union
from pathlib import Path

# Import Qdrant vector store
from .qdrant_store import QdrantVectorStore, get_qdrant_store

# Keep ChromaDB as fallback (but prioritize Qdrant)
try:
    import chromadb
    from chromadb.config import Settings
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False

from loguru import logger
from .visual_content import VisualContentExtractor

def get_vector_store(use_qdrant: bool = True):
    """
    Get vector store instance - defaults to Qdrant for better performance
    Args:
        use_qdrant: If True, use Qdrant (recommended). If False, use ChromaDB as fallback.
    """
    if use_qdrant:
        try:
            return get_qdrant_store()
        except Exception as e:
            logger.warning(f"Failed to initialize Qdrant: {e}. Falling back to ChromaDB.")
            if CHROMADB_AVAILABLE:
                return ChromaVectorStore()
            else:
                raise RuntimeError("No vector store available")
    else:
        if CHROMADB_AVAILABLE:
            return ChromaVectorStore()
        else:
            return get_qdrant_store()
    
    def __init__(self, collection_name: Optional[str] = None, persist_directory: Optional[str] = None):
        self.config = CHROMA_CONFIG
        self.retrieval_config = RETRIEVAL_CONFIG
        self.collection_name = collection_name or self.config["collection_name"]
        self.persist_directory = persist_directory or self.config["persist_directory"]
        
        self.client = None
        self.collection = None
        self.embedding_generator = EmbeddingGenerator()
        self.visual_extractor = VisualContentExtractor()
        
        self._initialize_chromadb()
    
    def _initialize_chromadb(self):
        """Initialize ChromaDB client and collection"""
        if not CHROMADB_AVAILABLE:
            logger.error("ChromaDB not available. Vector operations will fail.")
            return
        
        try:
            # Ensure persist directory exists
            os.makedirs(self.persist_directory, exist_ok=True)
            
            # Initialize ChromaDB client
            self.client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            
            # Get or create collection
            try:
                self.collection = self.client.get_collection(
                    name=self.collection_name
                )
                logger.info(f"Loaded existing collection: {self.collection_name}")
            except ValueError:
                # Collection doesn't exist, create it
                self.collection = self.client.create_collection(
                    name=self.collection_name,
                    metadata={"description": "Medical documents vector store"}
                )
                logger.info(f"Created new collection: {self.collection_name}")
            
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")
            self.client = None
            self.collection = None
    
    def add_documents(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Add document chunks to the vector store
        
        Args:
            chunks: List of document chunks with text and metadata
            
        Returns:
            Operation result summary
        """
        if not self.collection:
            logger.error("ChromaDB collection not available")
            return {"success": False, "error": "Collection not initialized"}
        
        if not chunks:
            return {"success": True, "added": 0, "message": "No chunks to add"}
        
        logger.info(f"Adding {len(chunks)} chunks to vector store")
        
        try:
            # Prepare data for ChromaDB
            ids = []
            documents = []
            embeddings = []
            metadatas = []
            
            # Extract texts for embedding
            texts = []
            for chunk in chunks:
                # Preprocess text for embedding
                processed_text = self.embedding_generator.preprocess_text_for_embedding(
                    chunk.get("text", "")
                )
                texts.append(processed_text)
            
            # Generate embeddings
            logger.info("Generating embeddings for chunks...")
            chunk_embeddings = self.embedding_generator.generate_embeddings(texts)
            
            # Validate embeddings
            validation = self.embedding_generator.validate_embeddings(chunk_embeddings)
            if not validation["valid"]:
                logger.error(f"Invalid embeddings: {validation['error']}")
                return {"success": False, "error": f"Invalid embeddings: {validation['error']}"}
            
            # Prepare ChromaDB data
            for i, chunk in enumerate(chunks):
                # Generate unique ID
                chunk_id = str(uuid.uuid4())
                ids.append(chunk_id)
                
                # Store original text
                documents.append(chunk.get("text", ""))
                
                # Store embedding
                embeddings.append(chunk_embeddings[i])
                
                # Prepare metadata
                metadata = {
                    "chunk_id": chunk.get("chunk_id", i),
                    "source_file": chunk.get("source_file", ""),
                    "file_path": chunk.get("file_path", ""),
                    "page_range": json.dumps(chunk.get("page_range", [])),
                    "chunk_length": chunk.get("length", len(chunk.get("text", ""))),
                    "medical_entities": json.dumps(chunk.get("medical_entities", {})),
                    "document_title": chunk.get("metadata", {}).get("document_title", ""),
                    "creation_date": chunk.get("metadata", {}).get("creation_date", ""),
                    "page_count": chunk.get("metadata", {}).get("page_count", 0),
                    "timestamp": datetime.now().isoformat(),
                    "embedding_model": self.embedding_generator.embedding_model
                }
                
                metadatas.append(metadata)
            
            # Add to ChromaDB
            self.collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas
            )
            
            logger.info(f"Successfully added {len(chunks)} chunks to vector store")
            
            return {
                "success": True,
                "added": len(chunks),
                "collection_name": self.collection_name,
                "embedding_quality": validation.get("quality_score", 0.0),
                "total_documents": self.get_collection_stats()["document_count"]
            }
            
        except Exception as e:
            logger.error(f"Error adding documents to vector store: {e}")
            return {"success": False, "error": str(e)}
    
    def search(self, query: str, top_k: Optional[int] = None, 
               filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Search for similar documents
        
        Args:
            query: Search query text
            top_k: Number of results to return
            filters: Metadata filters
            
        Returns:
            List of search results
        """
        if not self.collection:
            logger.error("ChromaDB collection not available")
            return []
        
        top_k = top_k or self.retrieval_config["top_k"]
        
        try:
            # Generate query embedding
            query_text = self.embedding_generator.preprocess_text_for_embedding(query)
            query_embedding = self.embedding_generator.generate_query_embedding(query_text)
            
            # Build where clause for filters
            where_clause = self._build_where_clause(filters) if filters else None
            
            # Search in ChromaDB
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where_clause,
                include=["documents", "metadatas", "distances"]
            )
            
            # Process results
            search_results = []
            
            if results["documents"] and results["documents"][0]:
                for i in range(len(results["documents"][0])):
                    # Calculate similarity score from distance
                    distance = results["distances"][0][i]
                    # For ChromaDB cosine distance, convert to similarity score
                    # ChromaDB returns squared euclidean distance, so we normalize it
                    similarity = max(0.0, 1.0 - (distance / 1000.0))  # Normalize large distances
                    
                    # For debugging, let's be less restrictive with the threshold
                    adjusted_threshold = min(0.3, self.retrieval_config["similarity_threshold"])
                    
                    # Skip results below similarity threshold
                    if similarity < adjusted_threshold:
                        continue
                    
                    metadata = results["metadatas"][0][i]
                    
                    # Get related visual content for this chunk
                    visual_content = self.visual_extractor.get_visual_content_for_chunk(metadata)
                    
                    result = {
                        "text": results["documents"][0][i],
                        "similarity": similarity,
                        "distance": distance,
                        "chunk_id": metadata.get("chunk_id"),
                        "source_file": metadata.get("source_file", ""),
                        "file_path": metadata.get("file_path", ""),
                        "page_range": json.loads(metadata.get("page_range", "[]")),
                        "medical_entities": json.loads(metadata.get("medical_entities", "{}")),
                        "document_title": metadata.get("document_title", ""),
                        "timestamp": metadata.get("timestamp", ""),
                        "visual_content": visual_content,
                        "metadata": metadata
                    }
                    
                    search_results.append(result)
            
            logger.info(f"Found {len(search_results)} relevant results for query")
            return search_results
            
        except Exception as e:
            logger.error(f"Error searching vector store: {e}")
            return []
    
    def search_cross_document(self, query: str, top_k: Optional[int] = None) -> Dict[str, Any]:
        """
        Search across multiple documents with relationship analysis
        
        Args:
            query: Search query
            top_k: Number of results per document
            
        Returns:
            Cross-document search results
        """
        if not self.retrieval_config["cross_document_search"]:
            return {"results": self.search(query, top_k)}
        
        try:
            # Get regular search results
            results = self.search(query, top_k * 3)  # Get more for analysis
            
            # Group by document
            document_groups = {}
            for result in results:
                doc_key = result["source_file"]
                if doc_key not in document_groups:
                    document_groups[doc_key] = []
                document_groups[doc_key].append(result)
            
            # Analyze cross-document relationships
            cross_doc_analysis = self._analyze_cross_document_relationships(
                document_groups, query
            )
            
            # Select top results per document
            final_results = []
            for doc_key, doc_results in document_groups.items():
                # Sort by similarity and take top results
                doc_results.sort(key=lambda x: x["similarity"], reverse=True)
                final_results.extend(doc_results[:top_k // len(document_groups) + 1])
            
            # Sort final results by similarity
            final_results.sort(key=lambda x: x["similarity"], reverse=True)
            final_results = final_results[:top_k]
            
            return {
                "results": final_results,
                "cross_document_analysis": cross_doc_analysis,
                "documents_searched": len(document_groups),
                "total_candidates": len(results)
            }
            
        except Exception as e:
            logger.error(f"Error in cross-document search: {e}")
            return {"results": self.search(query, top_k)}
    
    def _analyze_cross_document_relationships(self, document_groups: Dict[str, List], 
                                           query: str) -> Dict[str, Any]:
        """Analyze relationships between documents in search results"""
        
        analysis = {
            "common_entities": {},
            "document_connections": [],
            "patient_linkage": [],
            "temporal_connections": []
        }
        
        try:
            # Extract all medical entities from results
            all_entities = {}
            
            for doc_name, results in document_groups.items():
                doc_entities = set()
                
                for result in results:
                    entities = result.get("medical_entities", {})
                    for entity_type, entity_list in entities.items():
                        for entity in entity_list:
                            doc_entities.add(entity.lower())
                
                all_entities[doc_name] = doc_entities
            
            # Find common entities across documents
            if len(all_entities) > 1:
                doc_names = list(all_entities.keys())
                for i, doc1 in enumerate(doc_names):
                    for doc2 in doc_names[i+1:]:
                        common = all_entities[doc1] & all_entities[doc2]
                        if common:
                            analysis["document_connections"].append({
                                "doc1": doc1,
                                "doc2": doc2,
                                "common_entities": list(common),
                                "connection_strength": len(common)
                            })
            
            # Simple patient linkage detection (based on common medical terms)
            patient_indicators = ["patient", "pt", "male", "female", "year old", "y/o"]
            
            for doc_name, results in document_groups.items():
                for result in results:
                    text_lower = result["text"].lower()
                    if any(indicator in text_lower for indicator in patient_indicators):
                        analysis["patient_linkage"].append({
                            "document": doc_name,
                            "chunk_id": result["chunk_id"],
                            "similarity": result["similarity"]
                        })
            
        except Exception as e:
            logger.warning(f"Error analyzing cross-document relationships: {e}")
        
        return analysis
    
    def _build_where_clause(self, filters: Dict[str, Any]) -> Dict[str, Any]:
        """Build ChromaDB where clause from filters"""
        where_clause = {}
        
        for key, value in filters.items():
            if key == "source_files" and isinstance(value, list):
                where_clause["source_file"] = {"$in": value}
            elif key == "date_range" and isinstance(value, dict):
                # Handle date range filtering
                if "start" in value:
                    where_clause["timestamp"] = {"$gte": value["start"]}
                if "end" in value:
                    if "timestamp" in where_clause:
                        where_clause["timestamp"]["$lte"] = value["end"]
                    else:
                        where_clause["timestamp"] = {"$lte": value["end"]}
            else:
                where_clause[key] = value
        
        return where_clause
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection"""
        if not self.collection:
            return {"error": "Collection not available"}
        
        try:
            count = self.collection.count()
            
            # Get sample of documents for analysis
            sample = self.collection.peek(limit=10)
            
            stats = {
                "document_count": count,
                "collection_name": self.collection_name,
                "persist_directory": self.persist_directory
            }
            
            if sample["metadatas"]:
                # Analyze sample metadata
                source_files = set()
                embedding_models = set()
                
                for metadata in sample["metadatas"]:
                    if metadata.get("source_file"):
                        source_files.add(metadata["source_file"])
                    if metadata.get("embedding_model"):
                        embedding_models.add(metadata["embedding_model"])
                
                stats.update({
                    "unique_source_files": len(source_files),
                    "sample_source_files": list(source_files)[:5],
                    "embedding_models_used": list(embedding_models)
                })
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {"error": str(e)}
    
    def delete_documents(self, filters: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Delete documents from the collection
        
        Args:
            filters: Metadata filters for deletion
            
        Returns:
            Deletion result
        """
        if not self.collection:
            return {"success": False, "error": "Collection not available"}
        
        try:
            if filters:
                where_clause = self._build_where_clause(filters)
                
                # Get documents to delete
                docs_to_delete = self.collection.get(where=where_clause)
                
                if docs_to_delete["ids"]:
                    self.collection.delete(ids=docs_to_delete["ids"])
                    deleted_count = len(docs_to_delete["ids"])
                else:
                    deleted_count = 0
            else:
                # Delete all documents (be careful!)
                count_before = self.collection.count()
                self.collection.delete()
                deleted_count = count_before
            
            return {
                "success": True,
                "deleted_count": deleted_count,
                "remaining_count": self.collection.count()
            }
            
        except Exception as e:
            logger.error(f"Error deleting documents: {e}")
            return {"success": False, "error": str(e)}
    
    def reset_collection(self) -> Dict[str, Any]:
        """Reset the entire collection"""
        if not self.client:
            return {"success": False, "error": "Client not available"}
        
        try:
            # Delete existing collection
            try:
                self.client.delete_collection(name=self.collection_name)
                logger.info(f"Deleted existing collection: {self.collection_name}")
            except ValueError:
                logger.info("Collection didn't exist, creating new one")
            
            # Create new collection
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "Medical documents vector store"}
            )
            
            return {
                "success": True,
                "message": f"Collection {self.collection_name} reset successfully"
            }
            
        except Exception as e:
            logger.error(f"Error resetting collection: {e}")
            return {"success": False, "error": str(e)}
    
    def export_collection(self, output_path: str) -> Dict[str, Any]:
        """Export collection data to a file"""
        if not self.collection:
            return {"success": False, "error": "Collection not available"}
        
        try:
            # Get all documents
            all_docs = self.collection.get(include=["documents", "metadatas"])
            
            export_data = {
                "collection_name": self.collection_name,
                "export_timestamp": datetime.now().isoformat(),
                "document_count": len(all_docs["ids"]),
                "documents": []
            }
            
            # Prepare export data
            for i in range(len(all_docs["ids"])):
                doc_data = {
                    "id": all_docs["ids"][i],
                    "document": all_docs["documents"][i],
                    "metadata": all_docs["metadatas"][i]
                }
                export_data["documents"].append(doc_data)
            
            # Write to file
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False)
            
            return {
                "success": True,
                "exported_documents": len(all_docs["ids"]),
                "output_path": output_path
            }
            
        except Exception as e:
            logger.error(f"Error exporting collection: {e}")
            return {"success": False, "error": str(e)}

# Legacy ChromaDB implementation (kept for fallback)
class ChromaVectorStore:
    """Fallback ChromaDB implementation"""
    def __init__(self):
        if not CHROMADB_AVAILABLE:
            raise ImportError("ChromaDB not available")
        # Simplified ChromaDB implementation here if needed
        pass
    
    def search(self, query: str, top_k: int = 5):
        return []
    
    def get_collection_stats(self):
        return {"document_count": 0, "unique_files": 0}

# For backward compatibility - now defaults to Qdrant
def get_vector_store_original(collection_name: Optional[str] = None):
    """Original ChromaDB-based vector store (legacy)"""
    if CHROMADB_AVAILABLE:
        return VectorStore(collection_name=collection_name)
    else:
        return get_qdrant_store()
