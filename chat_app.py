"""
Chat Interface Streamlit Application
Medical RAG System - Intelligent Document Querying
"""
import streamlit as st
import time
from datetime import datetime
from typing import List, Dict, Any, Optional
import json

# Configure logging
import logging
from loguru import logger

# Import our utilities
from utils.qdrant_store import get_qdrant_store
from config.settings import get_config, validate_ollama_models

# Import Ollama for chat functionality
try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False
    st.error("Ollama not available. Please install ollama package.")

# Page configuration
st.set_page_config(
    page_title="Medical RAG - Chat Interface",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'current_conversation' not in st.session_state:
    st.session_state.current_conversation = []
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'chat_config' not in st.session_state:
    st.session_state.chat_config = get_config()["chat"]

def init_logging():
    """Initialize logging configuration"""
    config = get_config()
    log_config = config["logging"]
    
    logger.add(
        log_config["log_file"],
        rotation=log_config["rotation"],
        retention=log_config["retention"],
        format=log_config["format"],
        level=log_config["level"]
    )

def get_visual_content_by_source(source_files: List[str], query: str = "") -> Dict[str, Any]:
    """Retrieve visual content based on source files and query relevance"""
    visual_content = {
        "images": [],
        "tables": [],
        "page_previews": [],
        "diagrams": []
    }
    
    try:
        import os
        import base64
        
        visual_dirs = {
            "images": "data/visual_content/images",
            "previews": "data/visual_content/previews", 
            "tables": "data/visual_content/tables"
        }
        
        # Extract base filenames from source files (remove .pdf extension)
        source_bases = []
        for source_file in source_files:
            base_name = os.path.splitext(os.path.basename(source_file))[0]
            source_bases.append(base_name)
        
        # Add common pattern matches
        source_bases.extend(['a', 'b'])  # Common patterns in your files
        
        # Query-based relevance keywords
        query_keywords = []
        if query:
            query_lower = query.lower()
            # Medical keywords that might relate to image content
            medical_keywords = {
                'brain': ['brain', 'cerebr', 'neural', 'neuro'],
                'anatomy': ['anatomy', 'structure', 'diagram', 'anatomical'],
                'blood': ['blood', 'vascular', 'vessel', 'artery', 'circulation'],
                'midbrain': ['midbrain', 'mesencephalon', 'brainstem'],
                'supply': ['supply', 'flow', 'circulation', 'perfusion']
            }
            
            for word in query_lower.split():
                for category, keywords in medical_keywords.items():
                    if word in keywords or any(keyword in word for keyword in keywords):
                        query_keywords.extend(keywords)
            
            # Remove duplicates
            query_keywords = list(set(query_keywords))
        
        # Find images with relevance scoring
        images_dir = visual_dirs["images"]
        if os.path.exists(images_dir):
            try:
                image_files = [f for f in os.listdir(images_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
                
                # Score and filter images
                relevant_images = []
                for img_file in image_files:
                    # Check if from correct source
                    source_matches = [base for base in source_bases if base in img_file]
                    if source_matches:
                        relevance_score = 1  # Base score for being from the right document
                        img_name_lower = img_file.lower()
                        
                        # Score based on query keywords
                        if query_keywords:
                            keyword_matches = [kw for kw in query_keywords if kw in img_name_lower]
                            if keyword_matches:
                                relevance_score += len(keyword_matches)
                        
                        # Default relevance for medical documents - ALWAYS include images from medical PDFs
                        medical_terms = [term for term in ['brain', 'anatomy', 'medical', 'diagram'] if term in img_name_lower]
                        if medical_terms:
                            relevance_score += 2
                        else:
                            # Even if no specific medical terms, still show images from source documents
                            relevance_score += 1  # Ensure medical document images are always shown
                        
                        # Always include images with score > 0 (which should be all from source docs)
                        if relevance_score > 0:
                            relevant_images.append((img_file, relevance_score))
                
                # Sort by relevance score (highest first) and limit results
                relevant_images.sort(key=lambda x: x[1], reverse=True)
                selected_images = relevant_images[:3]  # Top 3 most relevant
                
                for img_file, score in selected_images:
                    img_path = os.path.join(images_dir, img_file)
                    try:
                        with open(img_path, 'rb') as f:
                            img_data = f.read()
                            img_base64 = base64.b64encode(img_data).decode('utf-8')
                            
                            # Create descriptive filename
                            clean_name = img_file.replace('tmp', '').replace('_', ' ').replace('.png', '')
                            description = f"Medical diagram (relevance: {score}/5)"
                            if query_keywords:
                                description += f" - Related to: {', '.join(query_keywords[:3])}"
                            
                            visual_content["images"].append({
                                "filename": clean_name,
                                "base64": img_base64,
                                "page_number": 1,
                                "description": description,
                                "relevance_score": score
                            })
                    except Exception as img_error:
                        print(f"Error loading image {img_file}: {img_error}")
                        continue
            except Exception as dir_error:
                print(f"Error reading images directory: {dir_error}")
        
        # Find relevant page previews (limit to 2 most recent)
        previews_dir = visual_dirs["previews"]
        if os.path.exists(previews_dir):
            try:
                preview_files = [f for f in os.listdir(previews_dir) if f.endswith('_thumb.png')]
                relevant_previews = [f for f in preview_files if any(base in f for base in source_bases)]
                
                # Limit to 2 previews to avoid clutter
                for preview_file in relevant_previews[:2]:
                    preview_path = os.path.join(previews_dir, preview_file)
                    try:
                        with open(preview_path, 'rb') as f:
                            preview_data = f.read()
                            preview_base64 = base64.b64encode(preview_data).decode('utf-8')
                            visual_content["page_previews"].append({
                                "filename": f"Page preview - {preview_file.split('_')[0]}",
                                "base64": preview_base64,
                                "page_number": 1,
                                "description": "Document page containing relevant content"
                            })
                    except Exception as preview_error:
                        print(f"Error loading preview {preview_file}: {preview_error}")
                        continue
            except Exception as dir_error:
                print(f"Error reading previews directory: {dir_error}")
        
    except Exception as e:
        print(f"Error in get_visual_content_by_source: {e}")
    
    return visual_content

def display_visual_content(visual_content: Dict[str, Any]):
    """Display visual content (images, tables, previews) in Streamlit"""
    
    if not visual_content or not any(visual_content.values()):
        return
    
    with st.expander("📊 Related Visual Content", expanded=True):
        col1, col2 = st.columns(2)
        
        # Display images and diagrams
        all_images = visual_content.get("images", []) + visual_content.get("diagrams", [])
        if all_images:
            with col1:
                st.subheader("🖼️ Images & Diagrams")
                
                for img_info in all_images:
                    if img_info.get("base64"):
                        st.write(f"**{img_info['filename']}**")
                        
                        # Display image
                        img_html = f'<img src="data:image/png;base64,{img_info["base64"]}" style="max-width: 100%; height: auto; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1);">'
                        st.markdown(img_html, unsafe_allow_html=True)
                        
                        if img_info.get("description"):
                            st.caption(img_info["description"])
        
        # Display page previews
        page_previews = visual_content.get("page_previews", [])
        if page_previews:
            with col2:
                st.subheader("📄 Page Previews")
                
                for preview_info in page_previews:
                    if preview_info.get("base64"):
                        st.write(f"**{preview_info['filename']}**")
                        
                        # Display preview
                        preview_html = f'<img src="data:image/png;base64,{preview_info["base64"]}" style="max-width: 100%; height: auto; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1);">'
                        st.markdown(preview_html, unsafe_allow_html=True)
                        
                        if preview_info.get("description"):
                            st.caption(preview_info["description"])
        
        # Display tables
        if visual_content.get("tables"):
            with col2:
                st.subheader("📊 Tables")
                
                for table_info in visual_content["tables"]:
                    st.write(f"**Table from Page {table_info['page_number']}**")
                    
                    # Display table data if available
                    if table_info.get("data"):
                        try:
                            table_data = table_info["data"]
                            if table_data and len(table_data) > 1:
                                # Create DataFrame for better display
                                import pandas as pd
                                df = pd.DataFrame(table_data[1:], columns=table_data[0])
                                st.dataframe(df, use_container_width=True)
                        except Exception as e:
                            st.error(f"Error displaying table: {e}")
        
        # Display page previews
        if visual_content.get("page_previews"):
            st.subheader("📄 Page Previews")
            
            # Show thumbnails in a grid
            preview_cols = st.columns(min(3, len(visual_content["page_previews"])))
            
            for idx, preview_info in enumerate(visual_content["page_previews"]):
                col_idx = idx % len(preview_cols)
                
                with preview_cols[col_idx]:
                    st.write(f"Page {preview_info['page_number']}")
                    
                    # Use thumbnail if available
                    base64_img = preview_info.get("thumbnail_base64") or preview_info.get("base64")
                    
                    if base64_img:
                        img_html = f'<img src="data:image/png;base64,{base64_img}" style="max-width: 100%; height: auto;">'
                        st.markdown(img_html, unsafe_allow_html=True)
                        st.caption("Page preview")

def check_system_status():
    """Check system status for chat functionality"""
    status = {
        "ollama_connection": False,
        "available_models": [],
        "vector_store": False,
        "document_count": 0
    }
    
    # Check Ollama
    if OLLAMA_AVAILABLE:
        try:
            models = ollama.list()
            status["available_models"] = [model.model for model in models.models]
            status["ollama_connection"] = True
        except Exception as e:
            logger.error(f"Ollama connection error: {e}")
    
    # Check vector store (with error handling for concurrent access)
    try:
        # Try to create a new instance for status check using the configured store
        vector_store = get_qdrant_store()
        stats = vector_store.get_collection_stats()
        status["vector_store"] = True
        status["document_count"] = stats.get("document_count", 0)
        # Clean up the check instance
        vector_store.close()
    except Exception as e:
        # Fallback: assume vector store exists if we can find the database files
        import os
        if os.path.exists("./data/qdrant_db"):
            status["vector_store"] = True
            status["document_count"] = "Available"  # Can't get exact count due to concurrent access
        else:
            logger.error(f"Vector store error: {e}")
    
    return status

def display_system_status():
    """Display system status in sidebar"""
    st.sidebar.header("🔧 System Status")
    
    status = check_system_status()
    
    # Ollama Status
    if status["ollama_connection"]:
        st.sidebar.success("✅ Ollama Connected")
        
        # Model selection
        config = get_config()
        available_models = status["available_models"]
        chat_models = [model for model in available_models 
                      if any(chat_model in model for chat_model in config["ollama"]["chat_models"])]
        
        if chat_models:
            # Initialize selected model if not in session state
            if "selected_model" not in st.session_state.chat_config:
                st.session_state.chat_config["selected_model"] = chat_models[0]
                
            selected_model = st.sidebar.selectbox(
                "Chat Model",
                chat_models,
                index=0 if st.session_state.chat_config["selected_model"] not in chat_models else chat_models.index(st.session_state.chat_config["selected_model"]),
                key="chat_model_selector",
                help="Select the model for generating responses"
            )
            st.session_state.chat_config["selected_model"] = selected_model
        else:
            st.sidebar.warning("No suitable chat models found")
            st.sidebar.write("Available models:")
            for model in available_models:
                st.sidebar.write(f"• {model}")
    else:
        st.sidebar.error("❌ Ollama Not Available")
    
    # Vector Store Status
    if status["vector_store"]:
        st.sidebar.success(f"✅ Vector Store Ready ({status['document_count']} documents)")
    else:
        st.sidebar.error("❌ Vector Store Issues")
    
    return status

def display_chat_settings():
    """Display chat configuration options"""
    st.sidebar.header("⚙️ Chat Settings")
    
    # Retrieval settings
    top_k = st.sidebar.slider(
        "Results per Query",
        min_value=1,
        max_value=20,
        value=5,
        help="Number of document chunks to retrieve"
    )
    
    similarity_threshold = st.sidebar.slider(
        "Similarity Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.05,
        help="Minimum similarity score for retrieved documents"
    )
    
    # Chat settings
    temperature = st.sidebar.slider(
        "Response Creativity",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.1,
        help="Higher values make responses more creative but less focused"
    )
    
    max_tokens = st.sidebar.slider(
        "Max Response Length",
        min_value=500,
        max_value=4000,
        value=2000,
        step=100,
        help="Maximum length of generated responses"
    )
    
    # Cross-document search
    cross_doc_search = st.sidebar.checkbox(
        "Cross-Document Search",
        value=True,
        help="Search across multiple documents for comprehensive answers"
    )
    
    return {
        "top_k": top_k,
        "similarity_threshold": similarity_threshold,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "cross_doc_search": cross_doc_search
    }

def search_documents(query: str, search_config: Dict) -> Dict[str, Any]:
    """Search for relevant documents"""
    try:
        # Create a new vector store instance for this search
        vector_store = get_qdrant_store()
        
        if search_config["cross_doc_search"]:
            results = vector_store.search_cross_document(
                query=query,
                top_k=search_config["top_k"]
            )
        else:
            search_results = vector_store.search(
                query=query,
                top_k=search_config["top_k"]
            )
            results = {"results": search_results}
        
        # Filter by similarity threshold
        filtered_results = []
        for result in results["results"]:
            if result["similarity"] >= search_config["similarity_threshold"]:
                filtered_results.append(result)
        
        results["results"] = filtered_results
        
        # Close the connection properly
        vector_store.close()
        
        return results
        
    except Exception as e:
        logger.error(f"Document search error: {e}")
        return {"results": [], "error": str(e)}

def generate_response(query: str, context_docs: List[Dict], chat_config: Dict) -> Dict[str, Any]:
    """Generate response using retrieved context"""
    
    if not OLLAMA_AVAILABLE:
        return {"error": "Ollama not available"}
    
    try:
        # Prepare context from retrieved documents
        context_text = ""
        source_info = []
        
        for i, doc in enumerate(context_docs):
            context_text += f"\n--- Document {i+1} ---\n"
            context_text += f"Source: {doc['source_file']} (Pages: {', '.join(map(str, doc['page_range']))})\n"
            context_text += f"Content: {doc['text']}\n"
            
            source_info.append({
                "source_file": doc["source_file"],
                "page_range": doc["page_range"],
                "similarity": doc["similarity"],
                "chunk_id": doc.get("chunk_id", "unknown")
            })
        
        # Construct prompt
        system_prompt = st.session_state.chat_config["system_prompt"]
        
        full_prompt = f"""
{system_prompt}

Based on the following medical document excerpts, please answer the user's question. 
Always cite your sources and be clear about what information comes from the provided documents.
If the documents don't contain enough information to answer the question, please say so.

Context from medical documents:
{context_text}

User Question: {query}

Please provide a comprehensive answer based on the context above:
"""
        
        # Generate response using Ollama
        response = ollama.generate(
            model=chat_config.get("selected_model", "llama3.1:8b"),
            prompt=full_prompt,
            options={
                "temperature": chat_config["temperature"],
                "num_predict": chat_config["max_tokens"]
            }
        )
        
        return {
            "response": response["response"],
            "context_used": len(context_docs),
            "sources": source_info,
            "model_used": chat_config.get("selected_model", "unknown")
        }
        
    except Exception as e:
        logger.error(f"Response generation error: {e}")
        return {"error": str(e)}

def display_chat_message(message: Dict[str, Any], is_user: bool = True):
    """Display a chat message"""
    if is_user:
        with st.chat_message("user"):
            st.markdown(message["content"])
    else:
        with st.chat_message("assistant"):
            st.markdown(message["content"])
            
            # Display sources if available
            if "sources" in message and message["sources"]:
                with st.expander("📚 Sources Used", expanded=False):
                    for i, source in enumerate(message["sources"]):
                        st.write(f"**Source {i+1}:** {source['source_file']}")
                        st.write(f"• Pages: {', '.join(map(str, source['page_range']))}")
                        st.write(f"• Similarity: {source['similarity']:.2%}")
                        st.write("---")
                
                # Get visual content based on source files
                source_files = [source['source_file'] for source in message["sources"]]
                query_for_visual = message.get("original_query", "")
                
                visual_content = get_visual_content_by_source(source_files, query_for_visual)
                
                if visual_content and any(visual_content.values()):
                    display_visual_content(visual_content)
            
            # Display metadata
            if "metadata" in message:
                metadata = message["metadata"]
                st.caption(
                    f"Model: {metadata.get('model_used', 'unknown')} | "
                    f"Context: {metadata.get('context_used', 0)} docs | "
                    f"Time: {metadata.get('timestamp', 'unknown')}"
                )

def display_medical_query_examples():
    """Display example medical queries"""
    st.sidebar.header("💡 Example Queries")
    
    examples = [
        "What is mean by blood supply in the brain?",
        "Explain the anatomy of the midbrain",
        "What are the main arteries supplying the brain?",
        "Describe the blood supply to the brainstem",
        "What is the role of the midbrain in the central nervous system?",
        "How does the blood supply affect brain function?",
    ]
    
    for example in examples:
        if st.sidebar.button(example, key=f"example_{hash(example)}"):
            st.session_state.example_query = example

def export_conversation():
    """Export current conversation"""
    if st.session_state.chat_history:
        export_data = {
            "export_timestamp": datetime.now().isoformat(),
            "conversation_count": len(st.session_state.chat_history),
            "conversation": st.session_state.chat_history
        }
        
        export_json = json.dumps(export_data, indent=2, ensure_ascii=False)
        
        st.download_button(
            label="📥 Download Conversation",
            data=export_json,
            file_name=f"medical_rag_conversation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )

def main():
    """Main application function"""
    # Initialize logging
    init_logging()
    
    # App header
    st.title("🏥 Medical RAG System - Chat Interface")
    st.markdown("Ask questions about your medical documents and get intelligent responses")
    
    # System status
    system_status = display_system_status()
    
    # Chat settings
    search_config = display_chat_settings()
    
    # Example queries
    display_medical_query_examples()
    
    # Export option
    if st.session_state.chat_history:
        st.sidebar.header("💾 Export")
        export_conversation()
    
    # Main chat interface
    if not system_status["vector_store"]:
        st.error("⚠️ No vector store available. Please process documents first using the ingestion app.")
        st.stop()
    
    if system_status["document_count"] == 0:
        st.warning("⚠️ No documents found in vector store. Please process documents first.")
        st.stop()
    
    if not system_status["ollama_connection"]:
        st.error("⚠️ Ollama not available. Please ensure Ollama is running and accessible.")
        st.stop()
    
    # Display chat history
    for message in st.session_state.chat_history:
        display_chat_message(message, is_user=message["role"] == "user")
    
    # Chat input
    query = st.chat_input("Ask a question about your medical documents...")
    
    # Handle example query
    if "example_query" in st.session_state:
        query = st.session_state.example_query
        del st.session_state.example_query
    
    if query:
        # Add user message to history
        user_message = {
            "role": "user",
            "content": query,
            "timestamp": datetime.now().isoformat()
        }
        st.session_state.chat_history.append(user_message)
        
        # Display user message
        display_chat_message(user_message, is_user=True)
        
        # Search for relevant documents
        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):
                search_results = search_documents(query, search_config)
            
            if "error" in search_results:
                st.error(f"Search error: {search_results['error']}")
                return
            
            if not search_results["results"]:
                st.warning("No relevant documents found for your query. Try rephrasing or check if documents are properly indexed.")
                return
            
            st.info(f"Found {len(search_results['results'])} relevant document sections")
            
            # Generate response
            with st.spinner("Generating response..."):
                response_result = generate_response(
                    query, 
                    search_results["results"], 
                    {**st.session_state.chat_config, **search_config}
                )
            
            if "error" in response_result:
                st.error(f"Response generation error: {response_result['error']}")
                return
            
            # Display response
            st.markdown(response_result["response"])
            
            # Display sources and visual content
            if "sources" in response_result and response_result["sources"]:
                with st.expander("📚 Sources Used", expanded=False):
                    for i, source in enumerate(response_result["sources"]):
                        st.write(f"**Source {i+1}:** {source['source_file']}")
                        st.write(f"• Pages: {', '.join(map(str, source['page_range']))}")
                        st.write(f"• Similarity: {source['similarity']:.2%}")
                        st.write("---")
                
                # Get and display visual content immediately
                source_files = [source['source_file'] for source in response_result["sources"]]
                visual_content = get_visual_content_by_source(source_files, query)
                
                if visual_content and any(visual_content.values()):
                    display_visual_content(visual_content)
            
            # Display metadata
            st.caption(
                f"Model: {response_result.get('model_used', 'unknown')} | "
                f"Context: {response_result.get('context_used', 0)} docs | "
                f"Time: {datetime.now().strftime('%H:%M:%S')}"
            )
            
            # Add assistant message to history
            assistant_message = {
                "role": "assistant",
                "content": response_result["response"],
                "sources": response_result.get("sources", []),
                "original_query": query,  # Store the original query
                "metadata": {
                    "model_used": response_result.get("model_used"),
                    "context_used": response_result.get("context_used"),
                    "timestamp": datetime.now().isoformat()
                },
                "timestamp": datetime.now().isoformat()
            }
            st.session_state.chat_history.append(assistant_message)
            
            # Show cross-document analysis if available
            if "cross_document_analysis" in search_results:
                analysis = search_results["cross_document_analysis"]
                if analysis.get("document_connections"):
                    with st.expander("🔗 Cross-Document Connections", expanded=False):
                        for connection in analysis["document_connections"]:
                            st.write(f"**{connection['doc1']} ↔ {connection['doc2']}**")
                            st.write(f"Common entities: {', '.join(connection['common_entities'])}")
                            st.write(f"Connection strength: {connection['connection_strength']}")
                            st.write("---")
    
    # Conversation management
    if st.session_state.chat_history:
        st.sidebar.header("💬 Conversation")
        
        if st.sidebar.button("🗑️ Clear Conversation"):
            st.session_state.chat_history = []
            st.rerun()
        
        st.sidebar.write(f"Messages: {len(st.session_state.chat_history)}")
    
    # Footer with tips
    st.markdown("---")
    st.markdown("""
    ### 💡 Tips for Better Queries:
    
    - **Be Specific**: Ask about specific aspects like "medications", "vital signs", or "diagnosis"
    - **Use Medical Terms**: The system understands medical terminology and abbreviations
    - **Ask Follow-ups**: Build on previous questions for more detailed information
    - **Cross-Reference**: Ask questions that span multiple documents for comprehensive answers
    - **Check Sources**: Always review the source documents provided with each response
    """)

if __name__ == "__main__":
    main()
