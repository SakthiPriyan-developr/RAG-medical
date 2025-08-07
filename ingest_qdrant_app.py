"""
Enhanced Document Ingestion Streamlit Application
Medical RAG System - Now with Qdrant for superior performance
"""
import streamlit as st
import os
import tempfile
import shutil
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any
import time

# Import utilities
from utils.qdrant_store import get_qdrant_store
from config.settings import get_config

# Page configuration
st.set_page_config(
    page_title="Medical RAG - Enhanced Document Ingestion",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'processing_status' not in st.session_state:
    st.session_state.processing_status = None
if 'last_processing_time' not in st.session_state:
    st.session_state.last_processing_time = None
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None

def init_vector_store():
    """Initialize Qdrant vector store (singleton pattern)"""
    try:
        if st.session_state.vector_store is None:
            # Use a try-except to handle potential database conflicts gracefully
            try:
                st.session_state.vector_store = get_qdrant_store()
                st.success("✅ Vector store initialized successfully!")
            except Exception as init_error:
                if "already accessed" in str(init_error):
                    # If database is locked, try to wait and retry once
                    st.warning("Database temporarily locked, retrying...")
                    time.sleep(2)
                    st.session_state.vector_store = get_qdrant_store()
                    st.success("✅ Vector store initialized successfully after retry!")
                else:
                    raise init_error
        return st.session_state.vector_store
    except Exception as e:
        st.error(f"Failed to initialize vector store: {e}")
        st.error("💡 **Solution:** Try refreshing the page or restart the application.")
        return None

def get_vector_store_stats() -> Dict[str, Any]:
    """Get statistics from the vector store"""
    vector_store = init_vector_store()
    if vector_store:
        try:
            return vector_store.get_collection_stats()
        except Exception as e:
            st.error(f"Error getting vector store stats: {e}")
            return {"document_count": 0, "unique_files": 0, "source_files": []}
    return {"document_count": 0, "unique_files": 0, "source_files": []}

def display_vector_store_status():
    """Display current vector store status"""
    st.header("🗃️ Vector Store Status")
    
    stats = get_vector_store_stats()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Documents", stats.get("document_count", 0))
    
    with col2:
        st.metric("Unique Files", stats.get("unique_files", 0))
    
    with col3:
        st.metric("Vector Dimension", stats.get("vector_size", 384))
    
    # Display file list
    if stats.get("source_files"):
        st.subheader("📄 Processed Files")
        for file in stats["source_files"]:
            st.write(f"• {file}")
    
    # Display embedding model info
    st.info("🚀 **Enhanced with Qdrant Vector Database**\n- Superior performance and reliability\n- Advanced similarity search\n- Production-ready architecture")

def process_uploaded_files(uploaded_files: List) -> Dict[str, Any]:
    """Process uploaded PDF files with enhanced pipeline"""
    vector_store = init_vector_store()
    if not vector_store:
        return {"success": False, "error": "Vector store not available"}
    
    try:
        # Create temporary directory for uploaded files
        temp_dir = Path(tempfile.mkdtemp())
        file_paths = []
        
        # Save uploaded files
        for uploaded_file in uploaded_files:
            temp_path = temp_dir / uploaded_file.name
            with open(temp_path, 'wb') as f:
                f.write(uploaded_file.read())
            file_paths.append(str(temp_path))
        
        # Create progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Process documents
        status_text.text("🔄 Processing documents...")
        progress_bar.progress(20)
        
        processing_stats = vector_store.process_documents_with_visual_content(file_paths)
        progress_bar.progress(80)
        
        status_text.text("✅ Processing complete!")
        progress_bar.progress(100)
        
        # Cleanup
        shutil.rmtree(temp_dir)
        
        return {
            "success": True,
            "stats": processing_stats,
            "files_processed": len(uploaded_files),
            "processing_time": datetime.now().isoformat()
        }
        
    except Exception as e:
        st.error(f"Error processing files: {e}")
        return {"success": False, "error": str(e)}

def display_processing_results(results: Dict[str, Any]):
    """Display processing results"""
    if results["success"]:
        st.success("🎉 Documents processed successfully!")
        
        stats = results["stats"]
        
        # Processing summary
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Text Chunks Created", stats["total_chunks"])
        
        with col2:
            st.metric("Images Extracted", stats["visual_content"]["images_extracted"])
        
        with col3:
            st.metric("Previews Created", stats["visual_content"]["previews_created"])
        
        # File details
        if stats["files_processed"]:
            st.subheader("📋 Processing Details")
            
            for file_info in stats["files_processed"]:
                with st.expander(f"📄 {file_info['filename']}"):
                    st.write(f"**Text Chunks:** {file_info['chunks']}")
                    st.write(f"**Images:** {file_info['visual_items'].get('images', 0)}")
                    st.write(f"**Tables:** {file_info['visual_items'].get('tables', 0)}")
                    st.write(f"**Previews:** {file_info['visual_items'].get('previews', 0)}")
        
        # Visual content summary
        visual_stats = stats["visual_content"]
        if any(visual_stats.values()):
            st.subheader("🖼️ Visual Content Extracted")
            
            visual_col1, visual_col2, visual_col3 = st.columns(3)
            
            with visual_col1:
                st.info(f"**{visual_stats['images_extracted']}** Medical Images\nDiagrams and anatomical illustrations")
            
            with visual_col2:
                st.info(f"**{visual_stats['tables_extracted']}** Data Tables\nStructured medical information")
            
            with visual_col3:
                st.info(f"**{visual_stats['previews_created']}** Page Previews\nDocument page thumbnails")
    else:
        st.error(f"Processing failed: {results['error']}")

def reset_vector_store():
    """Reset the vector store"""
    vector_store = init_vector_store()
    if vector_store:
        try:
            vector_store.delete_collection()
            # Close the existing connection first
            if hasattr(vector_store, 'client'):
                vector_store.client = None
            # Clear session state to allow fresh initialization
            st.session_state.vector_store = None
            st.success("Vector store reset successfully!")
            st.rerun()
        except Exception as e:
            st.error(f"Error resetting vector store: {e}")

def main():
    """Main application function"""
    # Header
    st.title("🏥 Medical RAG System - Enhanced Document Ingestion")
    st.markdown("Upload and process medical PDF documents with **Qdrant-powered** vector search")
    
    # Sidebar controls
    st.sidebar.header("🔧 Controls")
    
    # Reset option
    if st.sidebar.button("🗑️ Reset Vector Store", 
                        help="Delete all documents and start fresh"):
        if st.sidebar.checkbox("I understand this will delete all data"):
            reset_vector_store()
    
    # Display current status
    display_vector_store_status()
    
    st.markdown("---")
    
    # File upload section
    st.header("📤 Upload Medical Documents")
    
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=['pdf'],
        accept_multiple_files=True,
        help="Upload medical PDF documents for processing"
    )
    
    if uploaded_files:
        st.write(f"**Selected files:** {len(uploaded_files)}")
        
        # Display file info
        for file in uploaded_files:
            file_size_mb = file.size / (1024 * 1024)
            st.write(f"• {file.name} ({file_size_mb:.1f} MB)")
        
        # Process button
        if st.button("🚀 Process Documents", type="primary"):
            with st.spinner("Processing documents... This may take a few minutes."):
                results = process_uploaded_files(uploaded_files)
                st.session_state.processing_status = results
                st.session_state.last_processing_time = datetime.now()
        
        # Display results
        if st.session_state.processing_status:
            st.markdown("---")
            st.header("📊 Processing Results")
            display_processing_results(st.session_state.processing_status)
    
    # Instructions
    st.markdown("---")
    st.header("💡 Instructions")
    
    instructions = """
    ### How to use this enhanced ingestion system:
    
    1. **Upload PDF Files**: Select one or more medical PDF documents
    2. **Processing**: Click "Process Documents" to extract text and visual content
    3. **Visual Enhancement**: System automatically extracts:
       - 🖼️ Medical diagrams and images
       - 📊 Tables and structured data
       - 📄 Page previews for context
    4. **Vector Storage**: Documents are stored in Qdrant for fast, accurate search
    5. **Ready to Chat**: Use the chat interface at http://localhost:8502
    
    ### ✨ Enhanced Features:
    - **Qdrant Vector Database**: Production-grade performance
    - **Advanced Embeddings**: Sentence Transformers for better accuracy
    - **Visual Content Extraction**: Medical diagrams and images
    - **Smart Chunking**: Optimized for medical documents
    - **Real-time Processing**: Live progress tracking
    """
    
    st.markdown(instructions)
    
    # Technical details
    with st.expander("🔧 Technical Details"):
        st.markdown("""
        **Vector Database**: Qdrant (Local file storage)
        **Embeddings**: Sentence Transformers (all-MiniLM-L6-v2)
        **Similarity Metric**: Cosine similarity
        **Visual Processing**: PyMuPDF + PIL
        **Storage**: Local filesystem with persistent data
        """)
    
    # Performance metrics
    if st.session_state.last_processing_time:
        st.markdown("---")
        st.info(f"**Last Processing**: {st.session_state.last_processing_time.strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    main()
