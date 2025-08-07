# Medical RAG System

A comprehensive Retrieval-Augmented Generation (RAG) system specifically designed for medical documents. This system processes medical PDFs with mixed content (text, images, handwritten notes, tables) and enables intelligent querying through a chat interface.

## 🏥 Features

### Document Processing (`ingest_qdrant_app.py`)
- **Multi-Modal PDF Processing**: Extracts text, images, handwritten notes, and tables
- **Medical OCR**: PaddleOCR optimized for medical handwriting and prescriptions
- **Advanced Text Processing**: Medical terminology-aware chunking and preprocessing
- **Vector Storage**: Qdrant vector database with medical-specific metadata
- **Embedding Generation**: Ollama integration with nomic-embed-text model (768-dimensional)

### Chat Interface (`chat_app.py`)
- **Intelligent Retrieval**: Semantic search across processed documents using Qdrant
- **RAG Pipeline**: Context-aware response generation using Ollama models
- **Medical Domain Optimization**: Medical terminology recognition and context understanding
- **Cross-Document Search**: Find relationships and connections across multiple documents
- **Source Attribution**: Clear references to source documents and pages

## � Docker Setup (Recommended)

The system is fully containerized using Docker for easy deployment and consistency across environments.

### Prerequisites

- **Docker**: Version 20.10 or higher
- **Docker Compose**: Version 2.0 or higher

### Quick Start with Docker

1. **Clone the repository**:
   ```bash
   git clone <your-repo-url>
   cd RAG-medical
   ```

2. **Start the entire system**:
   ```bash
   docker-compose up -d
   ```

3. **Wait for initialization** (first run takes longer as it downloads models):
   ```bash
   # Monitor the startup process
   docker-compose logs -f medical-rag-app
   ```

4. **Access the applications**:
   - **Document Ingestion**: http://localhost:8501
   - **Chat Interface**: http://localhost:8502

### What Gets Started Automatically

The Docker setup includes:
- ✅ **Qdrant Vector Database** (port 6333) - For storing document embeddings
- ✅ **Ollama AI Models** (port 11434) - For embeddings and chat completion
  - `nomic-embed-text` (768-dimensional embeddings)
  - `llama3.2:latest` (3.2B parameter chat model)
- ✅ **Medical RAG Applications** (ports 8501-8502) - Document processing and chat interfaces

### Docker Management

```bash
# Start all services
docker-compose up -d

# Stop all services
docker-compose down

# View logs
docker-compose logs medical-rag-app
docker-compose logs qdrant
docker-compose logs ollama

# Restart specific service
docker-compose restart medical-rag-app

# Check service status
docker-compose ps
```

## 💻 Local Development Setup (Alternative)

If you prefer to run without Docker:

### Prerequisites

1. **Install Python Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Install and Setup Ollama**:
   ```bash
   # Install Ollama (macOS)
   curl -fsSL https://ollama.ai/install.sh | sh
   
   # Pull required models
   ollama pull nomic-embed-text
   ollama pull llama3.2:latest
   ```

3. **Install Qdrant** (local):
   ```bash
   # Using Docker
   docker run -p 6333:6333 qdrant/qdrant:v1.9.1
   
   # Or install locally (see Qdrant documentation)
   ```

### Running Locally

1. **Start Qdrant and Ollama services**

2. **Start Document Ingestion**:
   ```bash
   streamlit run ingest_qdrant_app.py
   ```

3. **Start Chat Interface** (in a new terminal):
   ```bash
   streamlit run chat_app.py
   ```

## 📋 System Requirements

### Hardware
- **CPU**: Multi-core processor (4+ cores recommended)
- **Memory**: 8GB RAM minimum (16GB recommended for Docker)
- **Storage**: 15GB free space for Docker images and models
- **GPU**: Not required (CPU-optimized)

### Software
- **Docker**: Latest version with Docker Compose
- **Operating System**: macOS, Linux, or Windows with Docker support

## 🏃‍♂️ Usage Guide

### 1. Document Ingestion

1. **Access the ingestion interface**: http://localhost:8501
2. **Upload PDF files**: Use the file uploader to select medical documents
3. **Configure processing**: Adjust settings in the sidebar if needed
4. **Process documents**: Click "Process Documents" and monitor progress
5. **Review results**: Check processing statistics and extracted content

### 2. Querying Documents

1. **Access the chat interface**: http://localhost:8502
2. **Verify system status**: Check that documents are loaded and Ollama is connected
3. **Ask questions**: Use the chat interface to query your documents
4. **Review sources**: Check source attributions and document references

### Example Queries
- "What are the patient's vital signs?"
- "What medications is the patient taking?"
- "What was the primary diagnosis?"
- "Are there any allergies mentioned?"
- "What procedures were performed?"
- "Summarize the key findings from this medical report"

## 📁 Project Structure

```
RAG-medical/
├── ingest_qdrant_app.py      # Document ingestion Streamlit app
├── chat_app.py               # Chat interface Streamlit app
├── requirements.txt          # Python dependencies
├── docker-compose.yml        # Docker services configuration
├── Dockerfile               # Application container definition
├── docker-entrypoint.sh     # Container startup script
├── README.md                # This file
├── config/
│   └── settings.py          # Configuration and model settings
├── utils/
│   ├── pdf_processor.py     # PDF processing utilities
│   ├── ocr_handler.py       # OCR and handwriting recognition
│   ├── embeddings.py        # Embedding generation
│   ├── qdrant_store.py      # Qdrant vector database operations
│   └── visual_content.py    # Image and table processing
├── tests/
│   └── test_system.py       # Testing suite
├── data/                    # Document storage (Docker volume)
│   ├── visual_content/      # Extracted images and tables
│   └── qdrant_db/          # Local Qdrant storage (if not using Docker)
└── logs/                   # Application logs (Docker volume)
```

## 🔧 Configuration

The system is configured through `config/settings.py`:

### Key Configuration Options
- **Qdrant Settings**: Vector database configuration
- **Ollama Models**: Embedding and chat model selection
- **PDF Processing**: Chunk size, overlap, OCR settings
- **Medical Domain**: Terminology handling and processing
- **Performance**: Batch sizes, parallel processing

### Environment Variables (Docker)
```bash
QDRANT_HOST=qdrant          # Qdrant server hostname
QDRANT_PORT=6333            # Qdrant server port
QDRANT_URL=http://qdrant:6333  # Full Qdrant URL
OLLAMA_HOST=ollama          # Ollama server hostname
OLLAMA_PORT=11434           # Ollama server port
OLLAMA_BASE_URL=http://ollama:11434  # Full Ollama URL
```

## 🔍 Features in Detail

### Multi-Modal PDF Processing
- **Text Extraction**: PyMuPDF and pdfplumber for optimal text extraction
- **Image Processing**: Automatic image extraction and OCR with PaddleOCR
- **Table Recognition**: Advanced table extraction and processing
- **Visual Content Management**: Preview generation and organization

### Vector Database (Qdrant)
- **High Performance**: Optimized vector similarity search
- **Scalable**: Handles large document collections efficiently
- **Persistent**: Data survives container restarts
- **Metadata Support**: Rich document metadata and filtering

### Advanced RAG Pipeline
- **Semantic Search**: 768-dimensional vector similarity search
- **Context Assembly**: Intelligent context window management
- **Response Generation**: Medical-aware response generation with Ollama
- **Source Attribution**: Precise citation of source documents and pages

## 🛠️ Troubleshooting

### Docker Issues

#### 1. Containers Won't Start
```bash
# Check Docker status
docker --version
docker-compose --version

# Check for port conflicts
netstat -an | grep 8501
netstat -an | grep 8502
netstat -an | grep 6333
netstat -an | grep 11434

# Restart Docker services
docker-compose down
docker-compose up -d
```

#### 2. Models Not Downloading
```bash
# Check Ollama container logs
docker logs medical-rag-ollama

# Manually pull models
docker exec medical-rag-ollama ollama pull nomic-embed-text
docker exec medical-rag-ollama ollama pull llama3.2:latest
```

#### 3. Database Connection Issues
```bash
# Check Qdrant status
curl http://localhost:6333/health

# Check application logs
docker logs medical-rag-app

# Restart application container
docker-compose restart medical-rag-app
```

### Application Issues

#### 1. Document Processing Fails
- Check that uploaded files are valid PDFs
- Monitor memory usage (large PDFs require more RAM)
- Check application logs for specific errors

#### 2. Chat Responses Are Poor
- Ensure documents have been processed successfully
- Check that the vector database contains data
- Verify Ollama models are loaded properly

#### 3. Slow Performance
- Monitor Docker container resource usage
- Consider increasing Docker memory allocation
- Check if running on sufficient hardware

## 📊 Monitoring and Logs

### Container Health
```bash
# Check all container status
docker-compose ps

# Monitor resource usage
docker stats

# Check container health
docker exec medical-rag-app curl -f http://localhost:8501
docker exec medical-rag-app curl -f http://localhost:8502
```

### Application Logs
```bash
# Application logs
docker logs medical-rag-app

# Qdrant logs
docker logs medical-rag-qdrant

# Ollama logs
docker logs medical-rag-ollama

# Follow logs in real-time
docker-compose logs -f medical-rag-app
```

### Database Status
```bash
# Check Qdrant collections
curl -s http://localhost:6333/collections | python3 -m json.tool

# Check collection details
curl -s http://localhost:6333/collections/medical_documents | python3 -m json.tool

# Check Ollama models
curl -s http://localhost:11434/api/tags | python3 -m json.tool
```

## 🔒 Security and Privacy

### Data Privacy
- **Local Processing**: All data processing happens locally
- **No External APIs**: No data sent to external services
- **Container Isolation**: Applications run in isolated containers
- **Volume Persistence**: Data persisted in Docker volumes

### Production Considerations
- Use environment variables for sensitive configuration
- Implement proper access controls
- Consider HTTPS for web interfaces
- Regular security updates for base images

## 🚀 Advanced Configuration

### Custom Models
To use different Ollama models, update `config/settings.py`:
```python
OLLAMA_CONFIG = {
    "embedding_model": "your-custom-embedding-model",
    "chat_model": "your-custom-chat-model"
}
```

### Performance Tuning
```python
# In config/settings.py
QDRANT_CONFIG = {
    "vector_size": 768,  # Match your embedding model
    "batch_size": 100,   # Adjust based on memory
}

PDF_PROCESSING_CONFIG = {
    "chunk_size": 1000,   # Larger chunks for better context
    "chunk_overlap": 200, # Overlap for continuity
}
```

### Development Mode
For development with auto-reload:
```bash
# Run without Docker
pip install -r requirements.txt
streamlit run ingest_qdrant_app.py --server.runOnSave true
```

## 🧪 Testing

### Quick System Test
```bash
# Test all services are running
curl http://localhost:8501  # Should return Streamlit app
curl http://localhost:8502  # Should return Streamlit app
curl http://localhost:6333  # Should return Qdrant info
curl http://localhost:11434/api/tags  # Should return Ollama models
```

### Processing Test
1. Upload a test PDF through http://localhost:8501
2. Process the document
3. Check the chat interface at http://localhost:8502
4. Ask a question about the uploaded document

## 📈 Roadmap

### Planned Features
- [ ] Support for DICOM medical images
- [ ] Integration with medical coding systems (ICD-10, CPT)
- [ ] Advanced patient timeline reconstruction
- [ ] Multi-language medical document support
- [ ] REST API endpoints
- [ ] Mobile-responsive interface

### Technical Improvements
- [ ] Kubernetes deployment manifests
- [ ] Distributed vector database setup
- [ ] Model fine-tuning capabilities
- [ ] Advanced monitoring and alerting

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Test your changes with Docker
4. Submit a pull request

## 📝 License

This project is licensed under the MIT License.

## 🙋‍♂️ Support

For questions and issues:

1. **Check the troubleshooting guide** above
2. **Review Docker logs** for specific errors
3. **Verify system requirements** are met
4. **Create an issue** with detailed information

---

Built with ❤️ for the medical community to improve document accessibility and information retrieval using modern containerized AI infrastructure.
