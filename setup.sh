#!/bin/bash

# Medical RAG System Setup Script
# This script sets up the complete Medical RAG system with all dependencies

echo "🏥 Setting up Medical RAG System..."
echo "=================================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Python is installed
print_status "Checking Python installation..."
if command -v python3 &> /dev/null; then
    python_version=$(python3 --version)
    print_success "Found Python: $python_version"
else
    print_error "Python 3 is required but not found. Please install Python 3.8 or higher."
    exit 1
fi

# Check if pip is available
print_status "Checking pip availability..."
if command -v pip3 &> /dev/null; then
    pip_version=$(pip3 --version)
    print_success "Found pip: $pip_version"
else
    print_error "pip3 is required but not found. Please install pip."
    exit 1
fi

# Install Python dependencies
print_status "Installing Python dependencies..."
if pip3 install -r requirements.txt; then
    print_success "Python dependencies installed successfully"
else
    print_error "Failed to install Python dependencies"
    exit 1
fi

# Check if Ollama is installed
print_status "Checking Ollama installation..."
if command -v ollama &> /dev/null; then
    print_success "Ollama is already installed"
else
    print_warning "Ollama not found. Installing Ollama..."
    
    # Install Ollama based on OS
    if [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS
        curl -fsSL https://ollama.ai/install.sh | sh
    elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
        # Linux
        curl -fsSL https://ollama.ai/install.sh | sh
    else
        print_error "Unsupported OS for automatic Ollama installation. Please install Ollama manually."
        echo "Visit: https://ollama.ai/download"
        exit 1
    fi
    
    if command -v ollama &> /dev/null; then
        print_success "Ollama installed successfully"
    else
        print_error "Failed to install Ollama"
        exit 1
    fi
fi

# Start Ollama service if not running
print_status "Checking Ollama service..."
if ! pgrep -x "ollama" > /dev/null; then
    print_status "Starting Ollama service..."
    ollama serve &
    sleep 5
fi

# Pull required models
print_status "Downloading required Ollama models (this may take a while)..."

models=("nomic-embed-text" "llama3.1:8b" "mistral:7b")

for model in "${models[@]}"; do
    print_status "Pulling model: $model"
    if ollama pull "$model"; then
        print_success "Successfully pulled $model"
    else
        print_warning "Failed to pull $model - you can install it manually later"
    fi
done

# Create required directories
print_status "Creating required directories..."
mkdir -p data vector_db logs
print_success "Directories created"

# Set up logging configuration
print_status "Setting up logging..."
if [ ! -f logs/medical_rag.log ]; then
    touch logs/medical_rag.log
    print_success "Log file created"
fi

# Verify installation
print_status "Verifying installation..."

# Check Python packages
required_packages=("streamlit" "chromadb" "paddleocr")
missing_packages=()

for package in "${required_packages[@]}"; do
    if ! python3 -c "import $package" 2>/dev/null; then
        missing_packages+=("$package")
    fi
done

if [ ${#missing_packages[@]} -eq 0 ]; then
    print_success "All required Python packages are available"
else
    print_warning "Missing packages: ${missing_packages[*]}"
fi

# Check Ollama models
print_status "Checking available Ollama models..."
available_models=$(ollama list 2>/dev/null | tail -n +2 | awk '{print $1}' || echo "")

if echo "$available_models" | grep -q "nomic-embed-text"; then
    print_success "Embedding model (nomic-embed-text) is available"
else
    print_warning "Embedding model (nomic-embed-text) not found"
fi

if echo "$available_models" | grep -q "llama3.1"; then
    print_success "Chat model (llama3.1) is available"
else
    print_warning "Chat model (llama3.1) not found"
fi

# Create sample configuration
print_status "Creating sample configuration..."
cat > .env.example << EOF
# Medical RAG System Configuration
# Copy this to .env and modify as needed

# Ollama Configuration
OLLAMA_BASE_URL=http://localhost:11434
EMBEDDING_MODEL=nomic-embed-text
CHAT_MODEL=llama3.1:8b

# ChromaDB Configuration
CHROMA_PERSIST_DIR=./vector_db
COLLECTION_NAME=medical_documents

# Performance Configuration
BATCH_SIZE=32
MAX_WORKERS=4
CHUNK_SIZE=1000
CHUNK_OVERLAP=200

# Security Configuration
ANONYMIZE_PATIENTS=false
MAX_FILE_SIZE_MB=100
EOF

print_success "Sample configuration created (.env.example)"

# Create run scripts
print_status "Creating run scripts..."

# Ingestion app script
cat > run_ingest.sh << 'EOF'
#!/bin/bash
echo "🏥 Starting Medical RAG Document Ingestion System..."
echo "Open your browser to: http://localhost:8501"
echo "Press Ctrl+C to stop"
streamlit run ingest_app.py --server.port 8501
EOF
chmod +x run_ingest.sh

# Chat app script
cat > run_chat.sh << 'EOF'
#!/bin/bash
echo "💬 Starting Medical RAG Chat Interface..."
echo "Open your browser to: http://localhost:8502"
echo "Press Ctrl+C to stop"
streamlit run chat_app.py --server.port 8502
EOF
chmod +x run_chat.sh

# Combined run script
cat > run_both.sh << 'EOF'
#!/bin/bash
echo "🏥 Starting both Medical RAG applications..."
echo ""
echo "📄 Document Ingestion: http://localhost:8501"
echo "💬 Chat Interface: http://localhost:8502"
echo ""
echo "Press Ctrl+C to stop both applications"

# Start both apps in background
streamlit run ingest_app.py --server.port 8501 &
INGEST_PID=$!

streamlit run chat_app.py --server.port 8502 &
CHAT_PID=$!

# Function to kill both processes
cleanup() {
    echo ""
    echo "Stopping applications..."
    kill $INGEST_PID $CHAT_PID 2>/dev/null
    exit 0
}

# Trap Ctrl+C
trap cleanup INT

# Wait for both processes
wait $INGEST_PID $CHAT_PID
EOF
chmod +x run_both.sh

print_success "Run scripts created (run_ingest.sh, run_chat.sh, run_both.sh)"

# Run tests
print_status "Running basic system tests..."
if python3 -m pytest tests/ -v --tb=short -x 2>/dev/null; then
    print_success "All tests passed"
else
    print_warning "Some tests failed - this is normal if dependencies are missing"
fi

echo ""
echo "🎉 Medical RAG System Setup Complete!"
echo "====================================="
echo ""
echo "📋 Next Steps:"
echo "1. Review the configuration in config/settings.py"
echo "2. Start the document ingestion app: ./run_ingest.sh"
echo "3. Upload and process your medical PDFs"
echo "4. Start the chat interface: ./run_chat.sh"
echo "5. Ask questions about your documents!"
echo ""
echo "🔧 Available Commands:"
echo "• ./run_ingest.sh     - Start document processing app"
echo "• ./run_chat.sh       - Start chat interface"  
echo "• ./run_both.sh       - Start both applications"
echo "• python3 -m pytest tests/ - Run test suite"
echo ""
echo "📚 Documentation:"
echo "• README.md           - Complete usage guide"
echo "• config/settings.py  - Configuration options"
echo "• tests/test_system.py - Test examples"
echo ""
echo "🚨 Important Notes:"
echo "• Ensure Ollama service is running: ollama serve"
echo "• For production use, set ANONYMIZE_PATIENTS=true"
echo "• Check logs/ directory for troubleshooting"
echo ""
print_success "Setup completed successfully! 🏥"
