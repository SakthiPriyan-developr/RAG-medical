#!/bin/bash

# Docker startup script for Medical RAG applications
set -e

echo "🏥 Starting Medical RAG Applications in Docker..."

# Function to wait for service
wait_for_service() {
    local host=$1
    local port=$2
    local service_name=$3
    local max_attempts=30
    local attempt=1
    
    echo "Waiting for $service_name at $host:$port..."
    
    while [ $attempt -le $max_attempts ]; do
        if curl -s "$host:$port" >/dev/null 2>&1 || curl -s "http://$host:$port" >/dev/null 2>&1; then
            echo "✅ $service_name is ready!"
            return 0
        fi
        
        echo "⏳ Attempt $attempt/$max_attempts - $service_name not ready yet..."
        sleep 5
        attempt=$((attempt + 1))
    done
    
    echo "❌ $service_name failed to become ready after $max_attempts attempts"
    return 1
}

# Wait for dependencies
echo "🔄 Waiting for dependencies..."

# Wait for Qdrant
wait_for_service "${QDRANT_HOST:-qdrant}" "${QDRANT_PORT:-6333}" "Qdrant"

# Wait for Ollama
wait_for_service "${OLLAMA_HOST:-ollama}" "${OLLAMA_PORT:-11434}" "Ollama"

echo "🚀 All dependencies are ready!"

# Create necessary directories
mkdir -p /app/data/qdrant_db /app/data/visual_content/{images,previews,tables} /app/logs

# Set proper permissions
chmod -R 755 /app/data /app/logs

# Start applications
echo "🚀 Starting Medical RAG Applications..."

# Start ingestion app in background
echo "🔄 Starting Document Ingestion App on port 8501..."
streamlit run ingest_qdrant_app.py \
    --server.port 8501 \
    --server.address 0.0.0.0 \
    --server.headless true \
    --server.enableCORS false \
    --server.enableXsrfProtection false \
    --browser.gatherUsageStats false &

INGEST_PID=$!
echo "✅ Document Ingestion App started with PID: $INGEST_PID"

# Wait a moment for first app to start
sleep 5

# Start chat app in background
echo "🔄 Starting Chat Interface App on port 8502..."
streamlit run chat_app.py \
    --server.port 8502 \
    --server.address 0.0.0.0 \
    --server.headless true \
    --server.enableCORS false \
    --server.enableXsrfProtection false \
    --browser.gatherUsageStats false &

CHAT_PID=$!
echo "✅ Chat Interface App started with PID: $CHAT_PID"

# Function to handle shutdown
cleanup() {
    echo ""
    echo "🛑 Shutting down applications..."
    
    if [ "$INGEST_PID" != "1" ]; then
        kill $INGEST_PID 2>/dev/null || true
    fi
    
    if [ "$CHAT_PID" != "1" ]; then
        kill $CHAT_PID 2>/dev/null || true
    fi
    
    echo "✅ Applications stopped"
    exit 0
}

# Set up signal handlers
trap cleanup SIGTERM SIGINT

echo ""
echo "🎉 Medical RAG System is running!"
echo "📁 Document Ingestion: http://localhost:8501"
echo "💬 Chat Interface: http://localhost:8502"
echo ""
echo "Press Ctrl+C to stop..."

# Wait for both processes
wait
