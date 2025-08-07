#!/bin/bash

# Medical RAG System - App Manager
# Manages both ingestion and chat applications

GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${BLUE}🏥 Medical RAG System - Enhanced with Qdrant${NC}"
echo "=================================="

# Function to stop all Streamlit processes
stop_all() {
    echo "Stopping all Streamlit processes..."
    pkill -f streamlit 2>/dev/null
    sleep 2
}

# Function to start ingestion app
start_ingestion() {
    echo -e "${GREEN}Starting Enhanced Ingestion App...${NC}"
    stop_all
    source .venv/bin/activate && streamlit run ingest_qdrant_app.py --server.port 8501 &
    echo "📁 Ingestion App: http://localhost:8501"
}

# Function to start chat app  
start_chat() {
    echo -e "${GREEN}Starting Enhanced Chat App...${NC}"
    stop_all
    source .venv/bin/activate && streamlit run chat_app.py --server.port 8502 &
    echo "💬 Chat App: http://localhost:8502"
}

# Function to start both (with warning)
start_both() {
    echo -e "${RED}⚠️  Warning: Running both apps simultaneously may cause database conflicts${NC}"
    echo -e "${GREEN}Starting both apps...${NC}"
    stop_all
    source .venv/bin/activate && streamlit run ingest_qdrant_app.py --server.port 8501 &
    sleep 3
    source .venv/bin/activate && streamlit run chat_app.py --server.port 8502 &
    echo "📁 Ingestion App: http://localhost:8501"
    echo "💬 Chat App: http://localhost:8502"
}

# Main menu
echo "Choose an option:"
echo "1. 📁 Start Ingestion App (Upload & Process Documents)"
echo "2. 💬 Start Chat App (Query Documents)" 
echo "3. 🔄 Start Both Apps (May have conflicts)"
echo "4. ⛔ Stop All Apps"
echo "5. 🔍 Show App Status"
echo "6. 🐳 Start Docker System (Recommended)"
echo "7. 🐳 Stop Docker System"
echo "8. 🐳 Docker System Status"

read -p "Enter your choice (1-8): " choice

case $choice in
    1)
        start_ingestion
        ;;
    2)
        start_chat
        ;;
    3)
        start_both
        ;;
    4)
        stop_all
        echo "All apps stopped."
        ;;
    5)
        echo "Checking app status..."
        if pgrep -f "ingest_qdrant_app" > /dev/null; then
            echo "✅ Ingestion App is running on port 8501"
        else
            echo "❌ Ingestion App is not running"
        fi
        
        if pgrep -f "chat_app" > /dev/null; then
            echo "✅ Chat App is running on port 8502"
        else
            echo "❌ Chat App is not running"
        fi
        ;;
    6)
        echo -e "${GREEN}Starting Docker System...${NC}"
        if [ -f "docker-manage.sh" ]; then
            ./docker-manage.sh start
        else
            echo -e "${RED}docker-manage.sh not found. Please ensure you're in the correct directory.${NC}"
        fi
        ;;
    7)
        echo -e "${GREEN}Stopping Docker System...${NC}"
        if [ -f "docker-manage.sh" ]; then
            ./docker-manage.sh stop
        else
            echo -e "${RED}docker-manage.sh not found.${NC}"
        fi
        ;;
    8)
        echo -e "${GREEN}Docker System Status...${NC}"
        if [ -f "docker-manage.sh" ]; then
            ./docker-manage.sh status
        else
            echo -e "${RED}docker-manage.sh not found.${NC}"
        fi
        ;;
    *)
        echo "Invalid choice"
        ;;
esac
