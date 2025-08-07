#!/bin/bash

# Medical RAG System - Docker Management Script
# Manages the complete Medical RAG system with Docker

GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${BLUE}🏥 Medical RAG System - Docker Management${NC}"
echo "=========================================="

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

# Function to check if Docker is running
check_docker() {
    if ! docker info >/dev/null 2>&1; then
        print_error "Docker is not running. Please start Docker and try again."
        exit 1
    fi
    print_success "Docker is running"
}

# Function to check if docker-compose is available
check_docker_compose() {
    if command -v docker-compose >/dev/null 2>&1; then
        DOCKER_COMPOSE_CMD="docker-compose"
    elif docker compose version >/dev/null 2>&1; then
        DOCKER_COMPOSE_CMD="docker compose"
    else
        print_error "Docker Compose is not available. Please install Docker Compose."
        exit 1
    fi
    print_success "Docker Compose is available: $DOCKER_COMPOSE_CMD"
}

# Function to start all services
start_all() {
    print_status "Starting all Medical RAG services..."
    check_docker
    check_docker_compose
    
    print_status "Building and starting containers..."
    $DOCKER_COMPOSE_CMD up -d --build
    
    print_status "Waiting for services to be ready..."
    sleep 10
    
    # Wait for Qdrant to be healthy
    print_status "Waiting for Qdrant to be ready..."
    timeout=60
    while [ $timeout -gt 0 ]; do
        if curl -s http://localhost:6333/health >/dev/null 2>&1; then
            print_success "Qdrant is ready!"
            break
        fi
        sleep 2
        timeout=$((timeout-2))
    done
    
    # Wait for Ollama to be healthy
    print_status "Waiting for Ollama to be ready..."
    timeout=60
    while [ $timeout -gt 0 ]; do
        if curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
            print_success "Ollama is ready!"
            break
        fi
        sleep 2
        timeout=$((timeout-2))
    done
    
    print_success "All services are starting up!"
    print_status "📁 Ingestion App: http://localhost:8501"
    print_status "💬 Chat App: http://localhost:8502"
    print_status "🔍 Qdrant Dashboard: http://localhost:6333/dashboard"
    print_status "🤖 Ollama API: http://localhost:11434"
    
    echo ""
    print_warning "Note: Model downloading may take several minutes on first run."
    print_status "Check model download progress with: $0 logs model-downloader"
}

# Function to stop all services
stop_all() {
    print_status "Stopping all Medical RAG services..."
    check_docker_compose
    $DOCKER_COMPOSE_CMD down
    print_success "All services stopped"
}

# Function to restart all services
restart_all() {
    print_status "Restarting all Medical RAG services..."
    stop_all
    sleep 5
    start_all
}

# Function to show status
show_status() {
    print_status "Medical RAG System Status:"
    check_docker_compose
    $DOCKER_COMPOSE_CMD ps
    
    echo ""
    print_status "Service Health Checks:"
    
    # Check Qdrant
    if curl -s http://localhost:6333/health >/dev/null 2>&1; then
        print_success "✅ Qdrant: Running and healthy"
    else
        print_error "❌ Qdrant: Not accessible"
    fi
    
    # Check Ollama
    if curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
        print_success "✅ Ollama: Running and healthy"
    else
        print_error "❌ Ollama: Not accessible"
    fi
    
    # Check Medical RAG App
    if curl -s http://localhost:8501 >/dev/null 2>&1; then
        print_success "✅ Medical RAG Apps: Running"
    else
        print_error "❌ Medical RAG Apps: Not accessible"
    fi
}

# Function to show logs
show_logs() {
    service=${1:-""}
    check_docker_compose
    
    if [ -z "$service" ]; then
        print_status "Showing logs for all services..."
        $DOCKER_COMPOSE_CMD logs -f
    else
        print_status "Showing logs for service: $service"
        $DOCKER_COMPOSE_CMD logs -f "$service"
    fi
}

# Function to clean up everything
cleanup() {
    print_warning "This will remove all containers, volumes, and data. Are you sure? (y/N)"
    read -r response
    if [[ "$response" =~ ^[Yy]$ ]]; then
        print_status "Cleaning up Medical RAG system..."
        check_docker_compose
        $DOCKER_COMPOSE_CMD down -v --remove-orphans
        docker system prune -f
        print_success "Cleanup completed"
    else
        print_status "Cleanup cancelled"
    fi
}

# Function to download models manually
download_models() {
    print_status "Downloading Ollama models manually..."
    check_docker_compose
    
    # Ensure Ollama is running
    if ! curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
        print_error "Ollama is not running. Please start services first."
        exit 1
    fi
    
    models=("nomic-embed-text" "llama3.2:latest" "mistral:7b")
    
    for model in "${models[@]}"; do
        print_status "Downloading model: $model"
        docker exec medical-rag-ollama ollama pull "$model"
    done
    
    print_success "All models downloaded!"
}

# Function to backup data
backup_data() {
    timestamp=$(date +%Y%m%d_%H%M%S)
    backup_dir="backup_$timestamp"
    
    print_status "Creating backup: $backup_dir"
    mkdir -p "$backup_dir"
    
    # Backup docker-compose and config
    cp docker-compose.yml "$backup_dir/"
    cp -r config "$backup_dir/" 2>/dev/null || true
    
    # Export Docker volumes
    docker run --rm -v medical-rag_qdrant_data:/data -v "$(pwd)/$backup_dir":/backup alpine tar czf /backup/qdrant_data.tar.gz -C /data .
    docker run --rm -v medical-rag_app_data:/data -v "$(pwd)/$backup_dir":/backup alpine tar czf /backup/app_data.tar.gz -C /data .
    
    print_success "Backup created: $backup_dir"
}

# Function to restore data
restore_data() {
    backup_dir=$1
    if [ -z "$backup_dir" ] || [ ! -d "$backup_dir" ]; then
        print_error "Please specify a valid backup directory"
        exit 1
    fi
    
    print_warning "This will overwrite current data. Are you sure? (y/N)"
    read -r response
    if [[ "$response" =~ ^[Yy]$ ]]; then
        print_status "Restoring from backup: $backup_dir"
        
        # Stop services
        stop_all
        
        # Restore volumes
        if [ -f "$backup_dir/qdrant_data.tar.gz" ]; then
            docker run --rm -v medical-rag_qdrant_data:/data -v "$(pwd)/$backup_dir":/backup alpine tar xzf /backup/qdrant_data.tar.gz -C /data
        fi
        
        if [ -f "$backup_dir/app_data.tar.gz" ]; then
            docker run --rm -v medical-rag_app_data:/data -v "$(pwd)/$backup_dir":/backup alpine tar xzf /backup/app_data.tar.gz -C /data
        fi
        
        print_success "Data restored from backup"
        print_status "Starting services..."
        start_all
    else
        print_status "Restore cancelled"
    fi
}

# Main menu
case "${1:-menu}" in
    "start")
        start_all
        ;;
    "stop")
        stop_all
        ;;
    "restart")
        restart_all
        ;;
    "status")
        show_status
        ;;
    "logs")
        show_logs "$2"
        ;;
    "cleanup")
        cleanup
        ;;
    "models")
        download_models
        ;;
    "backup")
        backup_data
        ;;
    "restore")
        restore_data "$2"
        ;;
    "menu"|*)
        echo "Medical RAG Docker Management"
        echo "Usage: $0 [command]"
        echo ""
        echo "Commands:"
        echo "  start     - Start all services"
        echo "  stop      - Stop all services"
        echo "  restart   - Restart all services"
        echo "  status    - Show service status"
        echo "  logs      - Show logs (optionally specify service)"
        echo "  models    - Download Ollama models manually"
        echo "  backup    - Create data backup"
        echo "  restore   - Restore from backup"
        echo "  cleanup   - Remove all containers and data"
        echo ""
        echo "Examples:"
        echo "  $0 start"
        echo "  $0 logs ollama"
        echo "  $0 restore backup_20231201_120000"
        ;;
esac
