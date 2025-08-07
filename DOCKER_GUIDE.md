# Medical RAG System - Docker Setup Guide

This guide will help you run the complete Medical RAG system using Docker containers.

## 🐳 Prerequisites

1. **Docker**: Install Docker Desktop for your platform
   - macOS: https://docs.docker.com/docker-for-mac/install/
   - Windows: https://docs.docker.com/docker-for-windows/install/
   - Linux: https://docs.docker.com/engine/install/

2. **Docker Compose**: Usually included with Docker Desktop
   - Verify with: `docker-compose --version` or `docker compose version`

3. **System Requirements**:
   - RAM: 16GB+ recommended (for Ollama models)
   - Storage: 20GB+ free space
   - CPU: Multi-core processor

## 🚀 Quick Start

### 1. Clone and Setup
```bash
git clone <your-repo>
cd RAG-medical
```

### 2. Start All Services
```bash
# Make the management script executable
chmod +x docker-manage.sh

# Start all services (first run will download models - may take 10-30 minutes)
./docker-manage.sh start
```

### 3. Access Applications
- **Document Ingestion**: http://localhost:8501
- **Chat Interface**: http://localhost:8502
- **Qdrant Dashboard**: http://localhost:6333/dashboard
- **Ollama API**: http://localhost:11434

## 📋 Service Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│                 │    │                 │    │                 │
│  Medical RAG    │    │     Qdrant      │    │     Ollama      │
│   Application   │◄──►│ Vector Database │    │   AI Models     │
│                 │    │                 │    │                 │
│  Port: 8501-2   │    │   Port: 6333    │    │  Port: 11434    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

### Services Description

1. **Qdrant** (`qdrant`): Vector database for document embeddings
2. **Ollama** (`ollama`): Local AI model serving
3. **Medical RAG App** (`medical-rag-app`): Main application with both interfaces
4. **Model Downloader** (`model-downloader`): One-time model download service

## 🔧 Management Commands

Use the `docker-manage.sh` script for easy management:

```bash
# Start all services
./docker-manage.sh start

# Stop all services
./docker-manage.sh stop

# Restart all services
./docker-manage.sh restart

# Show service status
./docker-manage.sh status

# View logs (all services)
./docker-manage.sh logs

# View logs for specific service
./docker-manage.sh logs ollama
./docker-manage.sh logs qdrant
./docker-manage.sh logs medical-rag-app

# Download models manually (if auto-download fails)
./docker-manage.sh models

# Create backup
./docker-manage.sh backup

# Restore from backup
./docker-manage.sh restore backup_20231201_120000

# Clean up everything (removes all data!)
./docker-manage.sh cleanup
```

## 🎯 First-Time Setup

### 1. Wait for Model Downloads
On first run, Ollama models need to be downloaded:
- `nomic-embed-text` (~300MB) - for embeddings
- `llama3.2:latest` (~2GB) - for chat
- `mistral:7b` (~4GB) - alternative chat model

Monitor progress:
```bash
./docker-manage.sh logs model-downloader
```

### 2. Verify Services
Check that all services are healthy:
```bash
./docker-manage.sh status
```

You should see:
- ✅ Qdrant: Running and healthy
- ✅ Ollama: Running and healthy
- ✅ Medical RAG Apps: Running

### 3. Test Document Processing
1. Go to http://localhost:8501
2. Upload a PDF document
3. Click "Process Documents"
4. Check the processing results

### 4. Test Chat Interface
1. Go to http://localhost:8502
2. Verify system status shows documents loaded
3. Ask a question about your documents

## 🔧 Configuration

### Environment Variables
Edit `.env.docker` or modify `docker-compose.yml`:

```bash
# Qdrant Configuration
QDRANT_HOST=qdrant
QDRANT_PORT=6333

# Ollama Configuration
OLLAMA_HOST=ollama
OLLAMA_PORT=11434
OLLAMA_BASE_URL=http://ollama:11434

# Performance Settings
BATCH_SIZE=32
MAX_WORKERS=4
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
```

### Custom Models
To use different Ollama models, edit `docker-compose.yml`:

```yaml
# In model-downloader service
command: >
  bash -c "
    ollama pull your-custom-embedding-model &&
    ollama pull your-custom-chat-model &&
    echo 'Custom models downloaded!'
  "
```

Then update `config/settings.py`:
```python
OLLAMA_CONFIG = {
    "embedding_model": "your-custom-embedding-model",
    "default_chat_model": "your-custom-chat-model",
    # ...
}
```

## 📊 Monitoring and Logs

### View Real-time Logs
```bash
# All services
./docker-manage.sh logs

# Specific service
./docker-manage.sh logs ollama
./docker-manage.sh logs qdrant
./docker-manage.sh logs medical-rag-app
```

### Check Resource Usage
```bash
# Container stats
docker stats

# Disk usage
docker system df

# Volume usage
docker volume ls
docker volume inspect medical-rag_qdrant_data
```

### Health Checks
```bash
# Quick health check
curl http://localhost:6333/health     # Qdrant
curl http://localhost:11434/api/tags  # Ollama
curl http://localhost:8501/_stcore/health  # Streamlit

# Detailed status
./docker-manage.sh status
```

## 🗃️ Data Management

### Persistent Data
Docker volumes store persistent data:
- `medical-rag_qdrant_data`: Vector database
- `medical-rag_ollama_data`: Downloaded models
- `medical-rag_app_data`: Uploaded documents
- `medical-rag_app_logs`: Application logs

### Backup and Restore
```bash
# Create backup
./docker-manage.sh backup

# Restore from backup
./docker-manage.sh restore backup_YYYYMMDD_HHMMSS

# Manual volume backup
docker run --rm -v medical-rag_qdrant_data:/data -v $(pwd):/backup alpine tar czf /backup/qdrant_backup.tar.gz -C /data .
```

## 🐛 Troubleshooting

### Common Issues

#### 1. Services Won't Start
```bash
# Check Docker is running
docker info

# Check logs
./docker-manage.sh logs

# Restart everything
./docker-manage.sh restart
```

#### 2. Models Not Downloading
```bash
# Check Ollama logs
./docker-manage.sh logs ollama

# Download manually
./docker-manage.sh models

# Check available models
docker exec medical-rag-ollama ollama list
```

#### 3. Out of Memory
```bash
# Check resource usage
docker stats

# Increase Docker memory limit in Docker Desktop settings
# Or use smaller models
```

#### 4. Port Conflicts
```bash
# Check what's using ports
lsof -i :8501
lsof -i :8502
lsof -i :6333
lsof -i :11434

# Stop conflicting services or change ports in docker-compose.yml
```

#### 5. Permission Issues
```bash
# Fix volume permissions
docker run --rm -v medical-rag_app_data:/data alpine chmod -R 755 /data
```

### Reset Everything
If you need to start fresh:
```bash
# Warning: This deletes all data!
./docker-manage.sh cleanup
./docker-manage.sh start
```

## 🚀 Production Deployment

### Security Considerations
1. **Enable patient anonymization**:
   ```bash
   export ANONYMIZE_PATIENTS=true
   ```

2. **Use secrets for API keys**:
   ```yaml
   # In docker-compose.yml
   secrets:
     - qdrant_api_key
   ```

3. **Enable HTTPS** with reverse proxy (nginx, traefik)

4. **Restrict network access**:
   ```yaml
   # In docker-compose.yml
   networks:
     medical-rag-internal:
       internal: true
   ```

### Performance Optimization
1. **Use GPU for Ollama** (if available):
   ```yaml
   # In docker-compose.yml
   deploy:
     resources:
       reservations:
         devices:
           - driver: nvidia
             count: 1
             capabilities: [gpu]
   ```

2. **Tune memory settings**:
   ```yaml
   deploy:
     resources:
       limits:
         memory: 8G
       reservations:
         memory: 4G
   ```

3. **Use SSD storage** for better performance

## 📞 Support

### Getting Help
1. Check logs: `./docker-manage.sh logs`
2. Verify status: `./docker-manage.sh status`
3. Check Docker resources: `docker stats`
4. Review this guide and troubleshooting section

### Useful Commands
```bash
# Enter container for debugging
docker exec -it medical-rag-app bash
docker exec -it medical-rag-ollama bash

# View container details
docker inspect medical-rag-app

# Check network connectivity
docker exec medical-rag-app ping qdrant
docker exec medical-rag-app ping ollama
```

---

🏥 **Medical RAG System** - Dockerized for easy deployment and scalability!
