# PRISM Docker Deployment Guide

This directory contains production-ready Docker configuration for deploying PRISM in containerized environments.

## Quick Start

### Prerequisites

1. **Docker Engine** (version 20.10+)
   ```bash
   docker --version
   ```

2. **NVIDIA Docker Runtime** (for GPU support)
   ```bash
   docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi
   ```

3. **Docker Compose** (optional, version 2.0+)
   ```bash
   docker-compose --version
   ```

### Build and Run (Single Command)

```bash
# From project root
docker-compose -f docker/docker-compose.yml up -d

# Access at http://localhost:8080
```

---

## Detailed Usage

### Building the Image

```bash
# Standard build (includes model download during build)
docker build -t prism:latest -f docker/Dockerfile .

# Fast build (skip model download, models will download at runtime)
docker build --target application -t prism:latest -f docker/Dockerfile .

# Build with custom tag
docker build -t prism:v2.0 -f docker/Dockerfile .
```

**Build Arguments:**
- None currently, configuration via environment variables at runtime

**Image Layers:**
1. Base: CUDA runtime + Python 3.11 + system dependencies
2. Dependencies: Python packages from requirements.txt
3. Application: PRISM source code
4. Models: Pretrained model weights (RIFE, TotalSegmentator, KiTS21)
5. Final: Production configuration with non-root user

---

### Running the Container

#### Basic Run

```bash
docker run --gpus all -p 8080:8080 prism:latest
```

#### With Volume Mounts

```bash
docker run --gpus all \
  -p 8080:8080 \
  -v $(pwd)/data:/data \
  -v /mnt/dicom_studies:/dicom:ro \
  --name prism \
  prism:latest
```

#### With Environment Configuration

```bash
docker run --gpus all \
  -p 8080:8080 \
  -e PRISM_GPU_DEVICE=0 \
  -e PRISM_LOG_LEVEL=DEBUG \
  -e PRISM_DEFAULT_SPACING=1.0 \
  -v $(pwd)/data:/data \
  --name prism \
  prism:latest
```

#### Daemon Mode (Background)

```bash
docker run -d --gpus all \
  -p 8080:8080 \
  -v $(pwd)/data:/data \
  --restart unless-stopped \
  --name prism \
  prism:latest

# View logs
docker logs -f prism
```

---

## Docker Compose

### Starting Services

```bash
# Start in background
docker-compose -f docker/docker-compose.yml up -d

# Start in foreground (see logs)
docker-compose -f docker/docker-compose.yml up

# Start specific service
docker-compose -f docker/docker-compose.yml up prism
```

### Managing Services

```bash
# View logs
docker-compose -f docker/docker-compose.yml logs -f

# View logs for specific service
docker-compose -f docker/docker-compose.yml logs -f prism

# Stop services
docker-compose -f docker/docker-compose.yml stop

# Stop and remove containers
docker-compose -f docker/docker-compose.yml down

# Stop and remove containers + volumes
docker-compose -f docker/docker-compose.yml down -v
```

### Rebuilding

```bash
# Rebuild and restart
docker-compose -f docker/docker-compose.yml up -d --build

# Force rebuild without cache
docker-compose -f docker/docker-compose.yml build --no-cache
```

---

## Configuration

### Environment Variables

Set in `.env` file at project root or in `docker-compose.yml`:

```bash
# Server
PRISM_HOST=0.0.0.0
PRISM_PORT=8080
PRISM_LOG_LEVEL=INFO

# GPU
PRISM_GPU_DEVICE=0
PRISM_GPU_MEMORY_FRACTION=0.9

# Paths
PRISM_DATA_DIR=/data
PRISM_MODEL_DIR=/data/models
PRISM_DICOM_ROOT_PATHS=/dicom

# Pipeline
PRISM_DEFAULT_SPACING=1.0
PRISM_INTERPOLATION_MODEL=rife
PRISM_SEGMENTATION_MODEL=totalsegmentator
```

### Volume Mounts

The container expects these mount points:

| Container Path | Purpose | Recommended Host Path |
|----------------|---------|----------------------|
| `/data` | Application data (studies, cache, logs) | `./data` |
| `/dicom` | DICOM studies (read-only) | `/mnt/imaging_data` |
| `/data/logs` | Application logs | `./logs` (optional) |

**Example `.env` for Docker Compose:**
```bash
PRISM_PORT=8080
PRISM_GPU_DEVICE=0
PRISM_DICOM_HOST_PATH=/mnt/imaging_data
PRISM_DATA_HOST_PATH=./data
PRISM_LOG_HOST_PATH=./logs
```

---

## GPU Configuration

### Single GPU

```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: 1
          capabilities: [gpu]
```

### Multiple GPUs

```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: all  # or specific count like 2
          capabilities: [gpu]
```

### Specific GPU Selection

```bash
# Via environment variable
docker run --gpus all \
  -e PRISM_GPU_DEVICE=1 \
  prism:latest

# Via docker --gpus flag
docker run --gpus '"device=1"' prism:latest
```

### CPU-Only Mode

```bash
# Remove --gpus flag and set environment variable
docker run \
  -e PRISM_FORCE_CPU=true \
  prism:latest
```

---

## Health Checks

The container includes a built-in health check:

```dockerfile
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1
```

**Check container health:**
```bash
docker ps
# Look for "healthy" in STATUS column

# Detailed health status
docker inspect --format='{{json .State.Health}}' prism | jq
```

---

## Resource Limits

### CPU and Memory

Set in `docker-compose.yml`:

```yaml
deploy:
  resources:
    limits:
      cpus: '8'
      memory: 32G
    reservations:
      cpus: '4'
      memory: 16G
```

Or via docker run:

```bash
docker run --gpus all \
  --cpus=8 \
  --memory=32g \
  --memory-reservation=16g \
  prism:latest
```

### Shared Memory

For PyTorch multiprocessing:

```bash
docker run --gpus all \
  --shm-size=2g \
  prism:latest
```

---

## Networking

### Port Mapping

```bash
# Map container port 8080 to host port 80
docker run --gpus all -p 80:8080 prism:latest

# Map to specific host interface
docker run --gpus all -p 192.168.1.100:8080:8080 prism:latest
```

### Host Network Mode

For maximum network performance (less secure):

```bash
docker run --gpus all \
  --network host \
  prism:latest
```

In `docker-compose.yml`:
```yaml
services:
  prism:
    network_mode: "host"
```

---

## Security

### Non-Root User

The container runs as user `prism` (UID 1000) by default:

```dockerfile
USER prism
```

### Read-Only Root Filesystem

Uncomment in `docker-compose.yml` for additional security:

```yaml
read_only: true
```

### Secrets Management

For production, use Docker secrets instead of environment variables:

```bash
# Create secret
echo "my_secret_token" | docker secret create auth_token -

# Use in docker-compose.yml
services:
  prism:
    secrets:
      - auth_token
    environment:
      - PRISM_AUTH_TOKEN_FILE=/run/secrets/auth_token

secrets:
  auth_token:
    external: true
```

---

## Troubleshooting

### Container Won't Start

```bash
# Check logs
docker logs prism

# Check health status
docker inspect prism | grep -A 20 Health

# Check if port is already in use
sudo lsof -i :8080
```

### GPU Not Detected

```bash
# Verify nvidia-docker runtime
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi

# Check Docker daemon configuration
cat /etc/docker/daemon.json

# Should include:
{
  "runtimes": {
    "nvidia": {
      "path": "nvidia-container-runtime",
      "runtimeArgs": []
    }
  }
}

# Restart Docker
sudo systemctl restart docker
```

### Out of Memory

```bash
# Check container memory usage
docker stats prism

# Increase memory limit in docker-compose.yml
deploy:
  resources:
    limits:
      memory: 64G

# Or reduce GPU memory fraction
environment:
  - PRISM_GPU_MEMORY_FRACTION=0.7
```

### Model Download Fails

```bash
# Download models on host and mount
python scripts/download_models.py --all
docker run --gpus all -v $(pwd)/models:/data/models prism:latest
```

### Permission Denied on Volumes

```bash
# Fix ownership on host
sudo chown -R 1000:1000 ./data

# Or run container with specific user
docker run --gpus all --user $(id -u):$(id -g) prism:latest
```

---

## Production Deployment

### Docker Swarm

```bash
# Initialize swarm
docker swarm init

# Deploy stack
docker stack deploy -c docker/docker-compose.yml prism

# Check services
docker service ls
docker service logs prism_prism
```

### Kubernetes

Example `deployment.yaml`:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: prism
spec:
  replicas: 1
  selector:
    matchLabels:
      app: prism
  template:
    metadata:
      labels:
        app: prism
    spec:
      containers:
      - name: prism
        image: prism:latest
        ports:
        - containerPort: 8080
        resources:
          limits:
            nvidia.com/gpu: 1
            memory: "32Gi"
            cpu: "8"
          requests:
            nvidia.com/gpu: 1
            memory: "16Gi"
            cpu: "4"
        volumeMounts:
        - name: data
          mountPath: /data
        - name: dicom
          mountPath: /dicom
          readOnly: true
      volumes:
      - name: data
        persistentVolumeClaim:
          claimName: prism-data
      - name: dicom
        hostPath:
          path: /mnt/imaging_data
```

### Reverse Proxy (Nginx)

Add to `docker-compose.yml`:

```yaml
services:
  nginx:
    image: nginx:alpine
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf:ro
      - ./ssl:/etc/nginx/ssl:ro
    depends_on:
      - prism
```

Example `nginx.conf`:

```nginx
upstream prism {
    server prism:8080;
}

server {
    listen 80;
    server_name prism.example.com;
    return 301 https://$server_name$request_uri;
}

server {
    listen 443 ssl http2;
    server_name prism.example.com;

    ssl_certificate /etc/nginx/ssl/cert.pem;
    ssl_certificate_key /etc/nginx/ssl/key.pem;

    location / {
        proxy_pass http://prism;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

---

## Monitoring

### Logs

```bash
# Follow logs
docker-compose logs -f prism

# Last 100 lines
docker-compose logs --tail=100 prism

# Search logs
docker-compose logs prism | grep ERROR
```

### Resource Usage

```bash
# Real-time stats
docker stats prism

# GPU usage (from host)
nvidia-smi -l 1
```

### Prometheus Metrics (Optional)

Add to `docker-compose.yml`:

```yaml
services:
  prometheus:
    image: prom/prometheus:latest
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml:ro
    ports:
      - "9090:9090"

  grafana:
    image: grafana/grafana:latest
    ports:
      - "3000:3000"
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin
```

---

## Maintenance

### Updating the Image

```bash
# Pull latest
git pull origin main

# Rebuild
docker-compose -f docker/docker-compose.yml build

# Restart with new image
docker-compose -f docker/docker-compose.yml up -d
```

### Backup

```bash
# Backup data volume
docker run --rm \
  -v prism-data:/data \
  -v $(pwd)/backups:/backup \
  alpine tar czf /backup/prism-data-$(date +%Y%m%d).tar.gz /data

# Restore
docker run --rm \
  -v prism-data:/data \
  -v $(pwd)/backups:/backup \
  alpine tar xzf /backup/prism-data-20260206.tar.gz -C /
```

### Cleanup

```bash
# Stop and remove container
docker-compose -f docker/docker-compose.yml down

# Remove unused images
docker image prune -a

# Remove unused volumes
docker volume prune

# Full cleanup
docker system prune -a --volumes
```

---

## Performance Tuning

### Optimize Build Time

```bash
# Use BuildKit
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile .

# Use build cache
docker build --cache-from prism:latest -t prism:latest -f docker/Dockerfile .
```

### Optimize Runtime Performance

```yaml
# docker-compose.yml
services:
  prism:
    # Pin to specific CPU cores
    cpuset: "0-7"

    # Increase shared memory
    shm_size: '4gb'

    # Set GPU memory fraction
    environment:
      - PRISM_GPU_MEMORY_FRACTION=0.95
```

---

## Support

For issues or questions:
- Check logs: `docker-compose logs prism`
- Verify health: `docker ps` (should show "healthy")
- Test GPU: `docker exec prism nvidia-smi`
- Run verification: `docker exec prism python scripts/verify_installation.py`

For more information, see:
- `../scripts/README.md` - Script documentation
- `../README.md` - Main project documentation
