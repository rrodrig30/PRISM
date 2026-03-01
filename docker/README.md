# RITE-NOW Docker Deployment Guide

This directory contains production-ready Docker configuration for deploying RITE-NOW in containerized environments.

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
docker build -t rite-now:latest -f docker/Dockerfile .

# Fast build (skip model download, models will download at runtime)
docker build --target application -t rite-now:latest -f docker/Dockerfile .

# Build with custom tag
docker build -t rite-now:v2.0 -f docker/Dockerfile .
```

**Build Arguments:**
- None currently, configuration via environment variables at runtime

**Image Layers:**
1. Base: CUDA runtime + Python 3.11 + system dependencies
2. Dependencies: Python packages from requirements.txt
3. Application: RITE-NOW source code
4. Models: Pretrained model weights (RIFE, TotalSegmentator, KiTS21)
5. Final: Production configuration with non-root user

---

### Running the Container

#### Basic Run

```bash
docker run --gpus all -p 8080:8080 rite-now:latest
```

#### With Volume Mounts

```bash
docker run --gpus all \
  -p 8080:8080 \
  -v $(pwd)/data:/data \
  -v /mnt/dicom_studies:/dicom:ro \
  --name rite-now \
  rite-now:latest
```

#### With Environment Configuration

```bash
docker run --gpus all \
  -p 8080:8080 \
  -e RITE_NOW_GPU_DEVICE=0 \
  -e RITE_NOW_LOG_LEVEL=DEBUG \
  -e RITE_NOW_DEFAULT_SPACING=1.0 \
  -v $(pwd)/data:/data \
  --name rite-now \
  rite-now:latest
```

#### Daemon Mode (Background)

```bash
docker run -d --gpus all \
  -p 8080:8080 \
  -v $(pwd)/data:/data \
  --restart unless-stopped \
  --name rite-now \
  rite-now:latest

# View logs
docker logs -f rite-now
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
docker-compose -f docker/docker-compose.yml up rite-now
```

### Managing Services

```bash
# View logs
docker-compose -f docker/docker-compose.yml logs -f

# View logs for specific service
docker-compose -f docker/docker-compose.yml logs -f rite-now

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
RITE_NOW_HOST=0.0.0.0
RITE_NOW_PORT=8080
RITE_NOW_LOG_LEVEL=INFO

# GPU
RITE_NOW_GPU_DEVICE=0
RITE_NOW_GPU_MEMORY_FRACTION=0.9

# Paths
RITE_NOW_DATA_DIR=/data
RITE_NOW_MODEL_DIR=/data/models
RITE_NOW_DICOM_ROOT_PATHS=/dicom

# Pipeline
RITE_NOW_DEFAULT_SPACING=1.0
RITE_NOW_INTERPOLATION_MODEL=rife
RITE_NOW_SEGMENTATION_MODEL=totalsegmentator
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
RITE_NOW_PORT=8080
RITE_NOW_GPU_DEVICE=0
RITE_NOW_DICOM_HOST_PATH=/mnt/imaging_data
RITE_NOW_DATA_HOST_PATH=./data
RITE_NOW_LOG_HOST_PATH=./logs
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
  -e RITE_NOW_GPU_DEVICE=1 \
  rite-now:latest

# Via docker --gpus flag
docker run --gpus '"device=1"' rite-now:latest
```

### CPU-Only Mode

```bash
# Remove --gpus flag and set environment variable
docker run \
  -e RITE_NOW_FORCE_CPU=true \
  rite-now:latest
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
docker inspect --format='{{json .State.Health}}' rite-now | jq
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
  rite-now:latest
```

### Shared Memory

For PyTorch multiprocessing:

```bash
docker run --gpus all \
  --shm-size=2g \
  rite-now:latest
```

---

## Networking

### Port Mapping

```bash
# Map container port 8080 to host port 80
docker run --gpus all -p 80:8080 rite-now:latest

# Map to specific host interface
docker run --gpus all -p 192.168.1.100:8080:8080 rite-now:latest
```

### Host Network Mode

For maximum network performance (less secure):

```bash
docker run --gpus all \
  --network host \
  rite-now:latest
```

In `docker-compose.yml`:
```yaml
services:
  rite-now:
    network_mode: "host"
```

---

## Security

### Non-Root User

The container runs as user `rite_now` (UID 1000) by default:

```dockerfile
USER rite_now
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
  rite-now:
    secrets:
      - auth_token
    environment:
      - RITE_NOW_AUTH_TOKEN_FILE=/run/secrets/auth_token

secrets:
  auth_token:
    external: true
```

---

## Troubleshooting

### Container Won't Start

```bash
# Check logs
docker logs rite-now

# Check health status
docker inspect rite-now | grep -A 20 Health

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
docker stats rite-now

# Increase memory limit in docker-compose.yml
deploy:
  resources:
    limits:
      memory: 64G

# Or reduce GPU memory fraction
environment:
  - RITE_NOW_GPU_MEMORY_FRACTION=0.7
```

### Model Download Fails

```bash
# Download models on host and mount
python scripts/download_models.py --all
docker run --gpus all -v $(pwd)/models:/data/models rite-now:latest
```

### Permission Denied on Volumes

```bash
# Fix ownership on host
sudo chown -R 1000:1000 ./data

# Or run container with specific user
docker run --gpus all --user $(id -u):$(id -g) rite-now:latest
```

---

## Production Deployment

### Docker Swarm

```bash
# Initialize swarm
docker swarm init

# Deploy stack
docker stack deploy -c docker/docker-compose.yml rite-now

# Check services
docker service ls
docker service logs rite-now_rite-now
```

### Kubernetes

Example `deployment.yaml`:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: rite-now
spec:
  replicas: 1
  selector:
    matchLabels:
      app: rite-now
  template:
    metadata:
      labels:
        app: rite-now
    spec:
      containers:
      - name: rite-now
        image: rite-now:latest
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
          claimName: rite-now-data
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
      - rite-now
```

Example `nginx.conf`:

```nginx
upstream rite-now {
    server rite-now:8080;
}

server {
    listen 80;
    server_name rite-now.example.com;
    return 301 https://$server_name$request_uri;
}

server {
    listen 443 ssl http2;
    server_name rite-now.example.com;

    ssl_certificate /etc/nginx/ssl/cert.pem;
    ssl_certificate_key /etc/nginx/ssl/key.pem;

    location / {
        proxy_pass http://rite-now;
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
docker-compose logs -f rite-now

# Last 100 lines
docker-compose logs --tail=100 rite-now

# Search logs
docker-compose logs rite-now | grep ERROR
```

### Resource Usage

```bash
# Real-time stats
docker stats rite-now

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
  -v rite-now-data:/data \
  -v $(pwd)/backups:/backup \
  alpine tar czf /backup/rite-now-data-$(date +%Y%m%d).tar.gz /data

# Restore
docker run --rm \
  -v rite-now-data:/data \
  -v $(pwd)/backups:/backup \
  alpine tar xzf /backup/rite-now-data-20260206.tar.gz -C /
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
docker build --cache-from rite-now:latest -t rite-now:latest -f docker/Dockerfile .
```

### Optimize Runtime Performance

```yaml
# docker-compose.yml
services:
  rite-now:
    # Pin to specific CPU cores
    cpuset: "0-7"

    # Increase shared memory
    shm_size: '4gb'

    # Set GPU memory fraction
    environment:
      - RITE_NOW_GPU_MEMORY_FRACTION=0.95
```

---

## Support

For issues or questions:
- Check logs: `docker-compose logs rite-now`
- Verify health: `docker ps` (should show "healthy")
- Test GPU: `docker exec rite-now nvidia-smi`
- Run verification: `docker exec rite-now python scripts/verify_installation.py`

For more information, see:
- `../scripts/README.md` - Script documentation
- `../README.md` - Main project documentation
