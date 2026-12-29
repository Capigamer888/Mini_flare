# Imagen GPU Worker para Google Cloud Run (NVIDIA L4) con Blender 4.2 LTS headless + FastAPI.
# Construir desde la raíz del repositorio:
#   docker build -f gpu_worker/Dockerfile -t vfxcli-gpu-worker .
# Desplegar en Cloud Run con GPU L4:
#   gcloud run deploy vfxcli-gpu-worker --image <IMAGE_URI> --region us-central1 \
#     --gpu 1 --gpu-type nvidia-l4 --cpu 4 --memory 16Gi --no-cpu-throttling --port 8080

FROM nvidia/cuda:12.4.1-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    BLENDER_VERSION=4.2.3 \
    BLENDER_PATH=/opt/blender/blender \
    VFXCLI_BLENDER_SCRIPTS_DIR=/app/vfxcli/generators/blender_scripts

# Dependencias del sistema: Python 3.12 + librerías requeridas por Blender 4.x headless.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    python3-pip \
    ca-certificates \
    curl \
    xz-utils \
    libx11-6 \
    libxi6 \
    libxxf86vm1 \
    libxfixes3 \
    libxrender1 \
    libgl1 \
    libegl1 \
    libxkbcommon0 \
    libsm6 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Instala Blender 4.2 LTS en modo headless.
RUN curl -fsSL "https://download.blender.org/release/Blender4.2/blender-${BLENDER_VERSION}-linux-x64.tar.xz" \
    -o /tmp/blender.tar.xz \
    && mkdir -p /opt/blender \
    && tar -xJf /tmp/blender.tar.xz --strip-components=1 -C /opt/blender \
    && rm -f /tmp/blender.tar.xz \
    && ln -sf /opt/blender/blender /usr/local/bin/blender

WORKDIR /app

# Entorno virtual aislado con dependencias exclusivas del worker.
RUN python3.12 -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

COPY gpu_worker/requirements.txt /app/gpu_worker/requirements.txt
RUN pip install --no-cache-dir -r /app/gpu_worker/requirements.txt

# Copia únicamente los scripts `bpy` y el servidor FastAPI.
COPY vfxcli/generators/blender_scripts /app/vfxcli/generators/blender_scripts
COPY gpu_worker/server.py /app/gpu_worker/server.py

EXPOSE 8080

CMD ["sh", "-c", "uvicorn gpu_worker.server:app --host 0.0.0.0 --port ${PORT:-8080}"]
