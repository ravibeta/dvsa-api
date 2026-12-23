# dvsa-api with the GPU / VGGT stack (Linux, CUDA 12.8), for local development and for running
# the /vggt-slam pipeline where a Windows host lacks Linux-only wheels (gtsam-develop, used by
# the `slam` engine). Build from the repo root:
#
#   docker compose -f docker-compose.vggt.yml build
#
# The image holds the dependencies and a copy of the code; docker-compose.vggt.yml bind-mounts
# the working tree over /app so edits are live. No secrets are baked in: settings come from the
# environment at run time (see docker-compose.vggt.yml).
FROM nvidia/cuda:12.8.1-base-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

# Python 3.12 (Ubuntu 24.04), git (upstream checkouts), ffmpeg/ffprobe (upload validation, video
# I/O), and the shared libraries OpenCV and Open3D load even when headless.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3.12-dev build-essential \
        git ca-certificates ffmpeg \
        libgl1 libegl1 libglib2.0-0 libgomp1 libx11-6 libxext6 libxrender1 libsm6 \
    && rm -rf /var/lib/apt/lists/* \
    && python3.12 -m venv /opt/venv \
    && pip install --upgrade pip setuptools wheel

# torch first, from the CUDA 12.8 index: RTX 50-series (Blackwell, sm_120) needs cu128+.
# Same versions as the tested Windows setup.
RUN pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128

COPY requirements/ /tmp/requirements/
RUN pip install -r /tmp/requirements/vggt.txt && rm -rf /tmp/requirements

# GTSAM with SL(4) factors (VGGT-SLAM 2.0's pose graph, for the `slam` engine). Linux wheels
# only. --no-deps: it declares pytest>=9 as a runtime dependency (clashes with base.txt's pin); its
# only real dependency, numpy, is already installed. ">=...dev0" opts in to development releases.
RUN pip install --no-deps "gtsam-develop>=4.3.2.dev0" \
    && python -c "import gtsam; gtsam.SL4; print('gtsam SL4 ok')"

# The `slam` engine's extra modules (VGGT-SLAM + SALAD loop closure, both downloaded at run time).
COPY requirements/vggt-slam.txt /tmp/vggt-slam.txt
# The installed torch/torchvision are held as constraints: newer pytorch-metric-learning releases
# would otherwise replace the cu128 build with a CUDA 13 torch that torchvision cannot load.
RUN pip freeze | grep -E '^(torch|torchvision)==' > /tmp/torch-pins.txt \
    && pip install -c /tmp/torch-pins.txt -r /tmp/vggt-slam.txt \
    && rm /tmp/vggt-slam.txt /tmp/torch-pins.txt \
    && python -c "import torch, torchvision.ops; print('torch', torch.__version__)"

# The vehicle tracking endpoint's detector (/api/v1/videos/vehicles/). torch/torchvision are held
# as constraints again so ultralytics keeps the cu128 build. The YOLO weights are not baked in:
# they are read from DVSA_VEHICLES_MODEL_DIR (default models/ in the bind-mounted working tree).
COPY requirements/ /tmp/requirements/
RUN pip freeze | grep -E '^(torch|torchvision)==' > /tmp/torch-pins.txt \
    && pip install -c /tmp/torch-pins.txt -r /tmp/requirements/vehicles.txt \
    && rm -rf /tmp/requirements /tmp/torch-pins.txt \
    && python -c "import ultralytics, torch; print('ultralytics', ultralytics.__version__, 'torch', torch.__version__)"

# Docker CLI only (no daemon), for /orthomosaic/: OpenDroneMap runs as a sibling container through
# the host's Docker socket (mounted by docker-compose.vggt.yml). Docker's static binary release.
ARG DOCKER_CLI_VERSION=27.5.1
RUN python -c "import urllib.request; urllib.request.urlretrieve('https://download.docker.com/linux/static/stable/x86_64/docker-${DOCKER_CLI_VERSION}.tgz', '/tmp/docker.tgz')" \
    && tar -xzf /tmp/docker.tgz -C /usr/local/bin --strip-components=1 docker/docker \
    && rm /tmp/docker.tgz && docker --version

# Non-root user. ~/.cache is a volume in docker-compose.vggt.yml: Hugging Face weights, CLIP,
# torch hub and the upstream checkouts (DVSA_VGGT_HOME) survive container rebuilds.
RUN useradd -m -u 1001 -s /bin/bash app \
    && mkdir -p /home/app/.cache/dvsa-vggt /app /odm-work \
    && chown -R app:app /home/app /app /odm-work
ENV DVSA_VGGT_HOME=/home/app/.cache/dvsa-vggt

WORKDIR /app
COPY --chown=app:app . /app
USER app

EXPOSE 8000
CMD ["sh", "-c", "python manage.py migrate --noinput && python manage.py runserver 0.0.0.0:8000 --noreload"]
