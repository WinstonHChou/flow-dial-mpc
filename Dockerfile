ARG BASE_IMAGE=nvidia/cuda:12.4.1-runtime-ubuntu22.04
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    XLA_PYTHON_CLIENT_PREALLOCATE=false \
    JAX_COMPILATION_CACHE_DIR=/workspace/.jax_cache \
    MUJOCO_GL=osmesa \
    MPLBACKEND=Agg

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-dev \
    python3-pip \
    build-essential \
    git \
    ca-certificates \
    libgl1 \
    libglib2.0-0 \
    libosmesa6 \
    libegl1 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/local/bin/python \
    && ln -sf /usr/bin/python3.10 /usr/local/bin/python3

WORKDIR /workspace

COPY requirements.txt /workspace/requirements.txt

RUN python -m pip install --upgrade "pip<26" "setuptools<76" wheel \
    && python -m pip install "jax[cuda12]==0.6.2"

RUN python -m pip install -r /workspace/requirements.txt \
    && git clone https://github.com/LeCAR-Lab/dial-mpc.git /opt/dial-mpc \
    && git -C /opt/dial-mpc checkout 871c84f1cefbe9fa9d83a06b05ab4f0243c1a05c \
    && python -m pip install --no-deps -e /opt/dial-mpc

COPY pyproject.toml README.md LICENSE /workspace/
COPY flow_dial /workspace/flow_dial
COPY scripts /workspace/scripts
COPY checkpoints /workspace/checkpoints
COPY data /workspace/data
COPY figures /workspace/figures

RUN python -m pip install --no-deps -e /workspace \
    && chmod +x /workspace/scripts/reproduce.sh

CMD ["bash"]
