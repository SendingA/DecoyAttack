# tex3d Docker image — OpenVLA + headless GPU rendering
#
# Base: CUDA 12.1 + cuDNN 8 (matches torch==2.2.0+cu121 / RTX 4090 / A100)
FROM nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04

# ── Headless rendering ─────────────────────────────────────────────────────────
# Containers have no DISPLAY by default → MuJoCo will not attempt X11.
# OSMesa is installed via apt (no symlink workarounds needed).
ENV MUJOCO_GL=osmesa
ENV PYOPENGL_PLATFORM=osmesa
# ─────────────────────────────────────────────────────────────────────────────

# ── Path env vars (read by attack_openvla.py) ─────────────────────────────────
ENV LIBERO_ROOT=/opt/libero
ENV TAMING_ROOT=/opt/taming-transformers
# OPENVLA_CKPT is intentionally not set here — pass it via -e or --env-file
# when running the container (model weights should be mounted as a volume).
# ─────────────────────────────────────────────────────────────────────────────

ENV DEBIAN_FRONTEND=noninteractive
ENV PATH=/opt/conda/bin:$PATH
# Make experiments.robot.* imports resolve to tex3d's copies (same content as openvla),
# and ensure script_snapshot.py's OPENVLA_REPO_ROOT fallback also works.
ENV PYTHONPATH=/workspace/tex3d:/workspace/tex3d/experiments/robot:$PYTHONPATH

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
        wget curl git ca-certificates build-essential \
        libosmesa6 libosmesa6-dev \
        libgl1-mesa-dev libgles2-mesa-dev \
        libglfw3 libglfw3-dev \
        libglib2.0-0 libsm6 libxext6 libxrender-dev \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Install Miniconda (Python 3.10)
RUN wget -q \
        https://repo.anaconda.com/miniconda/Miniconda3-py310_23.3.1-0-Linux-x86_64.sh \
        -O /tmp/miniconda.sh && \
    bash /tmp/miniconda.sh -b -p /opt/conda && \
    rm /tmp/miniconda.sh && \
    conda clean -afy

# Create the vla_render environment
# Keep the README's Python version; current defaults does not supply this release.
# Package origin/checksums and the selected build are in python-source.json.
RUN conda create -n vla_render --override-channels -c conda-forge \
        --repodata-fn repodata.json python=3.10.5=ha86cf86_0_cpython -y && \
    conda run -n vla_render python -c \
        "import sys; print(sys.version); assert sys.version_info[:3] == (3, 10, 5)" && \
    conda list -n vla_render --explicit > /opt/vla_render-conda-explicit.txt && \
    conda clean -afy

SHELL ["conda", "run", "--no-capture-output", "-n", "vla_render", "/bin/bash", "-c"]

# PyTorch — must be installed before packages that build CUDA extensions
RUN pip install --no-cache-dir \
    torch==2.2.0+cu121 \
    torchvision==0.17.0+cu121 \
    torchaudio==2.2.0+cu121 \
    --index-url https://download.pytorch.org/whl/cu121

# nvdiffrast (differentiable rasterizer)
# Build without needing to expose a physical GPU; RTX 6000 Ada uses SM 8.9.
ARG TORCH_CUDA_ARCH_LIST=8.9
ARG MAX_JOBS=4
RUN apt-get update && apt-get install -y --no-install-recommends cmake && \
    rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir ninja && \
    git clone https://github.com/NVlabs/nvdiffrast.git /opt/nvdiffrast && \
    pip install --no-cache-dir --no-build-isolation -e /opt/nvdiffrast

# LIBERO benchmark — apply the compatibility patch and supply the missing task:
# 1. benchmark/__init__.py: weights_only=False for torch 2.x compatibility
# 2. bowl task BDDL: unmodified official LIBERO task (author-specific patch unavailable)
RUN git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git /opt/libero && \
    pip install --no-cache-dir -e /opt/libero && \
    sed -i 's/torch\.load(init_states_path)/torch.load(init_states_path, weights_only=False)/' \
        /opt/libero/libero/libero/benchmark/__init__.py
COPY openvla/docker_openvla/patches/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate.bddl \
    /opt/libero/libero/libero/bddl_files/libero_spatial/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate.bddl

# OpenVLA (provides the prismatic module and model interface)
# Resolve the complete dependency set together, without ignoring conflicts.
COPY openvla/docker_openvla/requirements-resolved.txt /tmp/requirements.txt
COPY openvla/docker_openvla/requirements-libero-runtime.txt /tmp/requirements-libero-runtime.txt
COPY openvla/docker_openvla/requirements-runtime-constraints.txt /tmp/requirements-runtime-constraints.txt
RUN git clone https://github.com/openvla/openvla.git /opt/openvla && \
    pip install --no-cache-dir -e /opt/openvla \
        -r /tmp/requirements.txt -r /tmp/requirements-libero-runtime.txt \
        -c /tmp/requirements-runtime-constraints.txt && \
    pip check && pip freeze > /opt/vla_render-pip-freeze.txt

# Copy tex3d source
WORKDIR /workspace
COPY . /workspace/tex3d

COPY openvla/docker_openvla/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
# The repository nests experiments under openvla/, not at the repository root.
# These are container-internal paths; no host user or workspace path is embedded.
ENV PYTHONPATH=/workspace/tex3d/openvla:/opt/openvla:/opt/libero
ENV LIBERO_CONFIG_PATH=/opt/libero-config
WORKDIR /workspace/tex3d/openvla
RUN python -B docker_openvla/check_environment.py --configure-only && \
    ln -s /opt/libero libero-eval
RUN python -B docker_openvla/check_environment.py --render
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
