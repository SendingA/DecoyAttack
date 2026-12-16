# Compatibility build derived from openvla/docker_openvla/Dockerfile.
# Same CUDA/PyTorch/Python family; see README.md for explicitly recorded fixes.
FROM nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04@sha256:7d3c22648869d206dc4fdd6a304ffd18309b7adeee1e43a1b53b5f126c44e69b
ENV DEBIAN_FRONTEND=noninteractive MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
ENV PATH=/opt/conda/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget curl git ca-certificates build-essential libosmesa6 libosmesa6-dev \
    libgl1-mesa-dev libgles2-mesa-dev libglfw3 libglfw3-dev libglib2.0-0 \
    libsm6 libxext6 libxrender-dev ffmpeg && rm -rf /var/lib/apt/lists/*
RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-py310_23.3.1-0-Linux-x86_64.sh -O /tmp/miniconda.sh \
    && bash /tmp/miniconda.sh -b -p /opt/conda && rm /tmp/miniconda.sh \
    && conda create -n vla_render --clone base -y && conda clean -afy
SHELL ["conda", "run", "--no-capture-output", "-n", "vla_render", "/bin/bash", "-c"]
RUN pip install --no-cache-dir torch==2.2.0+cu121 torchvision==0.17.0+cu121 torchaudio==2.2.0+cu121 \
    --index-url https://download.pytorch.org/whl/cu121 --extra-index-url https://pypi.org/simple
COPY docker/requirements-compat.txt /tmp/requirements-compat.txt
RUN apt-get update && apt-get install -y --no-install-recommends cmake \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir -r /tmp/requirements-compat.txt
COPY vendor/openvla /opt/openvla
COPY vendor/nvdiffrast /opt/nvdiffrast
COPY vendor/libero /opt/libero
RUN pip install --no-cache-dir --no-deps --no-build-isolation -e /opt/openvla -e /opt/nvdiffrast -e /opt/libero \
    && pip check
ENV PYTHONPATH=/workspace/tex3d/openvla:/opt/openvla:/opt/libero
ENV LIBERO_ROOT=/opt/libero LIBERO_CONFIG_PATH=/opt/libero-config
ENV CUDA_VISIBLE_DEVICES=0 NVIDIA_VISIBLE_DEVICES=void TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=4
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
ENV OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
# Miniconda's older libstdc++ lacks GLIBCXX_3.4.30 required by Ubuntu Mesa/LLVM.
# This is a path inside the fixed Ubuntu image, not a host library mount.
ENV LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
ENV TF_CPP_MIN_LOG_LEVEL=2 TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=2
COPY project /workspace/tex3d
COPY docker /workspace/tex3d/reproduction/docker_openvla
COPY provenance.json /workspace/tex3d/docker-build-provenance.json
WORKDIR /workspace/tex3d
RUN python reproduction/docker_openvla/configure_container.py
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh && pip freeze > /opt/container-pip-freeze.txt
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
