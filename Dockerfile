FROM nvcr.io/nvidia/pytorch:25.11-py3

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    sudo \
    wget \
    build-essential \
    git \
	tmux \
	curl \
	nodejs \
	npm \
	&& npm install -g opencode-ai \
    && rm -rf /var/lib/apt/lists/*

ARG UID=1000

RUN USERNAME=$(getent passwd ${UID} | cut -d: -f1) && \
    usermod -aG sudo ${USERNAME} && \
    echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers

WORKDIR /opt

RUN wget https://developer.download.nvidia.com/compute/nvshmem/redist/libnvshmem/linux-x86_64/libnvshmem-linux-x86_64-3.5.21_cuda13-archive.tar.xz && \
    tar -xf libnvshmem-linux-x86_64-3.5.21_cuda13-archive.tar.xz && \
    mv libnvshmem-linux-x86_64-3.5.21_cuda13-archive nvshmem && \
    rm libnvshmem-linux-x86_64-3.5.21_cuda13-archive.tar.xz

RUN apt-get update && apt-get install -y \
	openmpi-bin \
    libopenmpi-dev

ENV NVSHMEM_HOME=/opt/nvshmem
ENV NVSHMEM_PREFIX=/opt/nvshmem
ENV PATH=$NVSHMEM_HOME/bin:$PATH
ENV LD_LIBRARY_PATH=$NVSHMEM_HOME/lib:$LD_LIBRARY_PATH

ENV CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps
ENV CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-log

# Thesis requirements
RUN apt-get update && apt-get install -y \
	texlive-full

WORKDIR /workspace
