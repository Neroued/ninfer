# syntax=docker/dockerfile:1
#
# Multi-stage Dockerfile for NInfer (open-source CUDA targets + CPU-only router).
#
# Supported GPU targets (match host architecture):
#   - RTX 5090 (x86_64, sm_120a):
#       docker build -t ninfer:rtx5090 --build-arg NINFER_TARGET=rtx5090 .
#   - DGX Spark (aarch64, sm_121a):
#       docker build -t ninfer:spark --build-arg NINFER_TARGET=spark .
#
# Lightweight pure-CPU cluster router (zero CUDA dependency):
#   docker build --target router -t ninfer-router:latest .

ARG CUDA_DEVEL_IMAGE=nvidia/cuda:13.1.2-devel-ubuntu24.04
ARG CUDA_RUNTIME_IMAGE=nvidia/cuda:13.1.2-runtime-ubuntu24.04
ARG UBUNTU_IMAGE=ubuntu:24.04
ARG NINFER_TARGET=rtx5090
ARG NINFER_VERSION=

# ---------------------------------------------------------------------------
# Optional pure-CPU stage: ninfer-router only (no CUDA toolchain or driver)
# ---------------------------------------------------------------------------
FROM ${UBUNTU_IMAGE} AS router-build

ARG NINFER_VERSION
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        build-essential \
        cmake \
        libhwloc-dev \
        liburing-dev \
        ninja-build \
        pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . .

RUN cmake -S . -B /build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DNINFER_TARGET=cpu-only \
        -DNINFER_VERSION=${NINFER_VERSION} \
        -DNINFER_BUILD_ROUTER_ONLY=ON \
        -DNINFER_BUILD_TESTS=OFF \
        -DNINFER_BUILD_BENCH=OFF \
    && cmake --build /build --parallel --target ninfer-router

FROM ${UBUNTU_IMAGE} AS router

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        ca-certificates \
        libhwloc15 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=router-build /build/apps/ninfer-router /usr/local/bin/ninfer-router

WORKDIR /workspace
EXPOSE 8080
STOPSIGNAL SIGTERM

CMD ["ninfer-router", "--help"]

# ---------------------------------------------------------------------------
# Default GPU stages: rtx5090 (x86_64, sm_120a) or spark (aarch64, sm_121a)
# ---------------------------------------------------------------------------
FROM ${CUDA_DEVEL_IMAGE} AS build

ARG NINFER_TARGET
ARG NINFER_VERSION
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        cmake \
        libavcodec-dev \
        libavformat-dev \
        libavutil-dev \
        libcurl4-openssl-dev \
        libhwloc-dev \
        libibverbs-dev \
        libjpeg-dev \
        libnccl-dev \
        libpng-dev \
        libswscale-dev \
        liburing-dev \
        ninja-build \
        pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Link against the CUDA driver stub when building without a host GPU driver.
RUN ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/libcuda.so.1

WORKDIR /src
COPY . .

RUN cmake -S . -B /build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DNINFER_TARGET=${NINFER_TARGET} \
        -DNINFER_VERSION=${NINFER_VERSION} \
        -DNINFER_BUILD_TESTS=OFF \
        -DNINFER_BUILD_BENCH=OFF \
    && cmake --build /build --parallel --target \
        ninfer-serve \
        ninfer-worker \
        ninfer-bench \
        ninfer-router

FROM ${CUDA_RUNTIME_IMAGE} AS runtime

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        ca-certificates \
        ibverbs-providers \
        libavcodec60 \
        libavformat60 \
        libavutil58 \
        libcurl4t64 \
        libhwloc15 \
        libibverbs1 \
        libjpeg-turbo8 \
        libnccl2 \
        libpng16-16t64 \
        libswscale7 \
        liburing2 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /build/apps/ninfer-serve /usr/local/bin/ninfer-serve
COPY --from=build /build/apps/ninfer-worker /usr/local/bin/ninfer-worker
COPY --from=build /build/apps/ninfer-bench /usr/local/bin/ninfer-bench
COPY --from=build /build/apps/ninfer-router /usr/local/bin/ninfer-router

WORKDIR /workspace
EXPOSE 8000 8080
STOPSIGNAL SIGTERM

CMD ["ninfer-serve", "--help"]
