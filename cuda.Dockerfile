#--- dockerfile to test hugot  ---

ARG GO_VERSION
ARG ONNXRUNTIME_VERSION
ARG ONNXRUNTIME_GENAI_VERSION
ARG ONNXRUNTIME_MIRROR_URL
ARG GOPJRT_VERSION
ARG JAX_CUDA_VERSION
ARG BUILDPLATFORM

FROM nvidia/cuda:13.5.0-cudnn-runtime-amzn2023 AS cuda
FROM nvidia/cuda:13.5.0-devel-amzn2023 AS cudatoolchain

#--- runtime layer with all hugot dependencies for cpu and gpu ---

FROM --platform=$BUILDPLATFORM public.ecr.aws/amazonlinux/amazonlinux:2023 AS hugot-runtime
ARG GO_VERSION
ARG ONNXRUNTIME_VERSION
ARG ONNXRUNTIME_GENAI_VERSION
ARG ONNXRUNTIME_MIRROR_URL
ARG GOPJRT_VERSION
ARG JAX_CUDA_VERSION

ENV PATH="$PATH:/usr/local/go/bin" \
    GOPJRT_NOSUDO=1 \
    GOEXPERIMENT=simd

COPY ./scripts/download-onnxruntime.sh /download-onnxruntime.sh
COPY ./scripts/download-onnxruntime-genai.sh /download-onnxruntime-genai.sh
COPY ./scripts/install-onnxruntime-mirror.sh /install-onnxruntime-mirror.sh
COPY ./scripts/pjrt-cuda-installer /pjrt-cuda-installer
RUN --mount=src=./go.mod,dst=/go.mod \
    --mount=src=./go.sum,dst=/go.sum \
    --mount=src=/,dst=/cudaassets,from=cuda \
    --mount=src=/,dst=/cudatoolchain,from=cudatoolchain \
    dnf --allowerasing -y install gcc jq bash tar xz gzip glibc-static libstdc++ wget zip unzip git dirmngr sudo which && \
    ln -s /usr/lib64/libstdc++.so.6 /usr/lib64/libstdc++.so && \
    curl -LO https://download.fedoraproject.org/pub/fedora/linux/releases/43/Everything/x86_64/os/Packages/g/glibc-2.42-4.fc43.x86_64.rpm && \
    rpm -Uvh --nodeps --force glibc-2.42-4.fc43.x86_64.rpm && \
    rm glibc-2.42-4.fc43.x86_64.rpm && \
    # CUDA \
    mkdir -p /usr/local/cuda/bin /usr/local/cuda/lib64 /usr/local/cuda/nvvm/libdevice /usr/lib64 && \
    cp -a /cudatoolchain/usr/local/cuda-13.5/bin/ptxas /cudatoolchain/usr/local/cuda-13.5/bin/nvlink /usr/local/cuda/bin/ && \
    cp -a /cudatoolchain/usr/local/cuda-13.5/nvvm/libdevice/libdevice.10.bc /usr/local/cuda/nvvm/libdevice/ && \
    cp -a \
      /cudaassets/usr/local/cuda-13.5/targets/x86_64-linux/lib/libcudart.so.* \
      /cudaassets/usr/local/cuda-13.5/targets/x86_64-linux/lib/libcublas.so.* \
      /cudaassets/usr/local/cuda-13.5/targets/x86_64-linux/lib/libcublasLt.so.* \
      /cudaassets/usr/local/cuda-13.5/targets/x86_64-linux/lib/libnvblas.so.* \
      /cudaassets/usr/local/cuda-13.5/targets/x86_64-linux/lib/libcurand.so.* \
      /cudaassets/usr/local/cuda-13.5/targets/x86_64-linux/lib/libcufft.so.* \
      /cudaassets/usr/local/cuda-13.5/targets/x86_64-linux/lib/libcufftw.so.* \
      /usr/local/cuda/lib64/ && \
    cp -a /cudaassets/usr/lib64/libcudnn*.so* /usr/lib64/ && \
    # Register the copied CUDA libraries with the dynamic linker. \
    echo '/usr/local/cuda/lib64' > /etc/ld.so.conf.d/cuda.conf && \
    ldconfig && \
    # go \
    curl -LO https://golang.org/dl/go${GO_VERSION}.linux-amd64.tar.gz && \
    tar -C /usr/local -xzf go${GO_VERSION}.linux-amd64.tar.gz && \
    rm go${GO_VERSION}.linux-amd64.tar.gz && \
    # onnxruntime cpu and gpu \
    if [ -n "$ONNXRUNTIME_MIRROR_URL" ]; then \
      sed -i 's/\r//g' /install-onnxruntime-mirror.sh && chmod +x /install-onnxruntime-mirror.sh && \
      /install-onnxruntime-mirror.sh "$ONNXRUNTIME_MIRROR_URL" "$ONNXRUNTIME_VERSION" "$ONNXRUNTIME_GENAI_VERSION" --cuda; \
    else \
      sed -i 's/\r//g' /download-onnxruntime.sh && chmod +x /download-onnxruntime.sh && \
      /download-onnxruntime.sh --onnxruntime-version=${ONNXRUNTIME_VERSION} --cuda && \
      sed -i 's/\r//g' /download-onnxruntime-genai.sh && chmod +x /download-onnxruntime-genai.sh && \
      /download-onnxruntime-genai.sh --onnxruntime-genai-version=${ONNXRUNTIME_GENAI_VERSION} --cuda; \
    fi && \
    # XLA/goMLX \
    GOPROXY=direct go run github.com/gomlx/go-xla/cmd/pjrt_installer@latest -plugin=linux -version=v${GOPJRT_VERSION} -path=/usr/local/lib/go-xla && \
    GOPROXY=direct go run /pjrt-cuda-installer/main.go -version=${JAX_CUDA_VERSION} -path=/usr/local/lib/go-xla/nvidia && \
    # NON-PRIVILEGED USER \
    # create non-privileged testuser with id: 1000
    useradd -u 1000 -m testuser && usermod -a -G wheel testuser && \
    echo "testuser ALL=(ALL) NOPASSWD: ALL" >> /etc/sudoers.d/testuser
