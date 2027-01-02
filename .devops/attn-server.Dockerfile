# The server of this fork for NVIDIA cards, and a second image with its attention tests. Both take binaries that
# .github/workflows/attn-image.yml has built and tested before, so what is published is what was tested.
# Context: a folder with server/ and test/. tl: implements llama-fork/REQ-0033
ARG CUDA_VERSION=12.8.1
ARG UBUNTU_VERSION=24.04

FROM docker.io/nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS server
# another value fetches the patches of the distribution again
ARG PATCH_EPOCH=0
RUN echo "patches of ${PATCH_EPOCH}" \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get upgrade -y \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates curl libgomp1 libssl3t64 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 1001 --no-create-home --shell /usr/sbin/nologin llama
COPY server/ /app/
ENV LLAMA_ARG_HOST=0.0.0.0
ENV LLAMA_ARG_PORT=8080
WORKDIR /app
USER llama
EXPOSE 8080
HEALTHCHECK CMD [ "curl", "-f", "http://localhost:8080/health" ]
ENTRYPOINT [ "/app/llama-server" ]

FROM server AS test
COPY test/ /app/
ENTRYPOINT [ "/app/attn-card-tests.sh" ]
