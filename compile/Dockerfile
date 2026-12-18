# Voyager SDK compiler environment (x86-64, Ubuntu 22.04) for hosts the SDK does
# not support natively. Build via compile/compile.sh --docker.
#
# NOTE: the installer flags below follow the Voyager SDK install guide
# (./install.sh --all). Check `./install.sh --help` of your SDK version; you only
# need the compiler/development components here, not the driver/runtime.
FROM ubuntu:22.04
ARG VOYAGER_VERSION=v1.5
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        git sudo ca-certificates curl python3 python3-venv python3-pip lsb-release \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch "release/${VOYAGER_VERSION}" \
        https://github.com/axelera-ai-hub/voyager-sdk.git /opt/voyager-sdk
WORKDIR /opt/voyager-sdk
# non-interactive install of the development tools (compiler) without driver/media
RUN yes | ./install.sh --all --no-driver || yes | ./install.sh --all
# make the SDK venv the default python
ENV PATH="/opt/voyager-sdk/venv/bin:${PATH}"
RUN chmod a+rx /root && chmod -R a+rX /opt/voyager-sdk /root/.cache/axelera 2>/dev/null || true
WORKDIR /work
