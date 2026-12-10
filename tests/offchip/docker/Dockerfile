# The off-chip gate's tools (tests/offchip/README.md), pinned: Renode for the nRF52840 image,
# Espressif's QEMU for the ESP32-S3 image, the nRF52840 SVD and the S140 SoftDevice the Renode
# smoke test needs, and g++ for the virtual chip. Published to GHCR (the build hosts
# hit Docker Hub's pull limit) by .github/workflows/offchip-gate.yml (job "Image"), tagged with this
# directory's git tree hash. The build service's worker image copies /opt/offchip from it.
#
# Everything under /opt/offchip is read-only data plus two self-contained binaries; the
# environment below is what tests/offchip/gate.py reads.
FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1 AS fetch

ARG RENODE_VERSION=1.17.1
ARG RENODE_SHA256=ac94177678f0ad8f76f0a95bb1b8ad666b448d9a71545b1a06c80b3a847f8d9c
ARG QEMU_RELEASE=esp-develop-9.2.2-20261109
ARG QEMU_ASSET=qemu-xtensa-softmmu-esp_develop_9.2.2_20261109-x86_64-linux-gnu.tar.xz
ARG QEMU_SHA256=fbc3bffa9fa71192847969a627a584aabe2e86d85bed4902a096ff06c2b8a815
# Renode's own nrf52840.repl applies this file (from its URL; the gate runs offline).
ARG SVD_URL=https://dl.antmicro.com/projects/renode/svd/NRF52840.svd.gz
ARG SVD_SHA256=e5249c6a4a4bc66adbf644b97cff3b497cfdb9727eac0b3f77be576d2edd7db4
# S140 7.3.0 with the MBR, as the bootloader fork (the bootloader/src submodule) carries it.
ARG SD_URL=https://raw.githubusercontent.com/Jdubz/Adafruit_nRF52_Bootloader/4c5faaebaadcfa361c971b116099b13aa20fd57b/lib/softdevice/s140_nrf52_7.3.0/s140_nrf52_7.3.0_softdevice.hex
ARG SD_SHA256=5f460d35efcb4ab0f280e83cd15f804e979172a3646c5b66e86af6b7b2975ba6

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl xz-utils \
 && rm -rf /var/lib/apt/lists/*
RUN set -eu; mkdir -p /opt/offchip; cd /tmp; \
    curl -fsSL -o renode.tgz "https://github.com/renode/renode/releases/download/v${RENODE_VERSION}/renode-${RENODE_VERSION}.linux-portable.tar.gz"; \
    echo "${RENODE_SHA256}  renode.tgz" | sha256sum -c -; \
    mkdir /opt/offchip/renode; tar -xzf renode.tgz -C /opt/offchip/renode --strip-components=1; \
    curl -fsSL -o qemu.txz "https://github.com/espressif/qemu/releases/download/${QEMU_RELEASE}/${QEMU_ASSET}"; \
    echo "${QEMU_SHA256}  qemu.txz" | sha256sum -c -; \
    mkdir /opt/offchip/qemu; tar -xJf qemu.txz -C /opt/offchip/qemu --strip-components=1; \
    curl -fsSL -o /opt/offchip/NRF52840.svd.gz "$SVD_URL"; \
    echo "${SVD_SHA256}  /opt/offchip/NRF52840.svd.gz" | sha256sum -c -; \
    curl -fsSL -o /opt/offchip/s140_nrf52_7.3.0_softdevice.hex "$SD_URL"; \
    echo "${SD_SHA256}  /opt/offchip/s140_nrf52_7.3.0_softdevice.hex" | sha256sum -c -; \
    rm -f renode.tgz qemu.txz; \
    rm -rf /opt/offchip/renode/tests /opt/offchip/qemu/share/doc; \
    chmod -R a+rX,go-w /opt/offchip

FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1
# QEMU's shared libraries (Espressif links SDL2, slirp, pixman, gcrypt, glib) and g++.
# The worker image installs the same list: keep build-service/docker/Dockerfile.worker in step.
RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ libglib2.0-0 libpixman-1-0 libgcrypt20 \
        libslirp0 libsdl2-2.0-0 zlib1g \
 && rm -rf /var/lib/apt/lists/*
COPY --from=fetch /opt/offchip /opt/offchip
ENV RENODE=/opt/offchip/renode/renode \
    RENODE_NRF52840_SVD=/opt/offchip/NRF52840.svd.gz \
    OFFCHIP_SOFTDEVICE=/opt/offchip/s140_nrf52_7.3.0_softdevice.hex \
    QEMU_XTENSA=/opt/offchip/qemu/bin/qemu-system-xtensa
RUN "$QEMU_XTENSA" --version | head -1 && "$RENODE" --version | head -1
LABEL org.opencontainers.image.source=https://github.com/Jdubz/blinky-firmware \
      org.opencontainers.image.description="blinky off-chip gate tools: Renode, Espressif QEMU, g++"
