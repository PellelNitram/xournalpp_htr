# Build environment of the Linux binary (ADR 009), used by `make build-binary`.
# The oldest distro we build on sets the oldest glibc the binary runs with.
FROM ubuntu:20.04
RUN apt-get update && apt-get install -y --no-install-recommends \
    binutils ca-certificates lua5.3 zip
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv
