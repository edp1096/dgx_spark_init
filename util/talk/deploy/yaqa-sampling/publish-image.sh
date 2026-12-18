#!/usr/bin/env bash
# Produce the final labelled local image. Push separately after validation.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=${1:?provide the common image tag built by image.sh}
[[ $base =~ ^tensorfold-dsv41:common-[0-9a-f]{16}$ ]]
context=$(mktemp -d)
trap 'rm -rf "$context"' EXIT
cp "$here/NOTICE" "$context/"
cat >"$context/Dockerfile" <<DOCKER
FROM $base
COPY --chmod=644 NOTICE /opt/sparktalk/NOTICE
LABEL org.opencontainers.image.source="https://github.com/edp1096/dgx_spark_init" \
      org.opencontainers.image.title="DeepSeek V4.1 Flash 1214 - DGX Spark TP2" \
      org.opencontainers.image.description="Shared ARM64 TensorFold head and worker with BF16 ViT and Aligner, MTP and sampling penalties. Mount text weights and Engram separately."
DOCKER
digest=$(cd "$context" && sha256sum Dockerfile NOTICE | sha256sum | cut -c1-16)
tag=ghcr.io/edp1096/tsfold-dsv41f1214-exl3:gb10-tp2-vit-$digest
touch -d @1797364799 "$context"/*
docker build --network=none --provenance=false --build-arg SOURCE_DATE_EPOCH=1797364799 --tag "$tag" "$context" >&2
printf '%s %s\n' "$tag" "$(docker image inspect -f '{{.Id}}' "$tag")"
