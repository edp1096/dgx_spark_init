#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
rev=01194eba7a506a160ec9e05c8e172f2361a0b519
git init -q "$stage/upstream"
git -C "$stage/upstream" fetch -q --depth 1 https://github.com/turboderp-org/exllamav3.git "$rev"
git -C "$stage/upstream" archive "$rev" | tar -x -C "$stage"
cp Dockerfile server.py "$stage/"
python3 -m pip download --only-binary=:all: --require-hashes --no-deps --dest "$stage/wheels" -r wheels.txt
docker build --network none --provenance=false -t ghcr.io/edp1096/exl3-gemma4-31b:1.7.4-mtp9-gb10 "$stage"
