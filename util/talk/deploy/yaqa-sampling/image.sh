#!/usr/bin/env bash
# Create a deterministic overlay on the local Mia base. No registry access.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
recipe="$here/../../internal/orchestrator/recipe_sources/ds41"
base=tensorfold-dsv41:dsv41-mul1-tp2-c2340e605303
expected=sha256:14d9cbeb2e8b6c0f8a32edac72e0b6a56933817ae268e060518b9c16a76d0da2
[[ $(docker image inspect -f '{{.Id}}' "$base") == "$expected" ]] || {
    echo 'Incorrect Mia base image' >&2
    exit 1
}
model=${2:-${DSV41_VISION_SOURCE:-$HOME/.cache/huggingface/tensorfold/deepseek-v41-flash-1214/models/joaosump-d50}}
bin=${1:?provide a directory containing both built server binaries}
context=$(mktemp -d)
trap 'rm -rf "$context"' EXIT
root="$context/opt/sparktalk"
mkdir -p "$root"/{sampling,vision/inference}
for file in tensorfold-dsv41 tf-dsv41; do
    [[ -x $bin/$file && -f $bin/$file && ! -L $bin/$file ]]
    cp "$bin/$file" "$root/sampling/"
done
cp "$here/rank.py" "$recipe"/UPSTREAM_{LICENSE,NOTICE} "$root/"
cp "$recipe"/vision/{vision_encoder,video_frames}.py "$root/vision/"
cp "$recipe"/vision/inference/{config.json,image_processor.py,vision.py} "$root/vision/inference/"
cp "$model/LICENSE" "$root/vision/LICENSE"
hash=$(python3 "$here/pack_vision.py" "$model" "$root/vision")
[[ $hash == 7ea48c46d9938bbd765074addba1945aeb2dfb6daf96de63f1f2ea67978353e1 ]] || {
    echo "Unexpected 1214 vision weights: $hash" >&2
    exit 1
}
tar -C "$context" --owner=0 --group=0 --mode=755 --mtime=@1797364799 --sort=name -cf "$context/patch.tar" opt
rm -rf "$context/opt"
cat > "$context/Dockerfile" <<DOCKER
FROM $base
ADD patch.tar /
CMD ["python3","-B","/opt/sparktalk/rank.py"]
DOCKER
digest=$(cd "$context" && sha256sum Dockerfile patch.tar | sha256sum | cut -c1-16)
tag=tensorfold-dsv41:common-$digest
touch -d @1797364799 "$context"/*
docker build --network=none --provenance=false --build-arg SOURCE_DATE_EPOCH=1797364799 \
    --tag "$tag" "$context" >&2
printf '%s %s\n' "$tag" "$(docker image inspect -f '{{.Id}}' "$tag")"
