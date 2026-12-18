#!/usr/bin/env bash
# Build a private patch in an isolated checkout. Never modify either source checkout.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tf=$(realpath "${1:?path to an existing TensorFold git checkout}")
mia=$(realpath "${2:?path to an existing Mia git checkout}")
work=$(realpath -m "${3:?new build directory}")
tf_rev=83b5b7f186570f74066f31454b43f499d54a8628
mia_rev=209f390852dc6b828767535744856bc5873f0e8c
expected_tree=825225a4e060306cf6da14b7edbc2b14e1867008
base=tensorfold-dsv41:dsv41-mul1-tp2-c2340e605303
base_id=sha256:14d9cbeb2e8b6c0f8a32edac72e0b6a56933817ae268e060518b9c16a76d0da2
[[ $(docker image inspect --format '{{.Id}}' "$base") == "$base_id" ]]
git -C "$tf" cat-file -e "$tf_rev^{commit}"
git -C "$mia" cat-file -e "$mia_rev^{commit}"
mkdir -p "$work"/{cache,out}
cd "$work"
patch="$here/0075-dsv41-penalties.patch"
if [[ ! -d src ]]; then
    git clone --quiet --no-checkout "$tf" src
    git -C src checkout --quiet --detach "$tf_rev"
    git -C "$mia" archive "$mia_rev" zig/patches-upstream | tar -xf -
    for file in "$work"/zig/patches-upstream/*.patch; do
        git -C src apply --index --whitespace=nowarn "$file"
    done
    [[ $(git -C src write-tree) == "$expected_tree" ]]
    git -C src apply --index "$patch"
    git -C src write-tree > source.tree
    sha256sum "$patch" > patch.sha256
fi
sha256sum -c patch.sha256
[[ $(git -C src write-tree) == "$(cat source.tree)" ]]
[[ $(git -C src rev-parse HEAD) == "$tf_rev" ]]
[[ $(sha256sum "$patch" | cut -d" " -f1) == "$(cut -d' ' -f1 patch.sha256)" ]]
git -C src diff --quiet
args=(--rm --init --network none --user "$(id -u):$(id -g)"
      --memory="${BUILD_MEM:-4g}" --memory-swap="${BUILD_TOTAL:-14g}" --cpus="${BUILD_CPUS:-4}"
      -e HOME=/cache -e ZIG_GLOBAL_CACHE_DIR=/cache/zig -v "$work/src:/src"
      -v "$work/cache:/cache" -v "$work/out:/out" -w /src)
zig_run() {
    docker run "${args[@]}" --entrypoint /opt/zig/zig "$base" "$@"
}
zig_run build dsv41-serve -Dnvcc=/usr/local/cuda/bin/nvcc -Ddsv41-nvcc=/usr/local/cuda/bin/nvcc \
    -Dtp-fatbin=/opt/tensorfold/share/tp_mailbox.fatbin -Dsm=121 -Doptimize=ReleaseFast \
    --prefix /out "-j${BUILD_JOBS:-1}" --summary all
"$here/image.sh" "$work/out/bin"
