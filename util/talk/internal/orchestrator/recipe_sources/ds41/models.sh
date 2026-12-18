#!/usr/bin/env bash
set -euo pipefail
rank=${1:?rank required}
[[ $rank == 0 || $rank == 1 ]]
[[ $MODEL_VARIANT == official || $MODEL_VARIANT == abliterated ]]
[[ $MAX_MODEL_LEN == 1048576 ]]
source paths.sh
[[ $(docker image inspect -f '{{.Id}}' "$DSV41_IMAGE") == "$DSV41_IMAGE_ID" ]] || { echo 'TensorFold 1214 image mismatch' >&2; exit 2; }
for file in "$model/config.json" "$model/model.safetensors.index.json" "$model/tokenizer.json" "$engram/engram-l1-r${rank}of2.bin" "$engram/engram-l14-r${rank}of2.bin" "$assets/rope.bin" "$assets/engram-token-map.bin" "$assets/sigs.json" "$assets/aot/aot.json"; do
 [[ -s "$file" ]] || { echo "TensorFold prerequisite missing: $file" >&2; exit 2; }
done
if [[ $MODEL_VARIANT == abliterated ]]; then
 [[ -s "$model/ABLIT_META.json" ]] || { echo 'Missing 1214 L10-35 overlay' >&2; exit 2; }
fi
python3 - "$model" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
index = (root / "model.safetensors.index.json").read_bytes()
weights = json.loads(index)["weight_map"]
shards = set(weights.values())
if root.name in ("joaosump-stock", "joaosump-d50"):
    import hashlib
    # Pin the two verified maps, including all 4,839 transplanted MTP tensors.
    expected_index = {
        "joaosump-stock": "fe41800b5ed943b86eac20484dc1f6c201158cfec76a644f38c83e429075f337",
        "joaosump-d50": "76d5be2f9ffa674c28739829d431a18e091888593429362b5d9316bc7e51793b",
    }
    if hashlib.sha256(index).hexdigest() != expected_index[root.name]:
        sys.exit("Invalid joaosump checkpoint index")
    if (root / "mtp.safetensors").stat().st_size != 7243671728:
        sys.exit("Unexpected micachi MTP size")
overlays = {
    "micachi-diablo-50": ("diablo-50.safetensors", "78079245136c7756ea8943545e4d107576a37a3e4c2cbd230705c448f0f5f10a"),
    "joaosump-d50": ("diablo6.safetensors", "eee40fa792a79f8af4f2404dc8d34168cecc96bb93d48a6d9cce2d43a8d6ca41"),
}
if root.name in overlays:
    import hashlib
    overlay, expected = overlays[root.name]
    keys = {f"layers.{i}.attn.wo_b.{field}" for i in range(10, 36) for field in ("suh", "svh", "trellis", "mul1")}
    if {k for k, v in weights.items() if v == overlay} != keys:
        sys.exit(f"Invalid {root.name} Diablo 50% index")
    with (root / overlay).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            sys.exit(f"Invalid {root.name} Diablo 50% weights")
if not shards:
    sys.exit("Empty TensorFold shard index")
for name in sorted(shards):
    shard = root / name
    if shard.name != name or not shard.is_file() or not shard.stat().st_size:
        sys.exit(f"Missing or invalid TensorFold shard: {name}")
PY
