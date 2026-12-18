"""Copy the 1214 BF16 vision tensors into a standalone safetensors shard."""
import hashlib
import json
import sys
from pathlib import Path

src, out = map(Path, sys.argv[1:])
index = "model.safetensors.index.json"
weights = json.loads((src / index).read_bytes())["weight_map"]
names = sorted(k for k in weights if k.startswith(("vision.", "aligner.", "image_")))
if [sum(k.startswith(prefix) for k in names) for prefix in ("vision.", "aligner.", "image_")] != [259, 4, 3]:
    raise ValueError("Expected the 1214 ViT, Aligner and three image tokens")

out.mkdir(parents=True, exist_ok=True)
shard = "vision.safetensors"
headers, packed = {}, {}
offset = 0
for name in names:
    filename = weights[name]
    if Path(filename).name != filename:
        raise ValueError(filename)
    if filename not in headers:
        with (src / filename).open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 0 < size <= 64 << 20:
                raise ValueError(filename)
            headers[filename] = (8 + size, json.loads(stream.read(size)))
    tensor = headers[filename][1][name]
    lo, hi = tensor["data_offsets"]
    if tensor["dtype"] != "BF16" or not 0 <= lo < hi:
        raise ValueError(name)
    packed[name] = dict(tensor, data_offsets=[offset, offset + hi - lo])
    offset += hi - lo

data = json.dumps(packed, separators=(",", ":")).encode()
data += b" " * (-len(data) % 8)
with (out / shard).open("wb") as dest:
    dest.write(len(data).to_bytes(8, "little") + data)
    for name in names:
        filename = weights[name]
        start, header = headers[filename]
        lo, hi = header[name]["data_offsets"]
        with (src / filename).open("rb") as stream:
            stream.seek(start + lo)
            block = stream.read(hi - lo)
            if len(block) != hi - lo:
                raise ValueError(name)
            dest.write(block)
(out / index).write_text(json.dumps({"weight_map": dict.fromkeys(names, shard)}, sort_keys=True))
with (out / shard).open("rb") as stream:
    print(hashlib.file_digest(stream, "sha256").hexdigest())
