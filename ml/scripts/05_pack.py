"""Gzip the weight shards of every rung under a folder and record their sizes."""

import gzip
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
sizes = {}
for rung in sorted(p for p in root.iterdir() if p.is_dir()):
    model_dir = rung / "detector"
    raw = packed = 0
    for shard in sorted(model_dir.glob("*.bin")):
        data = shard.read_bytes()
        gz = gzip.compress(data, 9, mtime=0)
        shard.with_name(shard.name + ".gz").write_bytes(gz)
        shard.unlink()
        raw += len(data)
        packed += len(gz)
    topology = (model_dir / "model.json").stat().st_size
    sizes[rung.name] = {"weights_bytes": raw, "weights_gzip_bytes": packed, "model_json_bytes": topology}
(root / "sizes.json").write_text(json.dumps(sizes, indent=2) + "\n")
print(json.dumps(sizes, indent=2))
