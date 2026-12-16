"""Speeds up the channel shuffle in a converted FastestDet model.json, without reconverting.

onnx2tf turns each shuffle into two GatherV2 copies of one tensor, half of the detector's time
on WASM. One Split does the same work about ten times faster; the outputs are the same numbers.
Usage: python3 ml/scripts/05d_split_shuffle.py <model.json> ...
"""

import gzip
import json
import math
import pathlib
import struct
import sys

WIDTH = {"uint8": 1, "uint16": 2, "float16": 2, "float32": 4, "int32": 4}


def constants(folder, specs):
    """The int32 scalar constants, which the converter stores with the weights."""
    files = sorted(folder.glob("*.bin")) or sorted(folder.glob("*.bin.gz"))
    data = b"".join(f.read_bytes() if f.suffix == ".bin" else gzip.decompress(f.read_bytes())
                    for f in files)
    found, offset = {}, 0
    for spec in specs:
        count = math.prod(spec["shape"])
        if spec["dtype"] == "int32" and count == 1:
            found[spec["name"]] = struct.unpack_from("<i", data, offset)[0]
        offset += count * WIDTH[spec.get("quantization", {}).get("dtype", spec["dtype"])]
    assert offset == len(data), "weights do not match the manifest"
    return found


def rewrite(nodes, value):
    pairs, axes = {}, {}
    for node in (n for n in nodes if n["op"] == "GatherV2"):
        source, index, axis = node["input"]
        assert value[axis] == 0, "expected a gather on the first axis"
        pairs.setdefault(source, {})[value[index]] = node
        axes[source] = axis
    out = list(nodes)
    for source, pair in pairs.items():
        assert sorted(pair) == [0, 1], "expected exactly the two halves"
        split = f"{pair[0]['name']}/split"
        # The gather's axis constant (0) doubles as the split axis.
        out.insert(out.index(pair[0]), {
            "name": split, "op": "Split", "input": [axes[source], source],
            "attr": {"num_split": {"i": "2"}, "T": {"type": "DT_FLOAT"}}})
        for half, node in pair.items():
            # Same name, so the steps that used the gather need no change.
            out[out.index(node)] = {
                "name": node["name"], "op": "Squeeze", "input": [f"{split}:{half}"],
                "attr": {"T": {"type": "DT_FLOAT"}, "squeeze_dims": {"list": {"i": ["0"]}}}}
    return out, len(pairs)


for path in map(pathlib.Path, sys.argv[1:]):
    model = json.loads(path.read_text())
    specs = [w for group in model["weightsManifest"] for w in group["weights"]]
    nodes, count = rewrite(model["modelTopology"]["node"],
                           constants(path.parent, specs))
    model["modelTopology"]["node"] = nodes
    path.write_text(json.dumps(model, separators=(",", ":")))
    print(f"{path}: {count} shuffles rewritten")
