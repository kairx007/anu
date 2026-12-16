#!/usr/bin/env bash
# Converts the released FastestDet ONNX (80 COCO classes, 352 px) to TF.js fp32, fp16 and uint8.
# Needs two environments because the converters pin different TensorFlow versions.
# Usage: ONNX_PY=<python> TFJS_BIN=<bin dir> ml/scripts/05a_export_quick.sh
set -euo pipefail
: "${ONNX_PY:?}" "${TFJS_BIN:?}"
src=ml/third_party/FastestDet/example/onnx-runtime/FastestDet.onnx
work=artefacts/quick
out=web/public/models/quick
mkdir -p "$work"

PATH="$(dirname "$ONNX_PY"):$PATH" onnx2tf -i "$src" -o "$work/saved_model" -tb tf_converter

convert() {
  rung=$1; shift
  rm -rf "$out/$rung"; mkdir -p "$out/$rung/detector"
  "$TFJS_BIN/tensorflowjs_converter" --input_format=tf_saved_model --signature_name=serving_default \
    "$@" --weight_shard_size_bytes=4194304 "$work/saved_model" "$out/$rung/detector"
}
convert s1
convert s2 --quantize_float16
convert s3 --quantize_uint8
# 288 px graph for phones that cannot hold the frame rate at 352 px.
"$ONNX_PY" ml/scripts/05b_export_small_onnx.py 288 "$work/small.onnx"
PATH="$(dirname "$ONNX_PY"):$PATH" onnx2tf -i "$work/small.onnx" -o "$work/saved_small" -tb tf_converter
rm -rf "$out/small"; mkdir -p "$out/small/detector"
"$TFJS_BIN/tensorflowjs_converter" --input_format=tf_saved_model --signature_name=serving_default \
  --quantize_uint8 --weight_shard_size_bytes=4194304 "$work/saved_small" "$out/small/detector"
python3 ml/scripts/05d_split_shuffle.py "$out/s3/detector/model.json" "$out/small/detector/model.json"
python3 ml/scripts/05_pack.py "$out"
