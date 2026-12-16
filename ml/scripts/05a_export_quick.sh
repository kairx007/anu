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
# What the app loads: s3 (352 px) and small (288 px), with the cheaper channel shuffle.
fast() {
  rung=$1 size=$2
  "$ONNX_PY" ml/scripts/05b_export_fast_onnx.py "$size" "$work/$rung.onnx"
  PATH="$(dirname "$ONNX_PY"):$PATH" onnx2tf -i "$work/$rung.onnx" -o "$work/saved_$rung" -tb tf_converter
  rm -rf "$out/$rung"; mkdir -p "$out/$rung/detector"
  "$TFJS_BIN/tensorflowjs_converter" --input_format=tf_saved_model --signature_name=serving_default \
    --quantize_uint8 --weight_shard_size_bytes=4194304 "$work/saved_$rung" "$out/$rung/detector"
}
fast s3 352
fast small 288
python3 ml/scripts/05_pack.py "$out"
