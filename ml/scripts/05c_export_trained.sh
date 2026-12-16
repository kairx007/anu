#!/usr/bin/env bash
# Converts the released teacher ONNX files to TF.js fp16, for the accuracy comparison in the app.
# Usage: ONNX_PY=<python> TFJS_BIN=<bin dir> ml/scripts/05c_export_trained.sh
set -euo pipefail
: "${ONNX_PY:?}" "${TFJS_BIN:?}"
work=artefacts/trained
out=web/public/models/full
rm -rf "$out/s2"

convert() {
  name=$1 source=$2
  PATH="$(dirname "$ONNX_PY"):$PATH" onnx2tf -i "$work/$source" -o "$work/$name" -tb tf_converter
  mkdir -p "$out/s2/$name"
  "$TFJS_BIN/tensorflowjs_converter" --input_format=tf_saved_model --signature_name=serving_default \
    --quantize_float16 --weight_shard_size_bytes=4194304 "$work/$name" "$out/s2/$name"
}
convert detector teacher_yolo11n.onnx
convert gesture gesture_teacher_mnv2.onnx
python3 ml/scripts/05_pack.py "$out"
