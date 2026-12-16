#!/usr/bin/env bash
# Converts our trained detector and gesture model to TF.js uint8 for the app.
# Usage: ONNX_PY=<python> TFJS_BIN=<bin dir> ml/scripts/05e_export_student.sh
set -euo pipefail
: "${ONNX_PY:?}" "${TFJS_BIN:?}"
work=artefacts/student
public=web/public/models
mkdir -p "$work"

convert() {
  onnx=$1 name=$2 out=$3
  PATH="$(dirname "$ONNX_PY"):$PATH" onnx2tf -i "$onnx" -o "$work/$name" -tb tf_converter
  rm -rf "$out"; mkdir -p "$out"
  "$TFJS_BIN/tensorflowjs_converter" --input_format=tf_saved_model --signature_name=serving_default \
    --quantize_uint8 --weight_shard_size_bytes=4194304 "$work/$name" "$out"
}

rm -rf "$public/tiny" "$public/tiny-288"
for size in 256 288; do
  "$ONNX_PY" ml/scripts/05f_student_onnx.py "$size" "$work/detector_$size.onnx"
  root=$public/tiny; [ "$size" = 288 ] && root=$public/tiny-288
  convert "$work/detector_$size.onnx" "detector_$size" "$root/s3/detector"
  python3 ml/scripts/05d_split_shuffle.py "$root/s3/detector/model.json"
done
convert ml/models/gesture_student.onnx gesture "$public/tiny/s3/gesture"
python3 ml/scripts/05_pack.py "$public/tiny"
python3 ml/scripts/05_pack.py "$public/tiny-288"
