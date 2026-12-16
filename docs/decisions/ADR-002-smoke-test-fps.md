# Smoke test: pretrained FastestDet in TF.js

**Status: conversion verified, phone fps not measured.**

## Conversion
Source: the ONNX shipped with FastestDet. Converted by `ml/scripts/05a_export_quick.sh` (workflow `export-quick`).
Compared with the ONNX output on one image by `eval/src/check-export.js`:

| Rung | Weights | Mean output difference | Max difference |
|---|---|---|---|
| s1 | fp32 | 0.00000 | 0.000 |
| s2 | fp16 | 0.00014 | 0.051 |
| s3 | uint8 | 0.01178 | 5.231 |

This is an output comparison, not an accuracy measurement. Sizes are in `web/public/models/quick/sizes.json`.

- Input `[1,352,352,3]`, **BGR**, divided by 255. Output `[1,22,22,85]`.
- **The graph rejects 288 px input**, so the automatic 352 to 288 fallback needs a change before it can work.

## Deviations from the plan
- `onnx2tf -tb tf_converter`: the default SavedModel writer fails on depthwise convolutions.
- `onnx` and `onnxsim` versions come from `onnx2tf`'s own pins (the planned pins do not resolve together).
- `ydf==0.12.0` added: newer releases need a protobuf that TensorFlow 2.19 does not allow.
- Export runs on GitHub Actions, not on the laptop.
- `eval/` uses the WASM backend instead of `tfjs-node`, to save disk space.

## Phone measurement (to fill in)
Phone, Android version, Chrome version, backend, median ms, fps:
