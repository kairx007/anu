# PS7 Q&A Reference

- **Why train custom FastestDet + tiny CNN instead of shipping YOLO11n + MobileNetV2?**
  - The converted fp16 teachers (`web/models-trained/`) total `9,329,815 B` (~8.90 MB), ~9× over PS7's 1 MB ceiling. Distillation + `uint8` quantization + gzip brings both models together down to `461,073 B` (~450.3 KB).
- **Why single-threaded WASM on phones instead of WebGL or multi-threaded WASM?**
  - Measured on `vivo V2431` (`ADR-017`): single-threaded WASM outperformed both WebGL and multi-threaded WASM (COOP/COEP).
- **Why does `main` ship `256 px` instead of `352 px` or `288 px`?**
  - At `352 px` (`ADR-016`), the test phone ran at `6.3–7.0 fps`; at `288 px` (`ADR-017`), it reached `~9 fps`. Moving to `256 px` cuts detector work by ~21% (`256² / 288²`) while retaining `0.411` person AP50 and `0.903` hand AP50 (`?input=288` remains available for comparison).
- **Does `uint8` quantisation make TF.js faster?**
  - No — TF.js weight quantization is storage-only (weights dequantize at load). It cuts download size ~4×, while speed comes from the `256×256` input, `59K`-param gesture CNN, and `05d_split_shuffle.py` rewrite.
- **What are the licences?**
  - See [NOTICE.md](../../NOTICE.md): FastestDet is BSD-3-Clause; Ultralytics YOLO11 (AGPL-3.0) was used for dataset/teacher pseudo-labelling only (not deployed); HaGRID is a CC BY-SA 4.0 variant; COCO annotations are CC BY 4.0.
