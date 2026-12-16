# PS7 Model Shrink Steps & Baseline Comparison

All numbers below come directly from [README.md](../../README.md), [ADR-014](../decisions/ADR-014-hosting.md), [ADR-015](../decisions/ADR-015-trained-option.md), [ADR-018](../decisions/ADR-018-student-models.md), [web/public/results.json](../../web/public/results.json), and [web/public/models/tiny/sizes.json](../../web/public/models/tiny/sizes.json). Anything marked **[TO MEASURE]** must be measured on-device before presenting.

## 1. Unshrunk Teachers vs. Shipped Student Models (`tiny`)

| Model | Role | Input | Gzipped Size (weights + `model.json`) | Accuracy (500-photo test sets / 612 crops) |
|---|---|---|---|---|
| **YOLO11n teacher (`s2` fp16, unshipped)** | Person + hand detector | 384×384 | `5,108,301 B` (~4.87 MB) | Person AP50 `0.653`, Hand AP50 `0.998` *(source, [ADR-015](../decisions/ADR-015-trained-option.md))* |
| **MobileNetV2 teacher (`s2` fp16, unshipped)** | 6-class gesture classifier | 96×96 | `4,221,514 B` (~4.03 MB) | `99.8%` on 612 test crops *(source, [ADR-015](../decisions/ADR-015-trained-option.md))* |
| **Both unshrunk teachers combined** | Full pipeline | — | **`9,329,815 B` (~8.90 MB)** | Outside 1 MB limit (`web/models-trained/`, not deployed) |
| **Student FastestDet (`tiny-288`, uint8)** | Person + hand detector | 288×288 | `386,022 B` (~377.0 KB) | Person AP50 `0.427`, Hand AP50 `0.944` *(TF.js files, [README.md](../../README.md))* |
| **Student FastestDet (`tiny`, uint8 default)** | Person + hand detector | 256×256 | `386,024 B` (~377.0 KB) | Person AP50 `0.411`, Hand AP50 `0.903` *(TF.js files, [README.md](../../README.md))* |
| **Student Gesture CNN (`tiny`, uint8)** | 6-class gesture classifier (59,046 weights) | 96×96 | `75,049 B` (~73.3 KB) | `99.2%` on 612 test crops *(PyTorch, [ADR-018](../decisions/ADR-018-student-models.md))* |
| **Both shipped student models combined** | Full browser pipeline | 256 / 96 | **`461,073 B` (~450.3 KB)** | **20.2× smaller** than unshrunk fp16 teachers (~8.90 MB → ~450 KB) |

## 2. Shrink & Optimization Steps Applied

1. **Architecture swap + distillation (`YOLO11n` → `FastestDet` 2-class; `MobileNetV2` → `59K-param CNN`)**:
   - Detector trained for 60 epochs at 352 px + 4 epochs at 288 px on YOLO11n-merged person+hand labels (`04_train_student.py`).
   - Gesture CNN distilled from MobileNetV2 (`07_train_gesture_student.py`), keeping `99.2%` vs `99.8%` crop accuracy at ~56× smaller model size.
2. **Post-training `uint8` weight quantization + gzip packing**:
   - Shrinks both shipped student models combined to `292,720 B` raw weights (`237,768 B` gzipped) + `223,305 B` `model.json` = **`461,073 B` (~450.3 KB)** total on disk.
3. **Input resolution scaling (`352` → `288` → `256 px`)**:
   - `288 px` → `256 px`: Person AP50 `0.427 → 0.411`, Hand AP50 `0.944 → 0.903` ([README.md](../../README.md)), cutting detector FLOPs by ~21% (`256² / 288²`).
4. **Graph channel-shuffle rewrite (`05d_split_shuffle.py`)**:
   - Rewrites `GatherV2` pairs into `Split` + `Squeeze` for faster WASM execution with identical outputs.
5. **Lazy post-detection gesture loading (`pipeline.js`)**:
   - Detector loads first for fast ready time; the `75 KB` gesture classifier loads immediately after the first detection.

## 3. Load Time & On-Device Speed

| Metric | Measured Result | Target | Status |
|---|---|---|---|
| **Model size (both models)** | `461,073 B` (~450.3 KB) | < 1 MB | **Pass** |
| **Ready time (Slow 4G, earlier Quick deploy)** | Median `4.1 s` ([ADR-014](../decisions/ADR-014-hosting.md)) | < 5 s | **[TO RE-MEASURE]** on current `tiny` build |
| **Ready time (strict DevTools 3G)** | Median `12.3 s` ([ADR-014](../decisions/ADR-014-hosting.md)) | < 5 s | Clarify preset with organisers ([ADR-001](../decisions/ADR-001-network-preset.md)) |
| **Phone FPS (`tiny`, 256 px)** | **[TO MEASURE]** on budget Android | **10+ fps** | Measure on named budget Android phone |
| **Offline reload (`sw.js`)** | Caches app + both models after load | Works offline | Verify in Airplane Mode on phone |
