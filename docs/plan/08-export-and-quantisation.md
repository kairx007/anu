# Export to TF.js and the quantisation ladder

## Goal
Turn every trained or pretrained model into browser files (`model.json` + weight shards), one folder per rung of the shrink ladder, for **both modes**:
- Mode A "Quick": S0 (YOLO11n pretrained, TF.js), S1 fp32, S2 fp16, S3 uint8 of pretrained FastestDet (person channel used).
- Mode B "Full": S0 (teachers), S1 fp32, S2 fp16, S3 uint8, S4 fixes (mixed precision, clipping, QAT), S1b (no teacher, fp32 or uint8).

And make each Mode's shipped rung **< 1 MB in total** with weights stored gzipped.

## Project context (the same in every file, so this file stands alone)

**What we are building.** A web app for the Kaya hackathon problem "PS7: Tiny AI vision that runs in the browser on any phone". It opens the phone camera, finds **people** and **hands**, and reads each hand's **gesture** (palm, fist, thumbs up, peace, one finger, or no gesture), entirely inside the browser.

**Hard requirements from the problem statement**

| # | Requirement (organisers' words, shortened) | Our target |
|---|---|---|
| R1 | Vision model under 1 MB | both models together ≈ 0.35–0.45 MB at uint8 (estimate) |
| R2 | Runs fully in the browser (WebAssembly / WebGPU), no image data sent to any server | TensorFlow.js, WebGL backend, wasm fallback; frames never leave the device |
| R3 | Detects a useful target in the live camera feed: a person, hand gestures or product defects | person + hand boxes, 5 gestures + "no gesture" |
| R4 | 10+ fps on a budget Android phone | measured on a real ₹7,000–10,000 phone |
| R5 | Loads and is ready in under 5 s on a slow 3G-speed connection | ~425 KB first load, ~4–5 s on Chrome DevTools "Slow 4G" (estimate) |
| R6 | Keeps working after load with no internet | service worker cache, tested in airplane mode |
| Demo | Phone model named; model size, load time, fps and accuracy; the shrink steps and accuracy at each; comparison with the original unshrunk model | on-screen stats overlay, results table, size-vs-accuracy chart, live model switcher |

**The design in one picture**

```
 camera frame (e.g. 640×480)
    │
    ├─► resize to 352×352 ─► DETECTOR  FastestDet, 2 classes (person, hand)
    │                          ~0.24 M weights, ~0.25–0.34 MB at uint8
    │                          output: 22×22 grid × (1 objectness + 4 box + 2 class)
    │                                    │ decode + non-maximum suppression (NMS)
    │                                    ▼
    │                          person boxes, hand boxes
    │                                    │
    └─► crop each hand from the FULL frame (+20% padding) ◄┘
               │ resize to 96×96
               ▼
          GESTURE CLASSIFIER  tiny CNN, ~80 K weights, ~0.08 MB at uint8
               │ 6 probabilities
               ▼
          average over the last 5 frames ─► label drawn on a canvas
```

**Shrink ladder (what the judges see).** S0 = original big models (YOLO11n + MobileNetV2). S1 = small models (FastestDet + tiny CNN) trained by distillation, fp32. S2 = S1 stored as fp16. S3 = S1 stored as uint8. S4 = uint8 with fixes (mixed precision, outlier clipping, quantisation-aware training if needed). S1b (optional) = FastestDet trained without a teacher, to prove distillation helped.

**Two app modes, switchable in the UI.** Each mode on its own must be under 1 MB and ready in under 5 s; only the selected mode's files load on first visit, the other loads when the user switches.
- **Mode A "Quick"**: the released COCO-pretrained FastestDet, reading only its person output. **No training needed.** Built, measured and deployed first (hours 0–3), so there is always a working demo. Its own ladder: S0 YOLO11n pretrained → S1 FastestDet fp32 → S2 fp16 → S3 uint8.
- **Mode B "Full"**: the trained 2-class detector + gesture classifier above, with the full ladder S0–S4 (+ S1b).

**Where training happens.** All training and dataset work runs in the cloud: Kaggle GPU notebooks (T4), with Google Colab as backup and for the gesture classifier in parallel. Nothing large is downloaded to the laptop. Total GPU time ≈ 4–6 h (estimate).

**Repository:** `anu` (rename freely). Full layout in `00-overview.md`.

**Git rules (full version in `01-git-conventions.md`):** one GitHub issue per work package, one branch per issue named `<type>/<scope>-<short-description>`, Conventional Commit messages, pull request into protected `main`, squash merge. Never use the word "phase" in branch names, commit messages, issue titles or PR titles: name things by what they do.

**Honesty rule:** numbers marked *estimate* are not measured yet. Replace them with measured numbers before anything is shown to judges.

---

## Prerequisites
- `02-repo-and-tooling.md`: the two export environments (`.venv-onnx` with onnx2tf, `.venv-tfjs` with tensorflowjs 4.22.0 + tensorflow 2.19.0) and the smoke test working.
- ONNX files: `fastestdet_coco.sim.onnx` (Quick), `fastestdet_2cls_s1.onnx`, `gesture_s1.onnx` (Full), and S1b if trained.
- `scripts/check-size.mjs`.
- Runs on a laptop or a Kaggle CPU notebook (`tvw-export`); no GPU needed except for QAT.

---

## Theory

### 1. The conversion chain and why there are two environments
```
 PyTorch .pth ──torch.onnx──► ONNX ──onnx2tf──► TF SavedModel ──tensorflowjs_converter──► model.json + *.bin
                (opset 11/13)        (NCHW→NHWC)                 (graph model, quantise here)
```
- **onnx2tf 2.x** writes TFLite by default ("flatbuffer_direct" backend). To get a SavedModel, add `-fdosm` (flatbuffer_direct output SavedModel) **and** `-osd` (output signature defs). Alternative: `-tb tf_converter` (old path). Add `-cotof` to compare ONNX and TF outputs numerically.
- **tensorflowjs 4.22.0** imports `tensorflow_decision_forests`, whose 1.12.0 release pins tensorflow 2.19.0. onnx2tf 2.6.9 wants newer TF and Python ≥ 3.12. They cannot share one environment, so SavedModel is the hand-off file between them.
- onnx2tf transposes to NHWC. In the browser the detector input is therefore `[1, 352, 352, 3]`, and the output layout must be **printed from the converted model**, never assumed.

### 2. What TF.js quantisation does (and does not)
- **Weight-only.** Weights are stored as 1 byte (uint8) or 2 bytes (fp16) and turned back into float32 when the model loads. Maths runs in float32. So: smaller download, **same speed**, small accuracy change.
- **uint8 is affine, per tensor:**
  ```
  scale = (max − min) / 255
  q     = round((w − min) / scale)          stored byte 0..255
  w'    = q · scale + min                   restored at load time
  error per weight ≤ scale / 2
  ```
  The converter "nudges" min/max so that 0.0 is exactly representable (zero-point is an integer). If one weight in a tensor is very large, the scale grows and **every** other weight in that tensor loses precision. That is why outliers matter (Section 4).
- Batch-norm is folded into conv weights **before** quantising, so the tensor being quantised is `w · γ/σ`, not `w`. Anything you do in PyTorch to prepare for quantisation must act on the folded weight.

### 3. Mixed precision by weight-name pattern (verified in the converter source)
`--quantize_uint8` and `--quantize_float16` take comma-separated **fnmatch patterns** of weight names. A bare flag (no value) means "everything not matched by the other flag". Rules:
- One weight cannot match both dtypes (error).
- The bare flag swallows the next word on the command line as its value. **Put a bare flag directly before another `--flag`**, never before the positional input/output paths.

Typical fragile layers: the **first conv** (only 3 input channels, few weights, every error matters) and the **last layer/head** (outputs go straight into box maths). Keep those fp16, rest uint8.

### 4. Ways to win accuracy back (the S4 rung)
| Method | Idea | Cost |
|---|---|---|
| Mixed precision | fragile layers fp16 | +few KB, minutes |
| Outlier clipping | clip each folded weight tensor to its 0.1–99.9 percentile before export, then 1–2 epochs fine-tune | ~20 min |
| QAT | train with fake uint8 rounding in the forward pass so weights learn to sit on the grid | 5–10 epochs, ~30–60 min GPU |

Decision rule (fixed in advance so the demo is honest): measure S1 vs S3 on the frozen test set.
- drop < 2 points → ship S3 (uint8)
- 2–5 points → S4 with mixed precision (+ clipping)
- > 5 points → QAT, or ship fp16 if it fits under 1 MB

### 5. QAT that matches TF.js exactly
```
 forward:  w_folded = fold(conv.weight, bn)                    same folding as the converter
           lo, hi   = nudged(min(w_folded), max(w_folded))     include 0, integer zero point
           w_q      = round((w_folded − lo)/s)·s + lo          fake quantise
           y        = conv(x, w_q) + folded_bias
 backward: straight-through estimator: treat round() as identity, gradient flows to w
```
Steps: put the model in eval mode for BN statistics (freeze running mean/var), fuse conv+BN in a copy, train 5–10 epochs with LR ≈ 1/10 of the original, export **the fused float weights** (not the fake-quantised ones), quantise with the converter. Train on Kaggle `tvw-qat`.

### 6. Shipping weights gzipped
CloudFront compresses only some content types and **not** `application/octet-stream`; and if the origin sends `Content-Encoding`, CloudFront serves it as is. To be host-independent, ship weights as `group1-shard1of1.bin.gz` (plain bytes, no Content-Encoding header), and in the browser inflate with `DecompressionStream('gzip')` inside a custom `fetchFunc` passed to `tf.loadGraphModel`. File 10 has the loader. `model.json` keeps its normal paths; the fetchFunc maps `*.bin` → `*.bin.gz`. `model.json` itself is JSON and is compressed by the CDN.

---

## Tasks

### 1. `ml/scripts/05_export.py` (driver)
One script, two stages run in their own environments:
```bash
# stage A, in .venv-onnx
onnx2tf -i artefacts/onnx/fastestdet_2cls_s1.onnx -o artefacts/tf/detector_s1 -fdosm -osd -cotof
onnx2tf -i artefacts/onnx/gesture_s1.onnx        -o artefacts/tf/gesture_s1  -fdosm -osd -cotof
onnx2tf -i artefacts/onnx/fastestdet_coco.sim.onnx -o artefacts/tf/quick_det -fdosm -osd -cotof
# stage B, in .venv-tfjs, one call per rung, e.g. detector S3:
tensorflowjs_converter --input_format=tf_saved_model --signature_name=serving_default \
  --quantize_uint8 --weight_shard_size_bytes=4194304 \
  artefacts/tf/detector_s1/saved_model web/public/models/full/s3/detector
```
The order matters: the bare `--quantize_uint8` sits directly before another `--flag`, so it does not swallow the input path. Check every flag with `tensorflowjs_converter --help` in the installed version.

### 2. Rung table to produce
| Mode | Rung | Detector | Gesture | Converter flags |
|---|---|---|---|---|
| Quick | S0 | YOLO11n pretrained (Ultralytics `export(format="tfjs")`) | – | n/a |
| Quick | S1 | FastestDet COCO | – | none (fp32) |
| Quick | S2 | FastestDet COCO | – | `--quantize_float16` |
| Quick | S3 | FastestDet COCO | – | `--quantize_uint8` |
| Full | S0 | YOLO11n teacher (tfjs export) | MobileNetV2 teacher | fp32 |
| Full | S1 | FastestDet 2-class | tiny CNN | fp32 |
| Full | S2 | same | same | `--quantize_float16` |
| Full | S3 | same | same | `--quantize_uint8` |
| Full | S4 | same (+clip/QAT if needed) | same | mixed: fp16 first+last, uint8 rest |
| Full | S1b | FastestDet no teacher | tiny CNN no teacher | same as the shipped rung |

S0 folders are for the comparison only; they exceed 1 MB and that is the point. S0 of Quick may be shared with Full S0's detector if storage matters (the person-only demo reads class 0 of either).

### 3. Mixed precision (S4)
1. List weight names: `python -c "import json;m=json.load(open('model.json'));print([w['name'] for g in m['weightsManifest'] for w in g['weights']])"`.
2. Pick the first conv and the head's weights; write patterns, e.g. `--quantize_float16="*backbone*first_conv*,*detect_head*" --quantize_uint8 --weight_shard_size_bytes=4194304`. Names after onnx2tf may be generic (e.g. `onnx__Conv_123`); then match them by order and shape and write the exact names.
3. Measure again; keep only if better.

### 4. Outlier clipping (only if S3 drops ≥ 2 points)
`ml/src/tinyvision/clip_weights.py`: on a fused copy, for each conv weight clip to its [0.1, 99.9] percentile; fine-tune 1–2 epochs; re-export ONNX → S4 candidate.

### 5. QAT (only if drop > 5 points)
`ml/src/tinyvision/qat.py` with the Theory 5 module; Kaggle `tvw-qat` commit run; export fused float weights; convert with `--quantize_uint8`.

### 6. Gzip weights and record sizes (`ml/scripts/05b_pack.py`)
For every rung folder:
- `gzip -9 -k group1-shard*.bin` → keep only `.bin.gz` in `web/public/models/...` (keep raw `.bin` in `artefacts/` for tfjs-node eval).
- Write `sizes.json`: raw bytes, gzipped bytes, number of weights, dtype per tensor.
- After `npm run build`, run `node scripts/check-size.mjs web/dist quick=models/quick/s3 full=models/full/<shipped rung>`: it fails if a shipped mode (Quick S3; Full detector + gesture together) is ≥ 1,000,000 bytes. Also keep the **raw** weight bytes of shipped rungs under 1 MB (from `sizes.json`).

### 7. Sanity check each converted model
Run one fixed image through ONNX Runtime (Python) and through tfjs-node with the raw `.bin`; compare outputs (max abs difference) for fp32 (should be tiny) and report for fp16/uint8. Save to `artefacts/sanity.json`. This catches a wrong NHWC/NCHW or a broken input range before the browser does.

---

## Acceptance criteria
- [ ] Every row of the rung table has a folder with `model.json` and `.bin.gz` (S0 may have `.bin`)
- [ ] Printed input and output shapes in the TF.js models recorded in `docs/decisions/ADR-008-export.md`
- [ ] `sanity.json` shows fp32 TF.js ≈ ONNX (max abs diff ≤ 1e-3, estimate)
- [ ] `sizes.json` for every rung; Quick S3 total < 1 MB; Full shipped rung (detector + gesture) < 1 MB
- [ ] Decision rule applied with numbers from file 09 and written in ADR-008
- [ ] All models attached to GitHub Release `models-v1` (or `models-v2` after QAT)

## Deliverables
- `ml/scripts/05_export.py`, `ml/scripts/05b_pack.py`, `ml/src/tinyvision/{clip_weights,qat}.py`
- `web/public/models/{quick,full}/sN/{detector,gesture}/`
- `artefacts/sizes.json`, `artefacts/sanity.json`, ADR-008

## Risks and fallbacks
| Risk | Fallback |
|---|---|
| onnx2tf op not supported | `-tb tf_converter`; or the Docker image `pinto0309/onnx2tf:2.6.9`; simplify ONNX first |
| converter env won't install on macOS | run stage B in a Kaggle CPU notebook (Linux) or Docker |
| Output shape transposed differently than expected | decoder reads layout from `model.outputs[0].shape` (file 10) |
| uint8 breaks the detector head | mixed precision (Task 3) |
| S0 YOLO11n tfjs export fails | show S0 numbers from Python eval only, labelled as such |

---

## Git
- **Issue title:** Export models to TF.js and build the quantisation ladder
- **Labels:** `type: feature`, `area: models`, `priority: high`
- **Branch:** `feat/export-tfjs-quantisation-ladder`
- **Example commits:**
  - `feat(export): convert onnx to saved model with onnx2tf signature output`
  - `feat(quant): add fp16 and uint8 rungs for quick and full modes`
  - `feat(quant): keep first and last layers fp16 in mixed precision rung`
  - `feat(export): ship gzipped weight shards and record sizes`
  - `test(export): compare onnx and tfjs outputs on a fixed image`
- **PR title:** `feat(export): add tfjs export and quantisation ladder for both modes`
- **PR checklist additions:** sizes table, sanity diffs, ADR-008, release link.
