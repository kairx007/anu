# FastestDet student detector with pseudo-label distillation

## Goal
A 2-class (person, hand) FastestDet at 352×352 input, trained on the teacher-enriched labels, starting from FastestDet's COCO-pretrained weights. This is the **S1** detector for Mode B "Full" and the model every later rung (S2–S4) is made from. Optionally, an **S1b** FastestDet trained without the teacher's labels, to prove distillation helped.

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
- `04-data-preparation.md` (complete labels, Kaggle output) and `05-teacher-models.md` (`teacher_yolo11n.pt`).
- FastestDet submodule at `ml/third_party/FastestDet` (pinned commit).
- Paths: `ml/scripts/03_pseudo_label.py`, `ml/scripts/04_train_student.py`, `ml/configs/fastestdet_2cls.yaml`.

---

## Theory

### 1. How FastestDet is built (checked against `module/detector.py` and `module/custom_layers.py`)
```
 352×352×3 image
      │
 ┌────▼─────────────────────┐
 │ BACKBONE  ShuffleNetV2    │  stage repeats [4, 8, 4], channels 48 / 96 / 192
 │ (most of the weights)     │  outputs P1 (44×44), P2 (22×22), P3 (11×11)
 └──┬──────┬──────┬─────────┘
    │avgpool│      │upsample ×2
    ▼       ▼      ▼
 ┌──────────────────────────┐
 │ NECK  concat at 22×22     │  P1↓ + P2 + P3↑ → 336 channels → SPP → 96 channels
 └──────────┬───────────────┘
 ┌──────────▼───────────────┐
 │ HEAD  per cell of 22×22   │  obj: 1 (sigmoid) │ box: 4 (raw) │ class: C (softmax)
 └──────────────────────────┘  output: C+5 channels, here 2+5 = 7
```

Three reasons it is tiny:
- **Depthwise separable convolutions.** A normal 3×3 conv from 64 to 64 channels has 3·3·64·64 = 36,864 weights. Depthwise (3·3·64 = 576) plus pointwise (64·64 = 4,096) = 4,672: about 8× fewer, nearly as good, because "look around in space" and "mix channels" are mostly separate jobs.
- **Channel shuffle.** Channels are split into groups that skip talking to each other (cheaper); a shuffle between layers lets information still flow everywhere.
- **One output grid.** YOLO predicts at three scales; FastestDet merges everything into one 22×22 grid and one head. The price: weaker on very small objects (far hands). That is one reason the gesture classifier crops from the full frame.

### 2. How a box is decoded (from `example/onnx-runtime/runtime.py`)
```
 for each cell (row, col) of the 22×22 grid, channels d[0..6]:
   score = d[0]^0.6 × max(d[5], d[6])^0.4          obj already sigmoid, classes already softmax
   cx = (col + tanh(d[1])) / 22                     centre may sit in a neighbouring cell
   cy = (row + tanh(d[2])) / 22
   w  = sigmoid(d[3]),  h = sigmoid(d[4])           fractions of the image
   class = argmax(d[5], d[6])                        0 = person, 1 = hand
 then non-maximum suppression (NMS) per class
```

### 3. Distillation for a detector = pseudo-labelling
For classifiers, distillation copies the teacher's soft probabilities. For a detector that is fiddly (boxes must be matched first), so we use the practical form: **the teacher labels the training images, and the student trains on those labels merged with the real ones.**

```
 real labels (HaGRID hands, COCO persons)  ─┐
 filled labels (pretrained models)          ─┼─► merge ─► student training labels
 teacher YOLO11n predictions (conf ≥ 0.35)  ─┘
```
Why it helps: the teacher finds objects the label sources missed (a second person in a HaGRID background, a small hand in COCO) and gives a consistent definition of "a hand box" across both datasets. The student then learns one consistent target instead of two conflicting ones.

Merge rule, per image and class:
1. Keep every real box (human-made) as is.
2. Keep filled boxes unless the teacher has a box with IoU > 0.5 for the same object, in which case keep the teacher's (it was trained on more data than the filling model).
3. Add teacher boxes with confidence ≥ 0.5 that match nothing (IoU < 0.3 with all kept boxes).
4. Drop boxes smaller than 6×6 px at 352 input: below one third of a grid cell they only add noise.

### 4. Transfer from COCO weights
FastestDet's released COCO weights already know people. Load everything except the class layer, whose shape depends on the number of classes (80 → 2). Objectness and box layers transfer as they are.

---

## Tasks

### 1. `03_pseudo_label.py` (Kaggle GPU, ~15–30 min, estimate)
```python
from ultralytics import YOLO
teacher = YOLO("/kaggle/input/tvw-teacher-detector/runs/teacher/weights/best.pt")
for r in teacher.predict(source=train_images, conf=0.35, iou=0.6, imgsz=512,
                         stream=True, verbose=False, device=0):
    preds = list(zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xywhn.tolist()))
    merged = merge(real_labels(r.path), filled_labels(r.path), preds)   # rule in Theory 3
    write_yolo_txt(out_dir / (stem(r.path) + ".txt"), merged)
```
Output `labels_pseudo/` plus `merge_stats.json` (boxes kept / replaced / added per class). Save version.

### 2. Prepare the FastestDet data view (inside `04_train_student.py`)
FastestDet expects image and `.txt` in the same folder, a path list per split, and a names file (README "How to train"). Build it with symlinks in `/kaggle/working/fd_data/`:
```
 fd_data/train/<id>.jpg -> /kaggle/input/.../images/train/<id>.jpg
 fd_data/train/<id>.txt    (pseudo-label merged file, copied: small)
 fd_data/train.txt         absolute paths of train images
 fd_data/val/…, fd_data/val.txt
 fd_data/category.names    "person\nhand\n"
```
Label format is the same as ours: `class cx cy w h`, normalised.

### 3. Config `ml/configs/fastestdet_2cls.yaml`
```yaml
DATASET:
  TRAIN: "/kaggle/working/fd_data/train.txt"
  VAL: "/kaggle/working/fd_data/val.txt"
  NAMES: "/kaggle/working/fd_data/category.names"
MODEL:
  NC: 2
  INPUT_WIDTH: 352
  INPUT_HEIGHT: 352
TRAIN:
  LR: 0.001
  THRESH: 0.25
  WARMUP: true
  BATCH_SIZE: 96
  END_EPOCH: 20          # set from the one-epoch timing; the COCO recipe uses 300
  MILESTIONES: [12, 16, 18]   # key spelled as in the upstream config
```

### 4. Wrapper `04_train_student.py`
Do not edit the submodule. The wrapper:
1. Reads `train.py` in the submodule to find the trainer class and where the model is built (the README's command is `python3 train.py --yaml configs/coco.yaml`).
2. Builds the trainer with our config, then **loads the COCO weights with shape filtering**:
   ```python
   sd = torch.load(coco_weights, map_location="cpu")
   own = trainer.model.state_dict()
   keep = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
   trainer.model.load_state_dict(keep, strict=False)
   print(f"loaded {len(keep)}/{len(own)} tensors")   # all except the class head
   ```
3. Adds checkpointing every epoch (`last.pth`) and on best val mAP (`best.pth`) into `/kaggle/working/student/`, and `--resume`.
4. If the trainer cannot be wrapped cleanly, copy `train.py` to `ml/src/tinyvision/fastestdet_train.py`, make the minimal changes, and list them at the top of the file and in `NOTICE.md` (BSD-3 allows it with the notice kept).
5. The upstream requirements pin torch 1.11; on current PyTorch expect small fixes (deprecated arguments, `torch.load` defaults). Fix them in the wrapper or the copied file.

### 5. Time one epoch, then train (Kaggle GPU, commit run)
- One epoch on ~5,000 images (`--limit 5000`); scale to the full set. If a full epoch exceeds ~15 min, use fewer images (keep class balance) rather than fewer epochs below ~12.
- Full run, estimate 1–1.5 h. FastestDet uses one GPU; leave GPU 1 free for a parallel job.

### 6. Evaluate and export to ONNX
- Validation mAP@0.5 per class with the repo's `eval.py` (`python3 eval.py --yaml … --weight …`) for a quick check; official numbers come from the harness on TF.js files.
- AP by object size (small / medium / large) for hands, so "far hands are hard" is measured, not assumed.
- Export ONNX the same way as the smoke test (`test.py --onnx`, opset 11, input 1×3×352×352), then `onnxsim`. Name it `fastestdet_2cls_s1.onnx`.

### 7. Optional S1b: no teacher (only if ≥ 1.5 GPU h remain)
Same config and epochs, trained on the **filled** labels without step 1's teacher boxes. If S1 beats S1b on the frozen test set, distillation demonstrably helped. If not, say so honestly in the demo.

### 8. Optional: smaller input sizes for speed
The network is fully convolutional, so it runs at 288 (grid 18×18) or 224 (grid 14×14) without retraining, but accuracy drops more than necessary. If file 12 shows 352 is too slow, fine-tune 2–3 epochs at the new size and export again. The decoder reads the grid size from the output shape, so no browser change is needed.

---

## Acceptance criteria
- [ ] `merge_stats.json` shows how many boxes the teacher added and replaced per class
- [ ] COCO weights loaded into all tensors except the class head (count printed in the log)
- [ ] One-epoch timing recorded; full run finished with `best.pth` saved as Kaggle output
- [ ] Per-class val AP@0.5 and hand AP by size recorded in `docs/decisions/ADR-006-student-detector.md`
- [ ] `fastestdet_2cls_s1.onnx` exported (input 1×3×352×352, output 7 channels on a 22×22 grid) and attached to release `models-v1`
- [ ] Upstream code untouched, or changes listed in the copied file and NOTICE.md
- [ ] S1b trained, or skipped with the reason written in ADR-006

## Deliverables
- `ml/scripts/03_pseudo_label.py`, `ml/scripts/04_train_student.py`, `ml/configs/fastestdet_2cls.yaml`
- Kaggle outputs: `labels_pseudo/`, `student/best.pth`, `fastestdet_2cls_s1.onnx` (and S1b if trained)
- `docs/decisions/ADR-006-student-detector.md`

## Risks and fallbacks
| Risk | Fallback |
|---|---|
| Upstream trainer does not run on current PyTorch | copy `train.py` and fix minimal issues (task 4) |
| Hands rarely detected beyond 2 m | more small-hand images; mosaic or zoom-out augmentation; accept and say so; the crop step helps only if the hand is found |
| Training too slow | 20–30K images per class mix instead of all; fewer epochs with COCO start |
| Teacher adds false hands (faces, feet) | raise added-box confidence to 0.6; check the contact sheet |
| No time for Mode B detector | Mode A stays the demo; still show the gesture classifier offline in the eval table |

---

## Git
- **Issue title:** Train FastestDet student detector with pseudo-label distillation
- **Labels:** `type: feature`, `area: models`, `priority: high`
- **Branch:** `feat/detector-fastestdet-distillation`
- **Example commits:**
  - `feat(detector): merge teacher pseudo-labels with real and filled boxes`
  - `feat(detector): add fastestdet two-class config and data view`
  - `feat(detector): load coco weights except class head and checkpoint every epoch`
  - `feat(detector): export distilled fastestdet to onnx`
  - `docs(detector): record student metrics and distillation evidence`
- **PR title:** `feat(detector): train fastestdet student on teacher pseudo-labels`
- **Issue body:**
  ```markdown
  ## Goal
  2-class FastestDet (person, hand) at 352 px, distilled from YOLO11n via pseudo-labels,
  started from COCO weights. This is the S1 detector for Full mode.
  ## Spec
  docs/plan/06-student-detector.md
  ## Acceptance criteria
  - [ ] merge stats
  - [ ] weight transfer count
  - [ ] best.pth + ONNX
  - [ ] per-class and per-size AP
  ```
- **PR checklist additions:** one-epoch timing, Kaggle run links, merge stats, release link.
