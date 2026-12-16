# YOLO11n and MobileNetV2 teacher and baseline models

## Goal
Two large, accurate models trained on our exact classes and data:
- **YOLO11n** detector for person + hand (Kaggle, both T4 GPUs),
- **MobileNetV2** gesture classifier for 6 classes on 96×96 hand crops (Colab, in parallel).

Each has two jobs: it is the **teacher** the small models learn from, and it is **S0, the original unshrunk model** the judges compare against. Neither is ever shipped on the main app.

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
- `04-data-preparation.md` done: Kaggle output with complete person+hand labels, `data.yaml`, `gesture_crops.tar`, frozen test manifest.
- `03-cloud-training-setup.md`: bootstrap cell, commit runs, checkpointing.
- Paths: `ml/scripts/02_train_teacher.py`, `ml/scripts/06_train_gesture.py` (teacher part), `ml/configs/teacher.yaml`.

---

## Theory

### Why train big models we will not ship
```
                ┌── job 1: TEACHER ──► labels / soft targets ──► small model learns more
 big model ─────┤
                └── job 2: BASELINE (S0) ──► "how much did shrinking cost?"
```
The comparison is only fair if S0 does **the same job**: same classes, same training data, same test set. A COCO-pretrained YOLO with 80 classes would not be a fair S0 for a person+hand model.

### Why these two
| Model | Weights | Size (fp32) | Why |
|---|---|---|---|
| YOLO11n | ~2.6 M | ~5.6 MB as `.pt`; ~10 MB as TF.js fp32 (estimate) | accurate, trains in hours, simple API (`ultralytics`), exports to TF.js directly |
| MobileNetV2 (6-class head) | ~2.2 M | ~9 MB (estimate) | strong small-image classifier, ImageNet-pretrained in torchvision |

### Transfer learning in one picture
```
 ImageNet / COCO-pretrained weights          our data
 ┌──────────────────────────────┐            │
 │ early layers: edges, colours │ keep mostly │ fine-tune all layers
 │ middle: textures, parts      │ ───────────►│ at a small learning rate
 │ last: 1000 / 80 classes      │ replace ───►│ new head: 6 classes / 2 classes
 └──────────────────────────────┘
```
Starting from pretrained weights is why a few epochs are enough.

### Gesture augmentations: what is safe
| Augmentation | Safe? | Why |
|---|---|---|
| horizontal flip | yes | left and right hands; gestures stay the same |
| vertical flip | **no** | thumbs up would become thumbs down |
| rotation ±15° | yes | hands tilt |
| brightness/contrast/colour jitter | yes | Indian indoor light: tube lights, warm bulbs, backlight |
| random crop scale 0.85–1.0 | yes | the detector's boxes are imperfect |
| blur / JPEG noise | yes | cheap phone cameras |

---

## Tasks

### A. YOLO11n detector teacher (Kaggle notebook `tvw-teacher-detector`, GPU T4 ×2)

1. **Time one epoch on ~5,000 images first** (about 6% of ~90K):
   ```python
   from ultralytics import YOLO
   m = YOLO("yolo11n.pt")
   m.train(data="ml/configs/data.yaml", epochs=1, imgsz=512, batch=64,
           device=[0, 1], fraction=0.06, project="/kaggle/working/runs", name="timing")
   ```
   Multiply by ~16 for a full epoch. If a full epoch would exceed ~15 minutes, use `imgsz=416` or fewer images (`fraction=0.6`).

2. **Full run** as a commit run (estimate 1.5–3 h):
   ```python
   m = YOLO("yolo11n.pt")
   m.train(data="ml/configs/data.yaml", epochs=12, imgsz=512, batch=64, device=[0, 1],
           optimizer="AdamW", lr0=0.002, cos_lr=True, patience=4,
           save_period=1,                      # checkpoint every epoch
           project="/kaggle/working/runs", name="teacher", exist_ok=True,
           workers=4, seed=0)
   ```
   If the session stops: attach the previous output, then `YOLO(".../teacher/weights/last.pt").train(resume=True)`.

3. **Validate** on the val split and on the frozen test parts (person AP on `test_person`, hand AP on `test_hand`); store raw numbers in `/kaggle/working/teacher_metrics.json`. The official S0 numbers come later from the evaluation harness on the TF.js file, so both sources can be compared.

4. **Export S0 to TF.js** (CPU is fine):
   ```python
   YOLO("/kaggle/working/runs/teacher/weights/best.pt").export(format="tfjs", imgsz=512)
   ```
   Ultralytics installs its own export dependencies. Output: a `*_web_model/` folder. Note its output tensor shape in the PR (YOLO11 outputs one tensor of shape `[1, 4 + num_classes, N]`; confirm in `model.json`).

5. Save `best.pt`, `last.pt`, `results.csv`, the confusion matrix and the TF.js folder to `/kaggle/working/` and Save Version.

### B. MobileNetV2 gesture teacher (Colab `tvw-gesture.ipynb`, GPU, in parallel with A)

```python
import torch, torch.nn as nn, torchvision as tv
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2)
model.classifier[1] = nn.Linear(model.last_channel, 6)        # 6 gesture classes

train_tf = tv.transforms.Compose([
    tv.transforms.RandomResizedCrop(96, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
    tv.transforms.RandomHorizontalFlip(),                     # never vertical
    tv.transforms.RandomRotation(15),
    tv.transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
    tv.transforms.ToTensor(),                                 # 0..1, same as the browser
])
# AdamW lr 1e-3, cosine schedule, 10 epochs, batch 256, label_smoothing=0.1, AMP
```
- **Input scaling:** keep pixels in 0..1 with **no** ImageNet mean/std normalisation, or, if you normalise, do it inside the model's `forward` so the exported model takes 0..1. The browser must feed exactly what training saw.
- Checkpoint every epoch to Google Drive; `--resume` supported.
- Report top-1 accuracy and the confusion matrix on crops from `test_hand` (and `test_own`).
- Save `gesture_teacher_mnv2.pt`. Export to ONNX (`opset 13`, input `1×3×96×96`); the TF.js conversion happens in `08-export-and-quantisation.md`.
- Estimate: 15–20 min on a T4.

### C. Record the baselines
Write `docs/decisions/ADR-005-teachers.md`: image size, epochs, time per epoch, final val metrics, and any change from this plan with the reason.

---

## Acceptance criteria
- [ ] One-epoch timing recorded before the full YOLO11n run
- [ ] YOLO11n trained on person+hand; `best.pt` and TF.js export saved as Kaggle output
- [ ] YOLO11n val metrics recorded (person and hand AP@0.5 reported separately)
- [ ] MobileNetV2 trained on 6 classes; accuracy and confusion matrix on held-out-user crops recorded
- [ ] Both models take 0..1 RGB input (documented in ADR-005)
- [ ] Checkpoints and exports attached to GitHub Release `models-v1` (not committed)

## Deliverables
- `ml/scripts/02_train_teacher.py`, teacher part of `ml/scripts/06_train_gesture.py`
- Kaggle output: `teacher_yolo11n.pt`, `yolo11n_web_model/`; Colab/Drive: `gesture_teacher_mnv2.pt`, `gesture_teacher_mnv2.onnx`
- `docs/decisions/ADR-005-teachers.md`

## Risks and fallbacks
| Risk | Fallback |
|---|---|
| YOLO11n run longer than ~3 h | stop at the best epoch so far (`best.pt` is saved every improvement); or 416 px |
| Hand AP low (small far hands) | raise `imgsz` to 640 for the last 3 epochs; check filled hand labels on COCO |
| Two-GPU DDP errors in the notebook | `device=0`, double the time estimate |
| MobileNetV2 confuses peace and one | expected to some degree; check that crops are not cut off at the fingertips (padding) |
| Colab unavailable | run B on Kaggle after A finishes, or on GPU 1 with `CUDA_VISIBLE_DEVICES=1` while A uses GPU 0 only |

---

## Git
- **Issue title:** Train YOLO11n and MobileNetV2 teacher and baseline models
- **Labels:** `type: feature`, `area: models`, `priority: high`
- **Branch:** `feat/teacher-baseline-models`
- **Example commits:**
  - `feat(teacher): add yolo11n person and hand training script`
  - `feat(teacher): export yolo11n baseline to tfjs`
  - `feat(gesture): add mobilenetv2 six-class teacher training`
  - `docs(teacher): record teacher settings and validation metrics`
- **PR title:** `feat(teacher): train yolo11n and mobilenetv2 teacher baselines`
- **Issue body:**
  ```markdown
  ## Goal
  Train the two original (S0) models on our classes and data; they also act as teachers.
  ## Spec
  docs/plan/05-teacher-models.md
  ## Acceptance criteria
  - [ ] one-epoch timing first
  - [ ] YOLO11n best.pt + TF.js export
  - [ ] MobileNetV2 6-class, confusion matrix
  - [ ] artefacts in release models-v1
  ```
- **PR checklist additions:** links to Kaggle/Colab runs; metrics table; release link.
