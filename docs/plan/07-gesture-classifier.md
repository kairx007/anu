# Tiny CNN gesture classifier with knowledge distillation

## Goal
A ~80K-parameter CNN that takes a 96×96 hand crop and says which of 6 gestures it shows (palm, fist, thumbs_up, peace, one, no_gesture), trained to copy the MobileNetV2 teacher's soft predictions. This is the **S1** classifier for Mode B "Full". Under 100 KB at uint8.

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
- `04-data-preparation.md`: `crops/` with `train/val` folders per class (96×96, from full frames with 20% padding).
- `05-teacher-models.md`: `teacher_mobilenetv2.pt` and its ONNX.
- Runs on **Colab** (free T4) in parallel with Kaggle detector jobs, or on Kaggle's second GPU. CPU is too slow only for the teacher logits; the student itself trains fine on CPU if needed.
- Files: `ml/src/tinyvision/gesture_net.py`, `ml/scripts/06_train_gesture.py`, `ml/notebooks/tvw-gesture.ipynb`.

---

## Theory

### 1. Why a separate classifier, and why crops from the full frame
The detector sees the whole picture at 352 px; a hand 2 m away is about 15–25 px there, far too few pixels to tell "peace" from "one". So the detector only answers **where** the hand is, and the classifier answers **which gesture**, on a crop cut from the **original camera frame** (e.g. 640×480), where that same hand has 2–3× more pixels.

```
 camera frame 640×480 ───────────────► crop box ×(640/352), +20% padding, square
        │                                        │
        ▼ resize                                  ▼ resize
 352×352 → detector → hand box          96×96 → classifier → 6 probabilities
```
The 20% padding keeps fingertips that the box cut off, and matches how training crops were made in file 04. **Train and test crops must be made the same way**, otherwise accuracy in the browser will silently fall.

### 2. The architecture (~80K parameters)
Depthwise-separable blocks, as in MobileNet, but very narrow.
```
 input 96×96×3  (values 0..1)
 conv 3×3, 16, stride 2        → 48×48×16     432 + BN
 DS block 16→32, stride 2      → 24×24×32     144 + 512
 DS block 32→64, stride 2      → 12×12×64     288 + 2,048
 DS block 64→64                → 12×12×64     576 + 4,096
 DS block 64→128, stride 2     → 6×6×128      576 + 8,192
 DS block 128→128              → 6×6×128      1,152 + 16,384
 DS block 128→256, stride 2    → 3×3×256      1,152 + 32,768
 global average pool           → 256
 dropout 0.2, linear 256→6     → 6            1,542
 ≈ 70–80K weights incl. batch-norm (estimate; print the exact count)
```
DS block = depthwise 3×3 conv → BN → ReLU6 → pointwise 1×1 conv → BN → ReLU6. ReLU6 caps activations at 6, which keeps ranges small and helps 8-bit quantisation later. The converter folds BN into the conv weights, so BN costs nothing in the browser.

### 3. Knowledge distillation (for classifiers)
A hard label says "this is peace". The teacher's soft output says "peace 0.86, one 0.10, palm 0.02 …": it also says **peace looks a lot like one**. That extra information ("dark knowledge") is why a small student learns better from a teacher than from labels alone.

Temperature T softens both outputs so small probabilities become visible:
```
 p_teacher = softmax(z_teacher / T)      p_student = softmax(z_student / T)

 loss = 0.7 · KL(p_teacher ‖ p_student) · T²  +  0.3 · CrossEntropy(z_student, true_label)
        └──── copy the teacher's shape ───┘      └──── stay correct on the real label ─┘
 T = 4
```
The **T²** factor keeps the soft term's gradient the same size as the hard term's (softening divides gradients by T²). Weights 0.7 / 0.3 and T = 4 are common defaults; try T = 2 if accuracy is worse than training without the teacher.

### 4. Teacher logits once, not every step
Running MobileNetV2 inside every step doubles the time. Since the student sees augmented images, the exact way is to run the teacher on the same augmented batch. A cheaper way that works well: **precompute teacher logits on each stored crop** (there are already 2 jittered copies per hand from file 04) and only use light augmentation (colour jitter, small rotation) on the student side. Pick the exact way if GPU time allows; record the choice in the ADR.

---

## Tasks

### 1. `gesture_net.py`
Write the model in Section 2 in PyTorch. Print the parameter count; must be ≤ 100,000. Unit test: forward a 1×3×96×96 tensor and check the output is 1×6.

### 2. Precompute teacher logits (Colab, ~5 min, estimate)
Run the teacher over `crops/train` and `crops/val`, save `teacher_logits.npy` with the matching file list. Store in Drive and next to the crops.

### 3. `06_train_gesture.py`
- Data: `ImageFolder` on `crops/`; class order fixed by `classes.json` from file 04 (never by folder sort alone).
- Transforms: `ToTensor()` only (0..1), plus `ColorJitter(0.3, 0.3, 0.3)`, `RandomRotation(10)`, `RandomHorizontalFlip()`. Horizontal flip is safe: every gesture means the same with either hand.
- Optimiser AdamW, lr 3e-3, weight decay 1e-4, cosine schedule, 30 epochs (estimate 10–15 min on T4), batch 256.
- Loss from Theory 3. Flag `--no-teacher` sets the soft weight to 0 (this gives the S1b comparison for the classifier, cheap enough to always run).
- Checkpoint every epoch to Drive; `--resume`.
- Log val accuracy per epoch; keep best.

### 4. Evaluate
- Val accuracy, per-class accuracy, confusion matrix (PNG + JSON). Expect confusions peace↔one and fist↔thumbs_up; note them.
- Also run on `test_hand` crops built from the frozen test set (same crop rule), so the number used later is from frozen data.

### 5. Export
`torch.onnx.export(model.eval(), dummy_1x3x96x96, "gesture_s1.onnx", opset_version=13, input_names=["input"], output_names=["logits"])`, then `onnxsim`. Output is logits; softmax happens in the browser (one line), so the same file serves both argmax and confidence.

---

## Acceptance criteria
- [ ] Parameter count printed and ≤ 100,000
- [ ] Distilled and `--no-teacher` runs both finished; val and test_hand accuracy recorded for each
- [ ] Confusion matrix saved
- [ ] `gesture_s1.onnx` (input 1×3×96×96, output 1×6) attached to release `models-v1`
- [ ] Class order in `classes.json` matches the ONNX output order (checked with 6 known crops)
- [ ] `docs/decisions/ADR-007-gesture-classifier.md` records T, weights, logit method, results

## Deliverables
- `ml/src/tinyvision/gesture_net.py`, `ml/scripts/06_train_gesture.py`, `ml/notebooks/tvw-gesture.ipynb`
- `gesture_s1.onnx`, `gesture_s1b.onnx` (no teacher), confusion matrices
- ADR-007

## Risks and fallbacks
| Risk | Fallback |
|---|---|
| Accuracy below 85% on test_hand | widen to 1.5× channels (~170K params, still ~170 KB uint8); more own frames |
| Good on HaGRID, bad on own frames | add own-frame crops to train; more colour jitter |
| Distillation not better than no-teacher | try T=2, or ship the better one and say so honestly |
| no_gesture class eats real gestures | lower its weight in CE or cap its samples |
| Colab disconnects | resume from Drive checkpoint; or run on Kaggle GPU 1 |

---

## Git
- **Issue title:** Train tiny CNN gesture classifier with knowledge distillation
- **Labels:** `type: feature`, `area: models`, `priority: high`
- **Branch:** `feat/gesture-tiny-cnn-distillation`
- **Example commits:**
  - `feat(gesture): add depthwise separable tiny cnn under 100k params`
  - `feat(gesture): precompute teacher logits for distillation`
  - `feat(gesture): train with kl distillation and no-teacher baseline`
  - `feat(gesture): export classifier to onnx with logits output`
- **PR title:** `feat(gesture): add distilled tiny cnn gesture classifier`
- **Issue body:**
  ```markdown
  ## Goal
  ~80K-param CNN on 96×96 hand crops, 6 gestures, distilled from MobileNetV2.
  ## Spec
  docs/plan/07-gesture-classifier.md
  ## Acceptance criteria
  - [ ] ≤100K params
  - [ ] distilled vs no-teacher numbers
  - [ ] confusion matrix
  - [ ] ONNX in release models-v1
  ```
- **PR checklist additions:** parameter count, accuracy table, confusion matrix image.
