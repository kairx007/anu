# Evaluation harness and results tables

## Goal
One Node.js script that loads the **exact files the browser loads** (with TF.js) and measures every rung of both modes on the **frozen test set**, writing `results.json`, two Markdown tables (one per mode) and a size-vs-accuracy chart with a 1 MB line. These numbers are the ones shown in the demo and in the app's stats overlay.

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
- `04-data-preparation.md`: frozen test set (`test_person` 500 COCO val2017 images, `test_hand` 500 HaGRID images from held-out user_ids, `test_own` 50–100 own frames) with `manifest.json` (sha1 per file) and labels.
- `08-export-and-quantisation.md`: rung folders under `web/public/models/{quick,full}/` and raw `.bin` copies under `artefacts/`.
- `eval/` package from file 02 (`@tensorflow/tfjs-node` 4.22.0, fallback `@tensorflow/tfjs-backend-wasm`; `sharp` for image decode).
- The Quick-mode table can be built **as soon as** `test_person` and the Quick rungs exist, before any training.

---

## Theory

### 1. Why evaluate in JavaScript on the shipped files
Python metrics tell you about the PyTorch model. The judges see the TF.js model after NHWC conversion, quantisation and gzip. Any bug in those steps (wrong input range, swapped channels, broken head after uint8) only shows up if you measure the shipped files. So the harness decodes, resizes and post-processes **with the same JS code the browser uses** (imported from `web/src/engine/`), only the tensor backend differs.

### 2. AP@0.5 from first principles
For one class:
```
 1. Run the model on every test image; collect all predicted boxes with scores.
 2. Sort all predictions by score, highest first.
 3. Walk the list: a prediction is a true positive (TP) if it overlaps an unmatched
    ground-truth box of that class with IoU ≥ 0.5; else a false positive (FP).
    Each ground-truth box can be matched once.
 4. After each prediction: precision = TP/(TP+FP), recall = TP/(all ground truth).
 5. AP = area under the precision-recall curve (all-points interpolation:
    make precision non-increasing from the right, then sum precision × Δrecall).

 IoU = area(A ∩ B) / area(A ∪ B)
```
Use a low score threshold (0.01) for AP so the curve is complete; the app's display threshold (~0.4) is a separate setting. mAP@0.5 is the mean of the per-class APs. Our numbers are VOC-style AP@0.5; label them so, they are not COCO mAP@[.5:.95].

### 3. Gesture accuracy
On `test_hand`, crops are made from the ground-truth hand boxes with the same 20% padding rule (isolates the classifier), and separately from **detected** boxes (end-to-end: a missed hand counts as wrong). Report both; the end-to-end one is the honest system number.

### 4. What each mode's table shows
**Quick (person only):**
| Rung | Model | Size (gz) | Person AP@0.5 | Δ vs S0 |
|---|---|---|---|---|
| S0 | YOLO11n pretrained | | | – |
| S1 | FastestDet COCO fp32 | | | |
| S2 | fp16 | | | |
| S3 | uint8 (shipped) | | | |

**Full (person + hand + gestures):**
| Rung | Size (gz, det+gest) | Person AP | Hand AP | Gesture acc (GT crops) | Gesture acc (end-to-end) | Δ vs S0 |
|---|---|---|---|---|---|---|
| S0 teachers | | | | | | – |
| S1b no teacher | | | | | | |
| S1 distilled fp32 | | | | | | |
| S2 fp16 | | | | | | |
| S3 uint8 | | | | | | |
| S4 fixes | | | | | | |

Load time and fps are **not** measured here (they depend on network and phone); file 12 adds them to the same `results.json`.

Note for Quick: the pretrained FastestDet was trained on COCO, so `test_person` (COCO val2017) favours it. Also report Quick person AP on `test_own` so the judges see real-world numbers.

---

## Tasks

### 1. `eval/src/load.js`
- Load a rung folder with `tf.loadGraphModel('file://.../model.json')`. For `.bin.gz`-only folders, pass the same `fetchFunc` idea as the browser (read file, gunzip with `zlib.gunzipSync`).
- Backend: try `@tensorflow/tfjs-node`; if it fails to install (native build), use `@tensorflow/tfjs-backend-wasm` and log which one ran. Results must be identical within float noise either way.

### 2. `eval/src/detect.js`
Import `preprocess`, `decode`, `nms` from `web/src/engine/` (file 10). Do not reimplement. Mode config tells which class channels to read (Quick: COCO class 0 → channel index 5 of 85; Full: channels 5 and 6).

### 3. `eval/src/ap.js`
Theory 2, with unit tests: a perfect prediction set gives AP 1.0; no predictions gives 0; a hand-computed 3-box example gives the expected value.

### 4. `eval/src/gesture.js`
Crop from the original-resolution image (sharp), pad 20%, square, resize 96, `/255`, run classifier, argmax. Confusion matrix per rung.

### 5. `eval/run.js`
```bash
node eval/run.js --mode quick --rungs s0,s1,s2,s3 --test data/test   # works before training
node eval/run.js --mode full  --rungs s0,s1b,s1,s2,s3,s4 --test data/test
```
- First verify `manifest.json` sha1s; refuse to run if any test file changed (frozen means frozen).
- Write `results/results.json` (`{mode, rung, files, bytes_gz, person_ap, hand_ap, gesture_acc_gt, gesture_acc_e2e, backend, date, git_sha}`).
- Write `results/quick.md`, `results/full.md` tables.
- Copy `results.json` to `web/public/results.json` so the app can show the numbers.

### 6. `eval/src/chart.js` → `results/size-vs-accuracy.svg`
Hand-written SVG (no chart library): x = size in KB (log scale), y = person AP (Quick) and a second chart with gesture accuracy (Full); one dot per rung labelled S0–S4; vertical dashed line at 1,000 KB labelled "1 MB limit". Light and dark readable (use `currentColor` for text).

### 7. CI
Add a job that runs the `ap.js` unit tests only (no test data in CI). The full eval runs locally or in a Kaggle CPU notebook.

---

## Acceptance criteria
- [ ] Quick table filled for S0–S3 from shipped files (possible before any training)
- [ ] Full table filled for every rung that exists; missing rungs marked "not built" with reason
- [ ] Unit tests for IoU and AP pass in CI
- [ ] Manifest check refuses a changed test set
- [ ] `results.json` copied to `web/public/`; chart SVG renders with the 1 MB line
- [ ] Every number labelled with backend, date and git commit

## Deliverables
- `eval/` (load, detect, ap, gesture, chart, run), tests
- `results/results.json`, `results/quick.md`, `results/full.md`, `results/size-vs-accuracy.svg`
- `web/public/results.json`

## Risks and fallbacks
| Risk | Fallback |
|---|---|
| tfjs-node native install fails | wasm backend (slower, same numbers) |
| Full eval too slow on 1,000 images | run on Kaggle CPU notebook; or evaluate S2 on 300 images and say so |
| AP code disagrees with Python eval by a lot | check box format (cx,cy,w,h vs x1,y1,x2,y2) and NMS threshold first |
| Teacher S0 tfjs file missing | S0 row from Python Ultralytics `val`, marked "Python" |

---

## Git
- **Issue title:** Build evaluation harness and per-mode results tables
- **Labels:** `type: feature`, `area: eval`, `priority: high`
- **Branch:** `feat/eval-harness-results`
- **Example commits:**
  - `feat(eval): load shipped tfjs rungs with gzip-aware loader`
  - `feat(eval): compute voc-style ap at iou 0.5 with unit tests`
  - `feat(eval): add gesture accuracy on ground-truth and detected crops`
  - `feat(eval): write per-mode tables and size versus accuracy chart`
  - `test(eval): verify frozen test set hashes before running`
- **PR title:** `feat(eval): add tfjs evaluation harness with quick and full tables`
- **PR checklist additions:** both tables pasted in the PR, chart image, backend used.
