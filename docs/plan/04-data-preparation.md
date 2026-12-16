# Person and hand dataset with a frozen test set

## Goal
A complete, cloud-hosted dataset where **every training image has both person and hand boxes**, a set of 96×96 hand crops labelled with 6 gesture classes, and a **frozen test set** fixed before any model is trained. All of it is built inside a Kaggle notebook and saved as Kaggle outputs/datasets; nothing large is downloaded to the MacBook.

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
- `02-repo-and-tooling.md` and `03-cloud-training-setup.md` done (Kaggle GPU unlocked, bootstrap cell works).
- Paths this work touches: `ml/scripts/01_prepare_data.py`, `ml/src/tinyvision/data/*.py`, `ml/configs/data.yaml`, `ml/configs/gesture_classes.yaml`, `data/test_manifest.json` (committed: only file names and hashes, no images).

---

## Theory

### 1. What each model needs to learn
```
 DETECTOR (FastestDet)                    GESTURE CLASSIFIER (tiny CNN)
 input: whole image, 352×352              input: one hand crop, 96×96
 target: every person box + every         target: one of 6 labels
         hand box in the image
 ─► needs COMPLETE box labels             ─► needs many labelled crops
```

### 2. The missing-label trap (and why we fill labels first)
A detector learns from what is labelled **and** from what is not: every unlabelled region counts as "background". Our two sources each miss one class:

```
              person boxes   hand boxes
 HaGRID           ✗              ✓       ← people are clearly in every image
 COCO             ✓              ✗       ← hands are visible in many images
```
Train on that mix and the model is punished for finding people in HaGRID and hands in COCO, so it learns to miss them. The fix is to fill the gaps before training any detector:

```
 HaGRID image ──► COCO-pretrained YOLO11n (class "person") ──► add person boxes
 COCO image   ──► hand detector (HaGRID's YOLOv10n hands, or our quick one) ──► add hand boxes
                              │
                              ▼
            every image now has person + hand labels → train the teacher
```
This step uses only pretrained models, so it costs minutes, not hours.

### 3. Why the test set is frozen first
If test images leak into training, or the test set changes between rungs, the shrink-ladder numbers stop meaning anything. Rules:
- Choose test images **before** training. Store their names and SHA-1 hashes in `data/test_manifest.json` (committed).
- HaGRID test images come from **held-out people** (`user_id`), so the model has never seen that person's hands or room.
- Every rung S0–S4 is scored on exactly these files.

### 4. Gesture classes
| Our label | HaGRID class(es) | Why |
|---|---|---|
| `palm` | palm | open hand, very distinct |
| `fist` | fist | closed hand |
| `thumbs_up` | like | thumb up |
| `peace` | peace | two fingers in a V |
| `one` | one | one finger up |
| `no_gesture` | no_gesture + a capped sample of call, rock, ok, mute, dislike | teaches "a hand, but none of the five" |

Left out on purpose: stop / stop_inverted (look like palm), two_up and peace_inverted (look like peace), three / three2 / four (differ by one finger). Mixing look-alikes into `no_gesture` would confuse the small model; check the confusion matrix later and adjust.

### 5. Sizes (all estimates)
| Part | Count | Notes |
|---|---|---|
| HaGRID images, 6 classes | ~10,000 per class → ~60,000 | from the 384p 500k sample (13.4 GB zip, 509,323 images, 19 classes, split by `user_id`) |
| COCO 2017 train images with people | ~30,000 | only images with at least one non-crowd person box |
| Own phone frames | 200–300 | friends in Indian indoor light, 0.5–4 m, with consent |
| Detector training set | ~90,000 images | ~5–8 GB as JPEG at ≤ 640 px |
| Gesture crops | ~60,000–80,000 | 96×96 JPEG, a few hundred MB |
| Frozen test set | ~1,000–1,100 images | 500 COCO val2017 person + 500 HaGRID held-out users + 50–100 own frames |

---

## Tasks

### 1. Data notebook `tvw-data-prepare` (Kaggle, internet on, GPU for steps 5–6)
Use the bootstrap cell from `03-cloud-training-setup.md`, then call `python ml/scripts/01_prepare_data.py --stage <name>` for each stage below. Each stage is idempotent (skips work already done) so a restarted session continues.

### 2. Stage `hagrid`: download, subsample, resize
```python
# list files first: the exact zip/annotation names must be read, not guessed
from huggingface_hub import list_repo_files, hf_hub_download
files = list_repo_files("cj-mills/hagrid-sample-500k-384p", repo_type="dataset")
print(files)
```
Then download into `/tmp` (not `/kaggle/working`), unzip there, and:
1. Load the per-class annotation JSON. HaGRID format: per image `bboxes` as normalised `[top-left x, top-left y, width, height]`, `labels` (one per box, e.g. `"like"` or `"no_gesture"`), `user_id`.
2. **Split by `user_id` first**: hold out a random 3–5% of users for the test set; everything else is the training pool.
3. From the training pool, sample up to 10,000 images per kept class (palm, fist, like, peace, one, no_gesture) plus up to 2,000 in total from call, rock, ok, mute, dislike.
4. Re-save each image at ≤ 640 px on the long side, JPEG quality 90, to `/kaggle/working/data/images/hagrid/`.
5. Write hand boxes in YOLO format, class 1 = hand, for **every** box (gesture and no_gesture hands): `1 cx cy w h` with `cx = x + w/2`, `cy = y + h/2`.
6. Keep a side table `hagrid_hands.csv`: image, box, HaGRID label, our gesture label, user_id. Step 7 uses it for crops.
7. Delete the zip from `/tmp` when done.

### 3. Stage `coco`: person images only
Two options; prefer A if it works.
- **A. Attach an existing COCO 2017 Kaggle dataset.** Search Kaggle Datasets for "COCO 2017" and attach one that contains `train2017/`, `val2017/` and `annotations/instances_*2017.json` (I could not confirm a specific one from here; check the file list before attaching).
- **B. Fetch only what we need from cocodataset.org.** Download `annotations_trainval2017.zip` (about 241 MB; URL on cocodataset.org → Download), then fetch only the chosen images one by one from their `coco_url`:
```python
from pycocotools.coco import COCO
import random, concurrent.futures as cf, requests, pathlib
coco = COCO("/tmp/annotations/instances_train2017.json")
pid = coco.getCatIds(catNms=["person"])[0]
ids = [i for i in coco.getImgIds(catIds=[pid])
       if any(not a["iscrowd"] and a["area"] > 32*32
              for a in coco.loadAnns(coco.getAnnIds(imgIds=i, catIds=[pid])))]
random.seed(0); ids = random.sample(ids, 30_000)
def fetch(i):
    info = coco.loadImgs(i)[0]
    out = pathlib.Path("/kaggle/working/data/images/coco") / info["file_name"]
    if not out.exists():
        out.write_bytes(requests.get(info["coco_url"], timeout=30).content)
with cf.ThreadPoolExecutor(32) as ex: list(ex.map(fetch, ids))
```
Write person boxes as class 0 (`0 cx cy w h`, from COCO's `[x, y, w, h]` in pixels divided by image size). Skip `iscrowd=1` boxes. Resize like HaGRID.

### 4. Stage `own`: your own frames
Done by people, not the agent:
1. Ask each friend for consent to be recorded for training and testing; nobody is recorded without a yes.
2. On the budget phone, record short videos indoors (tube light, warm bulbs, window behind), at 0.5, 1.5, 3 and 4 m, each person showing the five gestures and a relaxed hand.
3. Extract 200–300 frames (about 2 per second), on the MacBook (`ffmpeg -i in.mp4 -vf fps=2 frames/%05d.jpg`): small, so fine locally.
4. Upload as a **private Kaggle dataset** `tvw-own-frames` (never to git):
   ```bash
   kaggle datasets init -p own_frames          # edit dataset-metadata.json: title, id
   kaggle datasets create -p own_frames        # private by default
   kaggle datasets version -p own_frames -m "add 120 frames from second session"
   ```
5. Labels: let the filled-label models (step 5) pre-label, then correct by hand in a local labelling tool (for example Label Studio), and upload the corrected labels as a new dataset version.
6. Split by person: frames of roughly one third of the people go to the test set.

### 5. Stage `fill_persons`: person boxes on HaGRID images (GPU)
```python
from ultralytics import YOLO
m = YOLO("yolo11n.pt")                              # COCO-pretrained; class 0 = person
for r in m.predict(source=hagrid_dir, classes=[0], conf=0.40, iou=0.6,
                   imgsz=640, stream=True, verbose=False, device=0):
    append_boxes(r.path, cls=0, xywhn=r.boxes.xywhn.tolist())   # into the same label file
```
Use a larger model (`yolo11s.pt` or `yolo11m.pt`) here if time allows: better labels, still minutes. These are labels for training only; the size of this labelling model does not matter.

### 6. Stage `fill_hands`: hand boxes on COCO images (GPU)
- **Option A (preferred):** HaGRID's released YOLOv10n hands detector (linked from the HaGRID README, reported 87.9 mAP on their data). Read its licence first. Run it like step 5, `conf=0.40`, write class 1.
- **Option B (self-contained fallback, ~20–30 min):** train a quick hand-only YOLO11n on the HaGRID hand boxes from step 2 (`imgsz=416`, 5 epochs), then run it on the COCO images.

Spot-check 50 random images of each source by drawing the boxes (`ml/scripts/01_prepare_data.py --stage preview` writes a contact sheet to `/kaggle/working/preview/`). Record precision by eye in the PR (e.g. "48/50 person boxes correct").

### 7. Stage `crops`: gesture crops
For each gesture-labelled hand in `hagrid_hands.csv` and in own frames:
```
 box (normalised) ─► to pixels in the stored image ─► grow by 20% each side
   ─► make it square (longer side) ─► clamp to image ─► crop ─► resize 96×96
```
Also write **2 jittered copies** per hand: shift the box centre by up to ±10% and scale by 0.85–1.15. At inference the classifier sees the detector's slightly-off boxes, not perfect ones; jitter teaches it to cope.

Write `crops/{train,val}/<label>/<id>.jpg` and a tarball `gesture_crops.tar` for Colab.

### 8. Stage `testset`: freeze it
| Part | Source | Scored for |
|---|---|---|
| `test_person` | 500 COCO **val2017** images with people (official boxes) | person AP@0.5 |
| `test_hand` | 500 HaGRID images from held-out `user_id`s (official hand boxes and labels) | hand AP@0.5, gesture accuracy on crops from these boxes |
| `test_own` | 50–100 own frames from held-out friends, fully labelled by hand | all three; the "real conditions" number |

Write `data/test_manifest.json`:
```json
{"version": 1, "created": "2026-12-16",
 "parts": {"test_person": [{"file": "000000000139.jpg", "sha1": "…"}], "test_hand": [...], "test_own": [...]}}
```
Commit only this manifest. The images live in the Kaggle dataset `tvw-testset` (private), version 1. Never change version 1; if you must add images, make version 2 and re-score every rung.

Why person AP only on COCO and hand AP only on HaGRID: those are the parts with human-made labels for that class. Filled labels are good enough to train on, not to grade with.

### 9. Stage `export`: write the training views
- Ultralytics layout: `data/yolo/images/{train,val}/…`, `data/yolo/labels/{train,val}/…`, and `ml/configs/data.yaml`:
  ```yaml
  path: /kaggle/input/tvw-data-prepare/data/yolo
  train: images/train
  val: images/val
  names: {0: person, 1: hand}
  ```
- FastestDet layout (image and `.txt` in the same folder, plus path lists and names file) is created at training time from the same files by `04_train_student.py`, using symlinks, so the data is stored once.
- Validation split: 5% of the training pool, split by `user_id` for HaGRID.

### 10. Save outputs
Click **Save Version → Save & Run All**. The output (`/kaggle/working/data`, under 20 GB) becomes the input every training notebook attaches. Optionally also "New Dataset" from this output, named `tvw-train-v1`, for clearer versioning.

---

## Acceptance criteria
- [ ] Every training image has a label file with classes 0 (person) and/or 1 (hand), and the filled boxes were spot-checked (counts in the PR)
- [ ] HaGRID train/val/test split by `user_id`, no user in two splits (asserted in code)
- [ ] `data/test_manifest.json` committed with hashes; test images in a private Kaggle dataset, version 1
- [ ] Gesture crops exist for 6 classes with counts per class printed in the PR; jittered copies included
- [ ] Own frames recorded with consent, uploaded privately, split by person
- [ ] No image, crop or frame committed to git
- [ ] Total output under 20 GB; sizes and counts recorded in `docs/decisions/ADR-004-dataset.md`

## Deliverables
- `ml/scripts/01_prepare_data.py` with stages `hagrid, coco, own, fill_persons, fill_hands, crops, testset, export, preview`
- Kaggle outputs/datasets: `tvw-data-prepare` (or `tvw-train-v1`), `tvw-testset` v1, `tvw-own-frames`
- `ml/configs/data.yaml`, `ml/configs/gesture_classes.yaml`, `data/test_manifest.json`, `gesture_crops.tar`

## Risks and fallbacks
| Risk | Fallback |
|---|---|
| Hugging Face download slow or blocked from Kaggle | download only the class zips needed if the sample is split by class (check the file list); else use HaGRID's own download script for the 6 classes at a light resolution |
| HaGRID hand detector link slow or licence unclear | Option B: train a quick hand-only YOLO11n |
| COCO image fetch rate-limited | lower threads to 8; or use a Kaggle COCO dataset |
| `/kaggle/working` near 20 GB | store at 512 px; drop to 7,000 images per class |
| Not enough friends' frames | still freeze a small own test part (even 30 frames) and say so |

---

## Git
- **Issue title:** Prepare person and hand dataset with a frozen test set
- **Labels:** `type: feature`, `area: data`, `priority: high`
- **Branch:** `feat/data-person-hand-dataset`
- **Example commits:**
  - `feat(data): subsample hagrid by class and split by user id`
  - `feat(data): fetch coco 2017 person images and boxes`
  - `feat(data): fill person boxes on hagrid with pretrained yolo11n`
  - `feat(data): fill hand boxes on coco with hand detector`
  - `feat(data): cut padded and jittered 96px gesture crops`
  - `feat(data): freeze test set manifest v1`
- **PR title:** `feat(data): build person and hand dataset with frozen test set`
- **Issue body:**
  ```markdown
  ## Goal
  Complete person+hand labels on ~90K images, 6-class gesture crops, and a frozen,
  subject-disjoint test set; all stored as private Kaggle outputs.
  ## Spec
  docs/plan/04-data-preparation.md
  ## Acceptance criteria
  - [ ] filled labels spot-checked
  - [ ] user_id split asserted
  - [ ] test manifest v1 committed
  - [ ] crop counts per class reported
  - [ ] nothing but manifests and code in git
  ```
- **PR checklist additions:** class counts table; contact-sheet screenshots of filled labels (no faces of friends in the PR: use HaGRID/COCO examples only).
