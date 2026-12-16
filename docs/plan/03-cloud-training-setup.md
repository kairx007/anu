# Kaggle notebooks and Colab backup for all training

## Goal
Every heavy job runs in the cloud, not on the MacBook: dataset downloads, label filling, all four training runs (YOLO11n, MobileNetV2, FastestDet, tiny CNN), pseudo-labelling, and the model export. Kaggle notebooks on GPU are the primary place; free Google Colab is the backup and the second, parallel track. The training code lives in the git repository and is pulled into each notebook, so notebooks stay thin and reproducible. Trained weights come back to the repository (small files) or a GitHub Release (large files).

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
- `02-repo-and-tooling.md` done (repository exists, `ml/requirements/train.txt` committed).
- A Kaggle account with a **verified phone number** (needed to unlock GPUs).
- A Google account for Colab (backup).
- Paths this work touches: `ml/notebooks/`, `ml/src/tinyvision/cloud.py`, `docs/decisions/ADR-003-compute.md`.

---

## Theory: what a cloud notebook gives you, and what it takes away

```
 ┌─────────────────────── Kaggle notebook session ───────────────────────┐
 │  GPU: 2 × NVIDIA T4 (16 GB each)        RAM ≈ 29–30 GB, 4 vCPUs       │
 │                                                                       │
 │  /kaggle/input/…    read-only   ← datasets and other notebooks'       │
 │                                    outputs you "Add Input"            │
 │  /kaggle/working/   ≤ 20 GB     → saved as this notebook's OUTPUT     │
 │                                    when you "Save Version"            │
 │  /tmp               scratch     wiped when the session ends           │
 │                                                                       │
 │  internet: OFF by default → switch ON for pip, git clone, downloads   │
 └───────────────────────────────────────────────────────────────────────┘
```

Limits as published by a comparison article updated 28 November 2026 (check the live numbers in Kaggle's settings or with `kaggle quota` on the day):

| | Kaggle (free) | Colab (free) |
|---|---|---|
| GPU | 2 × T4 (single P100 retired 15 Sep 2026) | usually 1 × T4, not guaranteed |
| GPU time | 30 h per week, rolling, resets Saturday 00:00 UTC | unpublished, changes with demand |
| Longest session | 12 h | up to ~12 h, often less under load |
| Idle timeout | ~20 min of interactive inactivity | ~90 min |
| Runs with the browser closed | yes: "Save & Run All (Commit)" | no on the free tier |
| Persistent disk | `/kaggle/working` up to 20 GB per saved version | none; save to Google Drive |
| Phone verification | required for GPU | not required |

Three consequences shape the whole plan:

1. **Long training must be a commit run** ("Save Version → Save & Run All"). It keeps running after you close the laptop and saves `/kaggle/working` as a versioned output. Interactive sessions die after ~20 minutes idle.
2. **Never fill `/kaggle/working` with raw data.** The HaGRID sample zip alone is 13.4 GB. Download and unzip into `/tmp`, keep only the subset we need (resized), write that to `/kaggle/working`, delete the zip.
3. **Data moves between notebooks as outputs.** A notebook's saved output can be attached to another notebook as an input. So the data notebook runs once; every training notebook attaches its output read-only. Nothing large ever touches the MacBook.

### Our GPU budget (all estimates; time one epoch first)
| Job | Where | Time on a T4 (estimate) |
|---|---|---|
| Download + unzip + subsample HaGRID, fetch COCO person images | Kaggle, CPU is enough | 20–40 min |
| Fill missing labels (YOLO11n COCO for persons, HaGRID hand detector for hands) | Kaggle GPU | 15–30 min |
| YOLO11n teacher, ~90K images, 416–640 px, 10–15 epochs | Kaggle GPU (both T4s) | 1.5–3 h |
| Pseudo-label with the teacher | Kaggle GPU | 15–30 min |
| FastestDet student | Kaggle GPU | 1–1.5 h |
| MobileNetV2 gesture teacher | Colab GPU (parallel) | 15–20 min |
| Tiny CNN gesture student (KD) | Colab GPU (parallel) | 10–15 min |
| QAT fine-tune (only if needed) | Kaggle GPU | 20–40 min |
| **Total** | | **~4–6 GPU h** of the 30 h weekly Kaggle quota |

**Rule:** before any full run, time **one epoch on 5,000 images**. If a full epoch would take more than ~15 minutes, drop to 416 px or use fewer images.

---

## Tasks

### 1. One-time Kaggle account setup
1. Kaggle → Settings → verify phone number (unlocks GPU).
2. Settings → API → "Create New Token" downloads `kaggle.json`. On the MacBook:
   ```bash
   pip install kaggle
   mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
   kaggle quota            # if your CLI version supports it; else check Settings
   ```
   `kaggle.json` is a secret: it is in `.gitignore`; never commit or paste it.
3. If the GitHub repository is private: create a fine-grained GitHub token with read-only access to that one repo, and store it in the notebook under Add-ons → Secrets as `GITHUB_TOKEN`.

### 2. A standard first cell for every notebook (`ml/notebooks/_bootstrap.md` documents it)
```python
# Settings drawer: Accelerator = GPU T4 x2 (or None for CPU jobs), Internet = On
import os, subprocess, sys
REPO = "https://github.com/<owner>/anu"
REF  = "main"            # or a branch / commit SHA for reproducibility
# private repo: from kaggle_secrets import UserSecretsClient
#               tok = UserSecretsClient().get_secret("GITHUB_TOKEN")
#               REPO = REPO.replace("https://", f"https://{tok}@")
subprocess.run(["git", "clone", "--depth", "1", "--branch", REF, "--recurse-submodules",
                REPO, "/kaggle/working/src"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r",
                "/kaggle/working/src/ml/requirements/train.txt"], check=True)
sys.path.insert(0, "/kaggle/working/src/ml/src")
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
```
The code is cloned, not copied into the notebook: one source of truth, and the PR that changes a script also changes what the next notebook run does. Record the commit SHA the run used in its output (`git rev-parse HEAD > /kaggle/working/RUN_COMMIT`).

### 3. Notebooks to create (each is a thin wrapper that calls one script)
| Notebook (Kaggle title) | Accelerator | Inputs attached | Calls | Output (saved version) |
|---|---|---|---|---|
| tvw-data-prepare | None (CPU) then GPU for label filling | none (downloads from the web) | `01_prepare_data.py` | `/kaggle/working/data/` ≈ 5–10 GB (estimate) |
| tvw-teacher-detector | GPU T4 ×2 | tvw-data-prepare output | `02_train_teacher.py` | `teacher_yolo11n.pt`, training curves |
| tvw-pseudo-label | GPU | data + teacher outputs | `03_pseudo_label.py` | `labels_pseudo/` |
| tvw-student-detector | GPU | data + pseudo-label outputs | `04_train_student.py` | `fastestdet_2cls_best.pth`, logs, ONNX |
| tvw-export | None (CPU) | student + gesture outputs | `05_export.py` | TF.js folders for S0–S4 |
| tvw-qat (optional) | GPU | data + student outputs | `qat_finetune.py` | `fastestdet_2cls_qat.pth` |

On Colab (parallel track):
| Colab notebook | Inputs | Calls | Output |
|---|---|---|---|
| tvw-gesture.ipynb | hand-crop tarball (see step 5) | `06_train_gesture.py` | `gesture_teacher_mnv2.pt`, `gesture_student_tiny.pt`, ONNX |

### 4. Run long jobs as commit runs, with a checkpoint every epoch
- Develop interactively on a small slice (`--limit 2000`), then click **Save Version → Save & Run All (Commit)** for the full run.
- Every training script writes `last.pt` every epoch and `best.pt` when validation improves, into `/kaggle/working/` (Kaggle) or `/content/drive/MyDrive/tvw/` (Colab).
- Every training script accepts `--resume path/to/last.pt`. If a session dies, start a new version with the previous output attached and resume.
- Ultralytics already does this (`runs/detect/<name>/weights/last.pt`, `model.train(resume=True)`); point `project=` at `/kaggle/working/runs`.

### 5. Colab as backup and parallel track
```python
from google.colab import drive; drive.mount('/content/drive')
!git clone --depth 1 https://github.com/<owner>/anu /content/src
!pip install -q -r /content/src/ml/requirements/train.txt
```
Move data from Kaggle to Colab without the MacBook: the data notebook also writes a small `gesture_crops.tar` (96×96 crops, a few hundred MB, estimate). Download it once from the Kaggle output page into Google Drive (or `kaggle kernels output <owner>/tvw-data-prepare -p /content/data` inside Colab with your Kaggle token stored as a Colab secret).

Colab disconnects: keep the browser tab active, save checkpoints to Drive every epoch, resume with `--resume`.

### 6. Bring results back to the repository
On the MacBook, only small files are downloaded:
```bash
kaggle kernels output <owner>/tvw-student-detector -p artefacts/student
kaggle kernels output <owner>/tvw-export            -p artefacts/export
```
- TF.js folders for S1–S4 (each < 1.3 MB) → commit to `web/public/models/`.
- `.pt` / `.pth` / ONNX / S0 TF.js → attach to a GitHub Release (`models-v1`), never commit.
- Write which notebook version produced each file into `results/provenance.json`:
  ```json
  {"detector_s1": {"notebook": "tvw-student-detector", "version": 3, "commit": "abc1234"}}
  ```

### 7. Write the decision record
`docs/decisions/ADR-003-compute.md`: Kaggle primary, Colab parallel/backup, measured time of one epoch for each model, and the final image size and epoch counts chosen.

---

## Acceptance criteria
- [ ] Kaggle GPU unlocked; quota checked and written in ADR-003 with the date
- [ ] Bootstrap cell clones the repo and installs `train.txt` in a fresh Kaggle and Colab session
- [ ] Every training script supports `--limit`, `--resume` and writes a checkpoint every epoch
- [ ] A commit run survives closing the browser (tested with a 5-minute dummy job)
- [ ] One-epoch timing on 5,000 images recorded for YOLO11n and FastestDet
- [ ] Download of outputs to the MacBook works with `kaggle kernels output`
- [ ] No secret (Kaggle token, GitHub token) appears in any notebook or commit

## Deliverables
- `ml/notebooks/tvw-*.ipynb` (thin wrappers), `ml/notebooks/_bootstrap.md`
- `ml/src/tinyvision/cloud.py` (paths that work on Kaggle, Colab and local: detects `/kaggle/working` vs `/content`)
- `docs/decisions/ADR-003-compute.md`, `results/provenance.json`

## Risks and fallbacks
| Risk | Fallback |
|---|---|
| Kaggle GPU quota runs out | Colab free; reduce epochs; skip S1b and QAT |
| Interactive session dies while idle | always use commit runs for anything over ~15 min |
| `/kaggle/working` exceeds 20 GB | keep raw zips in `/tmp`; store images resized to 640 px long side as JPEG quality 90 |
| Colab gives no GPU | run the gesture notebook on Kaggle after the detector finishes (GPU 1 of the T4 pair is idle during single-GPU jobs; with `CUDA_VISIBLE_DEVICES=1` a second job can share the session) |
| Kaggle UI changed and a button has another name | the concepts stay: GPU accelerator, internet toggle, attach input, saved version output |

---

## Git
- **Issue title:** Set up Kaggle notebooks and Colab backup for all training
- **Labels:** `type: infra`, `area: models`, `priority: high`
- **Branch:** `chore/cloud-kaggle-notebooks`
- **Example commits:**
  - `chore(cloud): add kaggle and colab bootstrap cells`
  - `feat(cloud): add resumable checkpointing to training scripts`
  - `docs(cloud): record gpu quota and one-epoch timings`
- **PR title:** `chore(cloud): run all training in kaggle notebooks with colab backup`
- **Issue body:**
  ```markdown
  ## Goal
  All downloads, training, pseudo-labelling and export run in Kaggle (Colab as backup and
  parallel track). Code is cloned from the repo; outputs flow between notebooks as inputs.
  ## Spec
  docs/plan/03-cloud-training-setup.md
  ## Acceptance criteria
  - [ ] GPU unlocked, quota recorded
  - [ ] bootstrap works on Kaggle and Colab
  - [ ] resumable checkpoints every epoch
  - [ ] one-epoch timings recorded
  ```
- **PR checklist additions:** links to the Kaggle notebook versions used; confirm no tokens in notebooks.
