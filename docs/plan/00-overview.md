# Tiny in-browser vision for PS7: build plan overview

This folder is the complete build plan for the Kaya hackathon PS7 entry. Every file can be read on its own. This file is the map: the system, the repository, the order of work, the 24-hour timeline and the decisions behind them.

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

## 1. How to use these files

### For the human team
1. Read this file and `01-git-conventions.md` once.
2. Create the GitHub repository and the issues (`02-repo-and-tooling.md` has a script that creates one issue per file).
3. Work through the files in the order of the timeline in section 6. Several run in parallel.
4. For each file: open its issue, create its branch, hand the file to your coding agent, review the PR, squash-merge.

### For an AI coding agent (for example Claude Code)
When a human gives you one of these files, treat it as the specification for one work package.

- **Read first:** this overview, `01-git-conventions.md`, then the file you were given. Every file repeats the project context, so you never need the chat history.
- **Scope:** do only what the file's "Tasks" section asks. If something outside it is needed, write it under "Follow-ups" in the PR description instead of doing it.
- **Branch and commits:** use the branch name, commit style and PR template given in the file's "Git" section. Never put the word "phase" into git names or titles.
- **Measure, do not invent:** never write an accuracy, size, fps or load-time number into code, README or slides unless a script in this repository produced it. Put measured numbers into `results/results.json` and read them from there.
- **Pin versions:** install the exact versions in section 8 unless the file says otherwise. If an install fails, record the error in the PR and try the documented fallback; do not silently upgrade.
- **Stop and ask the human when:** a dataset licence or download needs a sign-in or acceptance of terms; anything would cost money (AWS, Colab Pro); a training run will clearly take longer than the GPU time this plan estimates for it (one-epoch timing shows it), or the weekly Kaggle quota would run out; any AWS resource, IAM role or GitHub secret would be created; a go/no-go check in section 6 fails; or the acceptance criteria cannot be met.
- **Never commit:** datasets, images of people, checkpoints over 10 MB, `.env` files, AWS keys or any secret.
- **Done means:** every acceptance criterion in the file is checked, CI is green, and the PR checklist is filled in.

### Structure of every work-package file
| Section | What it holds |
|---|---|
| Goal | One paragraph: what exists when this is done |
| Project context | The same summary in every file |
| Prerequisites | What must already exist, and which repository paths this work touches |
| Theory | The ideas behind the work, from first principles, with diagrams |
| Tasks | Numbered steps with commands and code sketches |
| Acceptance criteria | Checkboxes that decide "done" |
| Deliverables | Files and artefacts produced |
| Risks and fallbacks | What can go wrong and what to do then |
| Git | Issue title and body, labels, branch, example commits, PR title, PR checklist |

---

## 2. The whole system

```
 ┌──────────────────────────── OFFLINE: training (Kaggle / Colab GPU) ───────────────────────────┐
 │                                                                                                │
 │  HaGRID 384p sample ─┐                                                                         │
 │  COCO person images ─┼─► prepare + fill missing labels ─► complete person+hand labels          │
 │  own frames (Indian  ┘     (COCO-pretrained YOLO11n for persons,                               │
 │   indoor lighting)          HaGRID's hand detector for hands)                                  │
 │                                     │                                                          │
 │                                     ▼                                                          │
 │                      TEACHER detector YOLO11n (S0)  ── pseudo-labels ──► STUDENT FastestDet    │
 │                                                                         (S1, 2 classes, 352px) │
 │  hand crops (HaGRID) ─► TEACHER MobileNetV2 (S0) ── soft targets ──► STUDENT tiny CNN (S1)     │
 │                                                                                                │
 │  PyTorch ─► ONNX ─► onnx2tf ─► SavedModel ─► tensorflowjs_converter ─► fp32 / fp16 / uint8     │
 │                                                                         (S1, S2, S3, S4)       │
 │  eval harness (same TF.js files the browser loads, frozen test set) ─► results/results.json   │
 └────────────────────────────────────────────────────────────────────────────────────────────────┘
                                         │  web/public/models/…  (≈0.4 MB)
                                         ▼
 ┌──────────────────── ONLINE: AWS S3 + CloudFront (HTTPS, HTTP/2 and HTTP/3) ────────────────────┐
 │  index.html + app JS (~10 KB) + TF.js WebGL (~148 KB brotli) + models (~0.3 MB gzip)            │
 │  service worker caches everything after the first detection                                    │
 └────────────────────────────────────────────────────────────────────────────────────────────────┘
                                         │
                                         ▼
 ┌──────────────────────────── PHONE: everything below runs on-device ───────────────────────────┐
 │  camera ─► detector ─► decode + NMS ─► hand crops ─► classifier ─► smoothing ─► canvas + stats │
 │  stats overlay: phone model, model size, load time, fps, accuracy (from results.json)          │
 └────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

**Two modes in the app.** The phone part above is the **Full** mode. The **Quick** mode is the same loop with the released COCO-pretrained FastestDet, reading only its person output and skipping the hand crop and classifier. Quick needs no training, so it is built and deployed first as the always-working demo. Each mode alone stays under 1 MB and under 5 s; only the selected mode downloads on first visit.

```
                 ┌───────────── [ Quick | Full ] switch in the UI ─────────────┐
                 ▼                                                              ▼
  QUICK: pretrained FastestDet (80 COCO classes,           FULL: trained FastestDet (person, hand)
         person channel only) ≈ 218 KB gz                        + tiny CNN gestures ≈ 0.3 MB gz
         no training, ready from hour ~3                          after training (hours 4–13)
```

## 3. Shrink ladder

| Rung | Detector | Gesture classifier | Size of both (estimate) | What it proves |
|---|---|---|---|---|
| S0 | YOLO11n, person+hand, fp32 | MobileNetV2, 6 classes, fp32 | ~15 MB in PyTorch; YOLO11n in TF.js fp32 ≈ 10 MB | "the original, unshrunk model" |
| S1b (optional) | FastestDet trained on plain labels, fp32 | tiny CNN trained on plain labels | ~1.27 MB | that distillation helped |
| S1 | FastestDet distilled, fp32 | tiny CNN distilled, fp32 | ~1.27 MB (over the limit) | cost of the smaller architecture |
| S2 | fp16 | fp16 | ~0.64 MB | cost of 2-byte storage (≈ zero) |
| S3 | uint8 | uint8 | ~0.35–0.42 MB | cost of 1-byte storage |
| S4 | uint8, first/last layers fp16, clipped, QAT if needed | uint8 (+ fixes if needed) | ~0.36–0.45 MB | what we won back |

**Quick mode ladder (person only, no training):** S0 YOLO11n pretrained (TF.js export) → S1 FastestDet COCO fp32 (~975 KB) → S2 fp16 (~506 KB) → S3 uint8 (~343 KB raw, ~218 KB gzip; shipped). Sizes measured earlier on the 80-class ONNX file.

**Decision rule after S3** (measured on the frozen test set): uint8 drop under 2 points → ship S3. 2–5 points → mixed precision. Over 5 points → quantisation-aware training (QAT), or ship fp16.

**Key fact:** TF.js quantisation is **weight-only**. uint8 weights are turned back into float32 when the model loads. It shrinks the download; it does not make inference faster. Speed comes from the architecture and input size.

---

## 4. Repository layout

```
anu/
├── README.md                     project pitch, results tables (generated), how to run
├── LICENSE                       MIT for our code (see licences in section 9)
├── NOTICE.md                     third-party credits: FastestDet, Ultralytics, HaGRID, COCO
├── .github/
│   ├── ISSUE_TEMPLATE/work-package.md, bug.md
│   ├── pull_request_template.md
│   └── workflows/ci.yml, deploy.yml
├── docs/
│   ├── plan/                     these files
│   ├── decisions/                short decision records (ADR-003-compute.md …)
│   ├── perf/                     on-device measurement protocol
│   ├── deploy/                   human runbook for AWS
│   └── demo/                     script, emergency path, slides, Q&A
├── ml/
│   ├── requirements/             train.txt, export-onnx.txt, export-tfjs.txt (three environments)
│   ├── configs/                  data.yaml, gesture_classes.yaml, teacher.yaml, fastestdet_2cls.yaml
│   ├── scripts/
│   │   ├── 01_prepare_data.py    stages: hagrid, coco, own, fill_persons, fill_hands, crops, testset, export, preview
│   │   ├── 02_train_teacher.py   YOLO11n detector teacher (S0)
│   │   ├── 03_pseudo_label.py    teacher labels merged with real and filled labels
│   │   ├── 04_train_student.py   FastestDet 2-class, wraps the upstream trainer
│   │   ├── 05_export.py          ONNX → SavedModel → TF.js fp32 / fp16 / uint8 / mixed
│   │   ├── 05b_pack.py           gzip weight shards, sizes.json
│   │   └── 06_train_gesture.py   MobileNetV2 teacher + tiny CNN student (distillation)
│   ├── src/tinyvision/           data/, cloud.py, gesture_net.py, clip_weights.py, qat.py
│   ├── notebooks/                thin Kaggle/Colab notebooks (tvw-*.ipynb) that call the scripts
│   └── third_party/FastestDet/   git submodule pinned to one commit
├── eval/
│   ├── package.json
│   ├── run.js                    runs every rung of a mode on the frozen test set
│   └── src/                      load.js, detect.js, ap.js, gesture.js, chart.js (+ tests)
├── results/
│   ├── results.json              the single source of truth for every number shown
│   ├── quick.md, full.md         per-mode tables
│   └── size-vs-accuracy.svg
├── web/
│   ├── index.html
│   ├── vite.config.js
│   ├── public/
│   │   ├── sw.js                 hand-written service worker
│   │   ├── results.json          copied from results/
│   │   ├── wasm/                 TF.js wasm files (fallback backend)
│   │   └── models/
│   │       ├── quick/{s0,s1,s2,s3}/detector/          model.json + *.bin.gz
│   │       └── full/{s0,s1b,s1,s2,s3,s4}/{detector,gesture}/
│   └── src/
│       ├── main.js               boot: camera + backend + model download in parallel
│       ├── engine/               backend, modes, loader, preprocess, decode, nms, classify, smooth, pipeline
│       ├── ui/                   mode switch, rung switch, stats overlay
│       └── perf/                 local perf log
├── infra/
│   ├── static-site.yaml          CloudFormation: private S3 + CloudFront + OAC
│   └── github-oidc-role.yaml     CloudFormation: OIDC deploy role for GitHub Actions
├── scripts/
│   ├── create-labels.sh, create-issues.sh, verify-deploy.sh
│   └── check-size.mjs            CI size budget per mode
└── data/                         git-ignored: datasets, crops, test set images (never committed)
```

---

## 5. Work-package map

| File | Issue title (no "phase" anywhere) | Branch | Depends on | Effort (estimate) |
|---|---|---|---|---|
| 01-git-conventions.md | (no issue; applied by the repository setup) | – | – | – |
| 02-repo-and-tooling.md | Set up repository, tooling, CI and an end-to-end export smoke test (includes Quick mode S0–S3) | `chore/repo-tooling-setup` | none | 2–3 h |
| 03-cloud-training-setup.md | Set up Kaggle notebooks and Colab backup for all training | `chore/cloud-kaggle-notebooks` | 02 | 1 h |
| 04-data-preparation.md | Prepare person and hand dataset with a frozen test set | `feat/data-person-hand-dataset` | 03 | 1.5 h work, ~1 h cloud downloads |
| 05-teacher-models.md | Train YOLO11n and MobileNetV2 teacher and baseline models | `feat/teacher-baseline-models` | 04 | 1 h work, 1.5–3 GPU h |
| 06-student-detector.md | Train FastestDet student detector with pseudo-label distillation | `feat/detector-fastestdet-distillation` | 05 | 1 h work, 1.5–2 GPU h |
| 07-gesture-classifier.md | Train tiny CNN gesture classifier with knowledge distillation | `feat/gesture-tiny-cnn-distillation` | 04, 05 | 1 h work, ~0.5 GPU h |
| 08-export-and-quantisation.md | Export models to TF.js and build the quantisation ladder | `feat/export-tfjs-quantisation-ladder` | 06, 07 (Quick part: 02) | 2 h |
| 09-evaluation-harness.md | Build evaluation harness and per-mode results tables | `feat/eval-harness-results` | 08 (Quick table: 02 + test set) | 2 h |
| 10-browser-inference-engine.md | Build the browser inference engine for both modes | `feat/engine-inference-loop` | 02 (Quick), later 08 | 3 h |
| 11-frontend-offline-slow-network.md | Build the frontend with mode switch, fast first load and offline support | `feat/web-fast-load-offline` | 10 | 3 h |
| 12-on-device-performance.md | Measure and tune runtime on a budget Android phone | `perf/runtime-budget-phone` | 10, 11 | 2 h |
| 13-demo-and-judging.md | Prepare demo script, slides and backup materials | `docs/demo-judging-materials` | 09, 12 | 2 h |
| 14-aws-deployment.md | Deploy the static app to AWS with S3, CloudFront and GitHub OIDC | `ci/deploy-aws-static-site` | 11 (first Quick deploy right after 02) | 2 h |

## 6. 24-hour timeline

Four tracks run in parallel. "KAGGLE" and "COLAB" are cloud notebooks (nothing large on the laptop). "WEB" is browser work. "OPS" is deployment. Hours count from the start of the hackathon. Every duration here is an **estimate** (GPU times assume a Kaggle T4; one epoch is always timed first, see file 03).

```
 Hour   0    2    4    6    8    10   12   14   16   18   20   22   24
        │────│────│────│────│────│────│────│────│────│────│────│────│
 QUICK  [02 Quick S0–S3 + engine][deploy]      ← emergency demo live by ~hour 3
 ML       [03 cloud][04 data prep ]                [08 ladder][09 eval  ]
 KAGGLE        [dl+fill 0.5–1h][YOLO11n 1.5–3h][PL][FastestDet 1–1.5h][QAT?]
 COLAB                   [MobileNetV2 15–20m][tiny CNN 10–15m]   (parallel)
 WEB    [10 engine (Quick)          ][10 Full][11 UI + switch][12 tune  ]
 OPS          [14 first deploy (Quick)]                     [14 final ]
 DEMO                                               [13 slides][rehearse]
               ▲G1   ▲G2                     ▲G3            ▲G4
```
Total GPU ≈ 4–6 h: download and unzip 20–40 min, YOLO11n 1.5–3 h (416–640 px, 10–15 epochs), pseudo-labelling (PL) 15–30 min, FastestDet 1–1.5 h, MobileNetV2 15–20 min, tiny CNN 10–15 min. If one YOLO11n epoch on the full set takes over ~15 min, drop to 416 px or fewer images (file 05).

### Go/no-go gates
| Gate | When | Check | If it fails |
|---|---|---|---|
| G1 | by hour 1 | Ask the organisers which network setting "slow 3G" means (Chrome DevTools "3G" at 400 kbps with 2 s latency per request, or "Slow 4G" at 1.44 Mbps, or something else) and whether prizes are per problem. | If it is strict DevTools "3G", a 5-second load cannot fit even ~150 KB; say so to the judges with both numbers, or switch problem early. |
| G2 | by hour 3 | **Quick mode**: pretrained FastestDet in TF.js uint8 shows person boxes on the real phone at ≥ 5–6 fps, and is deployed over HTTPS. | Below ~4 fps: input 224 px and re-test. Still far off: rethink before training anything. |
| G3 | by hour 12 | Full S1 detector exists and its uint8 export runs in the browser. | Demo Quick as the live mode; show Full's offline eval numbers; gestures as stretch. |
| G4 | by hour 20 | Deployed URL passes each mode's acceptance list on the real phone, including airplane mode. | Freeze features; fix only blockers; Quick is the default mode. |

### Hour targets
| By hour | Done |
|---|---|
| 1 | Repo, labels, issues, CI skeleton; organiser question asked (G1); Kaggle accounts phone-verified |
| 3 | **Quick mode** S0–S3 exported, engine draws person boxes on the phone, first AWS deploy (G2); data-prep notebook running |
| 4 | Complete person+hand labels and frozen test set exist; YOLO11n epoch timed, full run started |
| 5 | MobileNetV2 teacher done on Colab; tiny CNN distillation started; Quick eval table done |
| 7 | YOLO11n done; pseudo-labels written; FastestDet student started |
| 9 | Tiny CNN done and exported |
| 11 | FastestDet done; Full ladder S1–S3 exported |
| 13 | Full eval table S0–S3; decision on S4 |
| 16 | Full mode in the app with the mode switch, ≥ 10 fps on the phone |
| 18 | Load-time and offline targets verified per mode on the deployed URL |
| 20 | Slides, chart, backup video recorded |
| 22 | Rehearsed twice; buffer starts |

## 7. Key numbers to design around

| Item | Value | Source / status |
|---|---|---|
| Chrome DevTools "3G" preset (was "Slow 3G") | 400 kbps down, 2,000 ms latency per request | earlier research in this project |
| Chrome DevTools "Slow 4G" preset (was "Fast 3G", renamed in 2024) | 1.44 Mbps down, 562.5 ms latency | earlier research |
| Bytes in 5 s on "Slow 4G", two round trips of requests | ≈ 700 KB | estimate from the above |
| Bytes in 5 s on "3G" | ≈ 150 KB for one request | estimate from the above |
| TF.js 4.22 WebGL bundle (core + converter + webgl) | ≈ 148 KB brotli | measured earlier |
| TF.js wasm backend (simd .wasm + js) | ≈ 104 KB + ~26 KB brotli, load only as fallback | measured earlier |
| FastestDet 80-class: fp32 / fp16 / int8 | 975 KB / 506 KB / 343 KB (218 KB gzip) | measured earlier on the ONNX file |
| Page budget for first load | ≈ 425 KB → ≈ 4–5 s on Slow 4G incl. WebGL warm-up | estimate |
| Frame budget for 10 fps | 100 ms per frame, detector ≈ 80% of it | estimate |
| Kaggle free GPU | ~30 h per week (resets Saturday 00:00 UTC), ≤ 12 h per session, T4 ×2, ~20 GB saved output | third-party guide dated 28 Nov 2026; check Kaggle's own settings page |
| Dataset (planned) | ~10K HaGRID images per gesture class × 6 + ~30K COCO person + 200–300 own frames | file 04 |

---

## 8. Tool versions (checked on 16 December 2026)

| Tool | Version to pin | Notes |
|---|---|---|
| Python (training, export) | 3.12 | onnx2tf 2.x needs ≥ 3.12 per its README |
| PyTorch | latest stable on Kaggle/Colab (2.15.0 on PyPI) | FastestDet's own requirements pin torch 1.11; expect small fixes |
| ultralytics | 8.4.240 | AGPL-3.0 |
| onnx | 1.23.2 | |
| onnxsim | 0.8.1 (onnx2tf's README lists 0.6.5) | |
| onnx2tf | 2.6.9 | default backend now writes TFLite only; add `-fdosm -osd` (or `-tb tf_converter`) to get a SavedModel |
| TensorFlow for onnx2tf | 2.21.0 + tf-keras 2.21.0 | as listed in onnx2tf's README |
| tensorflowjs (Python converter) | 4.22.0 | imports `tensorflow_decision_forests`; use its own environment |
| TensorFlow for the converter | 2.19.0 + tf-keras 2.19.0 + tensorflow-decision-forests 1.12.0 | TFDF 1.12.0 pins TF 2.19.0 exactly |
| @tensorflow/tfjs-* (npm) | 4.22.0 | core, converter, backend-webgl, backend-wasm, tfjs-node |
| Vite | 8.4.4 | |
| Preact / htm (optional) | 11.3.0 / 3.1.1 | plain JS is fine |
| GitHub Actions | actions/checkout@v7, actions/setup-node@v7, aws-actions/configure-aws-credentials@v6 | majors from each README on 16 Dec 2026 |

Re-check versions on the day with `pip index versions <pkg>` and `npm view <pkg> version`.

---

## 9. Licences and credits

| Item | Licence | What it means for us |
|---|---|---|
| FastestDet (code + weights) | BSD-3-Clause (LICENSE.md in the repo) | Free to ship; keep the copyright notice in NOTICE.md |
| Ultralytics YOLO11n | AGPL-3.0 | Used to train, label and as the S0 baseline. If S0 is served on the public site, AGPL terms apply to that model and the code that serves it. Simplest: keep the repo public with source available, or show S0 only from a local build. Our shipped S1–S4 models are FastestDet, not YOLO. |
| HaGRID | "a variant of CC BY-SA 4.0"; read the dataset's own licence PDF linked from its README | Credit HaGRID in README and slides. Read the PDF before shipping models trained on it. |
| COCO | annotations CC BY 4.0; images have their own Flickr terms | Credit COCO. Do not redistribute images. |
| Own frames of friends | their consent | Ask each person before recording; never commit these images; delete after the event if asked. |
| TensorFlow.js | Apache-2.0 | Fine. |

---

## 10. Decisions and why

| Decision | Why | Rejected alternative |
|---|---|---|
| Two small models (detector + classifier) | At 352 px the detector sees a hand at 1.5 m as ~18 px: enough to find it, too few pixels to count fingers. Cropping from the full frame gives the classifier 2–4× more detail. | One detector with gesture classes (fails on far hands); MediaPipe (palm detector alone 2.34 MB) |
| FastestDet | 0.24 M weights, single 22×22 output grid, anchor-free, BSD-3 | NanoDet-Plus-m (4.79 MB fp32), YOLO11n (2.6 M weights) |
| TF.js WebGL | ~148 KB brotli; WebGL works on old budget GPUs | ONNX Runtime Web (2–3 MB wasm), MediaPipe/LiteRT (2–3 MB wasm), WebGPU (patchy on budget phones) |
| uint8 weight quantisation | Download size is the binding limit; 4× smaller than fp32 | int8 activations (TF.js cannot run them) |
| Distillation by pseudo-labelling | Simple, works with FastestDet's own trainer | Feature/logit distillation for detectors (too much custom code for 24 h) |
| Plain JS or Preact+htm, Vite, hand-written service worker | 0.1–5.5 KB vs 19+ KB for heavier frameworks; Workbox adds 4.8 KB | React, Svelte, Workbox |
| Two modes: Quick (pretrained, person only) and Full | A working, deployable demo exists before any training; if training slips, Quick is the demo | One mode only (all-or-nothing on training) |
| All training and data in Kaggle, Colab as backup | Free GPU, data never touches the laptop, commit runs keep going with the browser closed | Local MacBook training (slow, big downloads) |
| Static hosting on S3 + CloudFront | HTTPS (needed for the camera), HTTP/2-3, edge caching, pre-compressed files | Any server-side rendering (pointless: no server work) |

---

## 11. Corrections to the earlier chat plan (found while checking sources)

1. **Missing labels for the teacher.** HaGRID images have hand boxes but no person boxes; COCO images have person boxes but no hand boxes. Training YOLO11n on that mix teaches it that unlabelled people and hands are background. Fix: fill the gaps **before** teacher training, using COCO-pretrained YOLO11n for persons and HaGRID's released YOLOv10n hand detector for hands (file 04).
2. **onnx2tf 2.x writes only TFLite by default.** Add `-fdosm -osd` to also write a SavedModel, or use `-tb tf_converter` for the legacy path (file 08).
3. **The TF.js converter needs its own Python environment.** `tensorflowjs` 4.22.0 imports `tensorflow_decision_forests`, whose 1.12.0 release pins TensorFlow 2.19.0 exactly, while onnx2tf lists TensorFlow 2.21.0 (files 02, 08).
4. **QAT must see folded weights.** The converter folds batch-norm into convolution weights before quantising, so QAT should fake-quantise the folded weights, with the same "zero nudging" the converter uses (file 08).
5. **A bare `--quantize_uint8` flag swallows the next word.** It takes an optional value, so put it right before another `--flag`, never right before the input path (file 08).
6. **CloudFront does not compress `application/octet-stream`.** TF.js weight files (`.bin`) are served with that type, so we ship them pre-gzipped and inflate them in the browser (files 10, 14).
