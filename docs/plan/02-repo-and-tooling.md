# Repository, tooling, CI and an end-to-end export smoke test

## Goal
A GitHub repository with the agreed layout, templates, labels, protected `main`, a CI workflow that enforces the size budget, pinned Python and npm toolchains, one issue per work package, and, most importantly, proof by hour 2–3 that the whole toolchain works end to end: the **pretrained** FastestDet runs in the budget phone's browser through TF.js and we know its fps. That proof is go/no-go gate G2.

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
- A GitHub account with the GitHub CLI (`gh`) signed in on the MacBook.
- Node.js 20 or newer, Python 3.12, `uv` (or `venv` + `pip`), git.
- The budget Android phone and a USB cable (for Chrome remote debugging).
- Paths this work creates: everything in the repository layout of `00-overview.md`, except model folders and data.

---

## Theory: why a smoke test before any training

A model is useful only if it survives four conversions and runs on one specific phone:

```
 PyTorch ──► ONNX ──► SavedModel ──► TF.js (model.json + .bin) ──► WebGL on the phone
   (1)        (2)         (3)                 (4)                       (5)
```

Each arrow can fail in a way that costs hours: an operator onnx2tf cannot map, a layout flip from NCHW to NHWC that silently changes the output shape, a TF.js op not implemented on WebGL, or a phone too slow. If we only discover that at hour 12 with a trained model, there is no time left. So we run the chain at hour 1 with the **pretrained 80-class COCO FastestDet** from its repository. Same architecture, same ops, same speed as our 2-class model (the last layer is a little bigger, so it is slightly pessimistic). Its fps on the phone is our real speed ceiling before tuning.

```
 fps ≈ 1000 ms / (preprocess + detector + decode + classifier + draw)
        ≈ 1000 / (5 + 40 + 3 + 10 + 5)  ≈ 16 fps        ← estimate, to be measured
```

---

## Tasks

### 1. Create the repository
```bash
gh repo create anu --public --clone --description "Tiny person and hand-gesture detection that runs fully in the browser"
cd anu
```
Public is simplest for Kaggle to `git clone` without a token and fits the AGPL note in `00-overview.md` section 9. If you choose private, Kaggle needs a read-only GitHub token stored in Kaggle Secrets (see `03-cloud-training-setup.md`).

### 2. Scaffold folders and housekeeping files
```bash
mkdir -p .github/ISSUE_TEMPLATE .github/workflows docs/{plan,decisions,demo} \
  ml/{requirements,configs,scripts,src/tinyvision,notebooks,third_party} \
  eval results web/public/models web/src/{engine,ui,net} infra scripts data
cp /path/to/this/plan/*.md docs/plan/
```

`.gitignore` (minimum):
```
# data and artefacts
data/
artefacts/
runs/
*.pt
*.pth
*.onnx
saved_model*/
*.tflite
!web/public/models/**
# python
.venv*/
__pycache__/
*.egg-info/
# node
node_modules/
web/dist/
# secrets
.env
*.pem
kaggle.json
```

Also add: `README.md` (stub with the pitch line and a "Results" heading), `LICENSE` (MIT for our own code), `NOTICE.md` (credits: FastestDet BSD-3-Clause © 2022 xuehao.ma; Ultralytics AGPL-3.0; HaGRID licence; COCO CC BY 4.0 annotations), `.editorconfig`.

### 3. Add FastestDet as a pinned submodule
```bash
git submodule add https://github.com/dog-qiuqiu/FastestDet ml/third_party/FastestDet
cd ml/third_party/FastestDet && git rev-parse HEAD && cd -   # record the commit in NOTICE.md
```
The repo's requirements pin `torch==1.11.0+cu113`; do **not** install them. Use our own `ml/requirements/train.txt` and fix small incompatibilities in our wrapper, not in the submodule.

### 4. Python requirement sets (three separate environments)
The two converters need conflicting TensorFlow versions, so keep three environments.

`ml/requirements/train.txt` (used on Kaggle/Colab; torch comes preinstalled there):
```
ultralytics==8.4.240
opencv-python-headless
pycocotools
pyyaml
tqdm
numpy
```

`ml/requirements/export-onnx.txt` (ONNX → SavedModel):
```
onnx==1.23.2
onnxsim==0.8.1
onnx2tf==2.6.9
tensorflow==2.21.0
tf-keras==2.21.0
```
onnx2tf's README lists further pinned helpers (onnxruntime, ai-edge-litert, sne4onnx, sng4onnx, psutil, protobuf, h5py, ml_dtypes, flatbuffers); `pip install onnx2tf==2.6.9` pulls what it needs. Its README lists Linux and Windows as supported, so run it on Kaggle (Linux) or in its Docker image `docker.io/pinto0309/onnx2tf:2.6.9` on the Mac.

`ml/requirements/export-tfjs.txt` (SavedModel → TF.js):
```
tensorflowjs==4.22.0
tensorflow==2.19.0
tf-keras==2.19.0
tensorflow-decision-forests==1.12.0
```
Why: `tensorflowjs` 4.22.0 imports `tensorflow_decision_forests` at load time, and TFDF 1.12.0 pins `tensorflow==2.19.0` exactly. TFDF 1.12.0 has wheels for Python 3.9–3.12 on Linux x86-64 and macOS arm64.

Create them:
```bash
uv venv -p 3.12 .venv-onnx && source .venv-onnx/bin/activate && uv pip install -r ml/requirements/export-onnx.txt && deactivate
uv venv -p 3.12 .venv-tfjs && source .venv-tfjs/bin/activate && uv pip install -r ml/requirements/export-tfjs.txt && deactivate
```
If an install fails on the Mac, do the export on Kaggle instead (`03-cloud-training-setup.md` has a CPU export notebook) and note it in the PR.

### 5. Web scaffold
```bash
npm create vite@latest web -- --template vanilla
cd web
npm install @tensorflow/tfjs-core@4.22.0 @tensorflow/tfjs-converter@4.22.0 \
            @tensorflow/tfjs-backend-webgl@4.22.0 @tensorflow/tfjs-backend-wasm@4.22.0
npm install -D vite@8.4.4
```
Import the four packages individually instead of the umbrella `@tensorflow/tfjs`: the umbrella also pulls layers, data and the CPU backend, which we do not need.

`eval/package.json`:
```bash
cd ../eval && npm init -y && npm install @tensorflow/tfjs-node@4.22.0 sharp
# fallback if tfjs-node will not install on the Mac:
# npm install @tensorflow/tfjs-core@4.22.0 @tensorflow/tfjs-converter@4.22.0 @tensorflow/tfjs-backend-wasm@4.22.0 sharp
```

### 6. Size budget check (`scripts/check-size.mjs`)
Fails CI when a mode's shipped models reach 1 MB, or when a mode's first load (page + that mode's models) gets too heavy. Each mode is checked on its own, because only the selected mode loads on the first visit.
```js
// node scripts/check-size.mjs web/dist quick=models/quick/s3 full=models/full/s3
import { readdirSync, statSync, readFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { brotliCompressSync } from 'node:zlib';

const [dist, ...modes] = process.argv.slice(2);
const walk = d => readdirSync(d).flatMap(f => {
  const p = join(d, f); return statSync(p).isDirectory() ? walk(p) : [p]; });
const wire = f => f.endsWith('.gz') ? statSync(f).size : brotliCompressSync(readFileSync(f)).length;

// page = everything in dist except models and the wasm fallback (loaded only if WebGL fails)
const page = walk(dist).filter(f => !f.includes('/models/') && !f.endsWith('.wasm'))
  .reduce((s, f) => s + wire(f), 0);
const MODEL_LIMIT = 1_000_000, FIRST_LOAD_LIMIT = 450 * 1024;
let ok = true;
console.log(`page over the wire: ${(page / 1024).toFixed(1)} KB`);
for (const arg of modes) {
  const [name, rel] = arg.split('=');
  const dir = join(dist, rel);
  if (!existsSync(dir)) { console.log(`${name}: ${rel} not built yet, skipped`); continue; }
  const files = walk(dir);
  const disk = files.reduce((s, f) => s + statSync(f).size, 0);   // gz shards + model.json
  const first = page + files.reduce((s, f) => s + wire(f), 0);
  console.log(`${name}: models ${(disk / 1024).toFixed(1)} KB on disk, first load ${(first / 1024).toFixed(1)} KB`);
  if (disk >= MODEL_LIMIT || first > FIRST_LOAD_LIMIT) ok = false;
}
process.exit(ok ? 0 : 1);
```
The 1 MB rule is checked here on the files as stored (gzipped weights). Also keep the **raw** weight bytes of the shipped rungs under 1 MB (reported in `sizes.json`, file 08), so the limit is met without counting compression. Until real models exist, point it at the smoke-test model folder.

### 7. CI workflow (`.github/workflows/ci.yml`)
```yaml
name: ci
on:
  pull_request:
  push:
    branches: [main]
jobs:
  web:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-node@v7
        with: { node-version: 22, cache: npm, cache-dependency-path: web/package-lock.json }
      - run: npm ci
        working-directory: web
      - run: npm run build
        working-directory: web
      - run: node scripts/check-size.mjs web/dist quick=models/quick/s3 full=models/full/s3
  python:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - run: pipx run ruff check ml
```
(Missing mode folders are skipped with a message until their models land; change `full=` to the Full rung you ship, for example `models/full/s4`.)

### 8. Templates, labels, branch protection
Copy the issue templates, PR template and `scripts/create-labels.sh` from `01-git-conventions.md`, run the labels script, and apply the branch protection and squash-only settings described there.

### 9. Create one issue per work package (`scripts/create-issues.sh`)
```bash
#!/usr/bin/env bash
# Creates one issue per plan file. Titles never mention plan step numbers.
set -euo pipefail
mk() { gh issue create --title "$1" --label "$2" --label "$3" \
        --body "Spec: docs/plan/$4"$'\n\n'"See the plan file for tasks and acceptance criteria."; }
mk "Set up Kaggle notebooks and Colab backup for all training"        "type: infra"   "area: models" 03-cloud-training-setup.md
mk "Prepare person and hand dataset with a frozen test set"           "type: feature" "area: data"   04-data-preparation.md
mk "Train YOLO11n and MobileNetV2 teacher and baseline models"        "type: feature" "area: models" 05-teacher-models.md
mk "Train FastestDet student detector with pseudo-label distillation" "type: feature" "area: models" 06-student-detector.md
mk "Train tiny CNN gesture classifier with knowledge distillation"        "type: feature" "area: models" 07-gesture-classifier.md
mk "Export models to TF.js and build the quantisation ladder"         "type: feature" "area: models" 08-export-and-quantisation.md
mk "Build evaluation harness and per-mode results tables"     "type: feature" "area: eval"   09-evaluation-harness.md
mk "Build the browser inference engine for both modes"        "type: feature" "area: web"    10-browser-inference-engine.md
mk "Build the frontend with mode switch, fast first load and offline support"     "type: feature" "area: web"    11-frontend-offline-slow-network.md
mk "Measure and tune runtime on a budget Android phone"      "type: perf"    "area: web"    12-on-device-performance.md
mk "Prepare demo script, slides and backup materials"         "type: docs"    "area: demo"   13-demo-and-judging.md
mk "Deploy the static app to AWS with S3, CloudFront and GitHub OIDC"       "type: infra"   "area: web"    14-aws-deployment.md
```
Then paste each file's "Git → Issue body" into its issue (or replace `--body` with `--body-file`).

### 10. Export smoke test with the pretrained model (gate G2)
Run in a Kaggle CPU notebook (internet on) or locally in the two export environments.

```bash
# a) pretrained weights ship inside the FastestDet repo
cd ml/third_party/FastestDet
python3 test.py --yaml configs/coco.yaml \
  --weight "weights/weight_AP05:0.253207_280-epoch.pth" --img data/3.jpg --onnx --cpu
#    -> writes ./FastestDet.onnx (opset 11, input 1x3x352x352)
python3 -m onnxsim FastestDet.onnx FastestDet.sim.onnx

# b) ONNX -> SavedModel  (onnx2tf 2.x needs -fdosm -osd to also write a SavedModel)
source .venv-onnx/bin/activate
onnx2tf -i FastestDet.sim.onnx -o artefacts/smoke/saved_model -fdosm -osd -cotof
deactivate

# c) SavedModel -> TF.js uint8
source .venv-tfjs/bin/activate
tensorflowjs_converter --input_format=tf_saved_model --signature_name=serving_default \
  --quantize_uint8 --weight_shard_size_bytes=4194304 \
  artefacts/smoke/saved_model web/public/models/smoke
deactivate
```
Note the order: `--quantize_uint8` is followed by another `--flag`, never by the input path, because it accepts an optional value and would swallow the path.

d) Inspect the result: open `web/public/models/smoke/model.json`, note the input name and shape (onnx2tf converts to NHWC, so expect `[1,352,352,3]`) and the output shape (expect `[1,22,22,85]` = 1 objectness + 4 box + 80 classes; confirm, do not assume).

e) Minimal page `web/smoke.html` that loads the model, runs it on the camera in a loop, and prints average ms per frame. Decode only class 0 (person) using the rules in `10-browser-inference-engine.md`. Draw nothing fancy.

f) Run on the phone through USB so the camera works without HTTPS:
```
phone: Settings → About → tap Build number 7× → Developer options → USB debugging on
Mac Chrome: chrome://inspect/#devices → Port forwarding: 5173 → localhost:5173
Mac: cd web && npx vite --host
phone Chrome: http://localhost:5173/smoke.html
```
`localhost` counts as a secure context, so `getUserMedia` works.

g) Record in the PR: phone model, Android and Chrome versions, backend in use (`tf.getBackend()`), median ms per frame for the detector alone, and fps. **Gate G2:** ≥ 5–6 fps → continue; otherwise try 224 px input (re-export with `-ois`), and if still far off, talk to the team about switching to PS5.

### 11. Mode A "Quick": the no-training, person-only safety net (hours 0–3, no GPU)

**Decision (from the team):** the app has **two modes** with a switch in the UI.

| | Mode A "Quick" | Mode B "Full" |
|---|---|---|
| Detects | person | person + hand + 5 gestures |
| Models | pretrained COCO FastestDet (person decoded) | our trained 2-class FastestDet + tiny gesture CNN |
| Training needed | none | yes (files 04–08) |
| Model bytes | ~343 KB uint8 (~218 KB gzip) | ~0.35–0.45 MB uint8 (estimate) |
| Must meet alone | < 1 MB, ready < 5 s on Slow 4G, ≥ 10 fps, offline | same |
| Built when | **first, before any training** | after training |

Only the selected mode's model files load on a visit; the other mode's files load when the user switches. The service worker caches whatever has been loaded, so both work offline once used.

**Why Mode A first.** Training can fail: a quota runs out, a conversion breaks, a run diverges. PS7 accepts "a person" as a valid target on its own. So before any training, we turn the smoke test into a complete, judge-ready person-only submission and deploy it. If every training run fails, we still demo Mode A, with its own shrink ladder.

**How the pretrained FastestDet head works (checked in `module/custom_layers.py` and `example/onnx-runtime/runtime.py`).** For every one of the 22×22 cells the model outputs 85 numbers, concatenated in this order:

```
 index:   0        1    2    3    4      5 … 84
          obj      x    y    w    h      class probabilities (80)
          sigmoid  raw  raw  raw  raw    softmax over all 80 classes
                                          └─ index 5 = class 0 = "person" (configs/coco.names)
 score = obj^0.6 × cls^0.4
 cx = (col + tanh(x)) / 22,  cy = (row + tanh(y)) / 22,  w = sigmoid(w),  h = sigmoid(h)   (all 0..1)
```
So "keep only the person output" means **decode only channel 5**: score = obj^0.6 × p_person^0.4, drop cells below the threshold. Do **not** cut the class layer down to one class: the softmax is taken over all 80 classes, so removing rows would change every probability (a single-class softmax is always 1.0, and every object would then look like a person). Keeping the full 80-class head costs little: the model is still ~343 KB at uint8 (~218 KB gzip), well under 1 MB.

**The person-only ladder, with no training at all:**
| Rung | Model | How to get it |
|---|---|---|
| S0 | YOLO11n, COCO-pretrained (person class only decoded) | `from ultralytics import YOLO; YOLO("yolo11n.pt").export(format="tfjs")` on Kaggle CPU or the Mac |
| S1 | FastestDet, COCO-pretrained, fp32 | this smoke test without `--quantize_*` |
| S2 | same, fp16 | `--quantize_float16` |
| S3 | same, uint8 | `--quantize_uint8` |

Score all four with the evaluation harness (`09-evaluation-harness.md`) on COCO val2017 images that contain people, person AP@0.5 only. Be honest in the demo: S0 → S1 here is "swap to a 20× smaller pretrained architecture", not distillation.

**Tasks for Mode A**
1. Export S0–S3 as above into `web/public/models/quick/{s0,s1,s2,s3}/detector/` (the shipped rung is `s3`).
2. Build the engine (`10-browser-inference-engine.md`) against Quick S3 first, decoding channel 5 only. Everything in the engine is reused for Mode B; only the class count and the classifier step change.
3. Build the UI and offline support for Mode A (`11-frontend-offline-slow-network.md`), deploy it (`14-aws-deployment.md`, first deploy), and measure it on the phone (`12-on-device-performance.md`).
4. Tag the commit: `git tag v0.1.0` with release notes "Quick mode (person detection, pretrained, no training)".

**Mode A acceptance (checked on the deployed HTTPS URL on the budget phone):**
- [ ] model files for Quick ≤ 1 MB (CI size check)
- [ ] ready (first boxes drawn) in < 5 s on Chrome DevTools "Slow 4G" from an empty cache, measured 3 times
- [ ] ≥ 10 fps median over 30 s on the named phone (after tuning in file 12)
- [ ] works in airplane mode after one visit
- [ ] S0–S3 person AP@0.5 measured on `test_person` by the evaluation harness

**What cannot be done without training: gestures.** No pretrained gesture model fits the budget. MediaPipe's gesture recogniser bundle is about 8.4 MB and its palm detector alone 2.34 MB; HaGRID's released gesture models are several MB. Gestures therefore always need our own small classifier (`07-gesture-classifier.md`). If all training fails, ship person-only with the full ladder above and say so plainly.

---

## Acceptance criteria
- [ ] Repository exists with the layout from `00-overview.md`; FastestDet submodule pinned
- [ ] Issue and PR templates, labels, branch protection and squash-only merge are in place
- [ ] One issue exists per work package, titles with no "phase" or plan numbers
- [ ] CI runs on every PR: web build, ruff, size budget
- [ ] Three Python environments install (or the Kaggle fallback is documented in the PR)
- [ ] Smoke test: pretrained FastestDet converted to TF.js uint8 and running in the phone's browser; fps and phone model recorded in the PR
- [ ] Organisers asked which "slow 3G" setting they test with (gate G1); answer recorded in `docs/decisions/ADR-001-network-preset.md`
- [ ] Mode A "Quick": S0–S3 pretrained models exported to `web/public/models/quick/`; person boxes shown on the phone; its own acceptance list in task 11 tracked in the issue (load, fps and offline items are closed by files 11, 12 and 14)

## Deliverables
- Repository skeleton, `.github/` templates and `ci.yml`, `scripts/check-size.mjs`, `scripts/create-labels.sh`, `scripts/create-issues.sh`
- `ml/requirements/*.txt`, `web/` Vite scaffold, `eval/package.json`
- `web/public/models/smoke/` and `web/smoke.html`
- `docs/decisions/ADR-001-network-preset.md`, `docs/decisions/ADR-002-smoke-test-fps.md`

## Risks and fallbacks
| Risk | Fallback |
|---|---|
| `tensorflowjs` install fails on the Mac | run the conversion on Kaggle; keep the Mac for web work |
| onnx2tf fails on an op | try `-tb tf_converter` (legacy path); check its `*_op_coverage_report.json`; simplify with onnxsim first |
| Output shape is not what you expect after the NCHW→NHWC flip | read `model.json` → `signature.outputs`; write the decoder against the real shape |
| WebGL backend unavailable on the phone | `tf.setBackend('wasm')` with `setWasmPaths`; measure both |
| Smoke fps far below 5 | 224 px input; if still too slow, decide on PS5 at gate G2 |
| The pretrained weight filename contains `:` which some tools dislike | copy it to `fastestdet_coco.pth` first |

---

## Git
- **Issue title:** Set up repository, tooling, CI and an end-to-end export smoke test
- **Labels:** `type: infra`, `area: web`, `priority: high`
- **Branch:** `chore/repo-tooling-setup`
- **Example commits:**
  - `chore(repo): add folder layout, gitignore, licence and notice`
  - `chore(repo): add issue and pull request templates and label script`
  - `build(repo): add pinned requirement sets for training and export`
  - `build(web): scaffold vite app with tfjs 4.22 packages`
  - `ci(repo): add build, lint and size budget checks`
  - `feat(export): run pretrained fastestdet through tfjs uint8 smoke test`
  - `feat(export): add pretrained quick-mode person ladder s0 to s3`
- **PR title:** `chore(repo): set up tooling, ci and export smoke test`
- **Issue body:**
  ```markdown
  ## Goal
  Repository, tooling and CI ready; pretrained FastestDet proven to run in the
  budget phone's browser via TF.js, with fps measured (go/no-go gate).
  ## Spec
  docs/plan/02-repo-and-tooling.md
  ## Acceptance criteria
  - [ ] layout, templates, labels, protection, CI in place
  - [ ] issues created for every work package
  - [ ] smoke test fps + phone model recorded
  - [ ] organisers' network preset recorded
  ```
- **PR checklist additions:** phone model and fps in "Evidence"; screenshot of `chrome://inspect` with the page running.
