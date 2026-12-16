# Git conventions: branches, commits, issues and pull requests

This file defines how all work is tracked in git and GitHub. Every other file in this plan points here. It is written so a human or an AI coding agent can follow it without asking.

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

## 1. Principles

1. **One work package = one issue = one branch = one pull request.** Each plan file is one work package. Very large ones may be split into two issues, each with its own branch.
2. **Names describe what the change does.** Never use the word "phase", or numbers that only make sense inside this plan, in branch names, commit messages, issue titles, PR titles, labels or tags. `feat/detector-fastestdet-distillation` is right; `phase-4` or `step4-training` is wrong.
3. **`main` is always deployable.** It is protected; nobody pushes to it directly. Every change arrives by a reviewed PR with green CI.
4. **Squash merge.** One clean commit per PR on `main`, titled with the PR title, so the PR title must itself be a valid Conventional Commit.
5. **Small, reviewable PRs.** Aim for under ~400 changed lines excluding generated files. Split otherwise.

---

## 2. Branch names

```
<type>/<scope>-<short-description>
```

- all lowercase, words joined with hyphens, no spaces, no underscores, at most ~50 characters
- `<type>` is one of the commit types in section 3
- `<scope>` is one of the scopes in section 4
- `<short-description>` is 2–5 words saying what changes

| Good | Why |
|---|---|
| `chore/repo-tooling-setup` | tooling, no product change |
| `feat/data-person-hand-dataset` | new capability: the dataset |
| `feat/detector-fastestdet-distillation` | new trained model |
| `perf/runtime-detector-every-other-frame` | speed change |
| `fix/engine-nms-iou-threshold` | bug fix |
| `ci/deploy-aws-static-site` | pipeline change |
| `docs/demo-judging-materials` | documentation only |

| Bad | Problem |
|---|---|
| `phase-3`, `step-05`, `p7-training` | plan-internal numbering, says nothing |
| `uju-branch`, `test`, `wip` | not descriptive |
| `Feature/DetectorTraining` | capitals, camel case |

Optional: add the issue number at the end when two branches would otherwise look alike: `fix/engine-nms-iou-threshold-42`.

Delete the branch after merge (GitHub setting "Automatically delete head branches").

---

## 3. Commit messages: Conventional Commits 1.0.0

```
<type>(<scope>): <summary in imperative mood, lowercase, no full stop, ≤ 72 chars>

<body: what and why, wrapped at ~72 chars, optional>

<footer: Refs #12 / Closes #12 / BREAKING CHANGE: …, optional>
```

| Type | Use for |
|---|---|
| `feat` | a new capability (a dataset, a model, a UI feature) |
| `fix` | a bug fix |
| `perf` | a change whose purpose is speed, size or load time |
| `refactor` | code change with no behaviour change |
| `test` | adding or fixing tests |
| `docs` | documentation only |
| `build` | dependencies, Vite config, requirements files |
| `ci` | GitHub Actions, deployment pipeline |
| `chore` | repo housekeeping that fits nothing above |
| `revert` | reverting a previous commit |

Examples:
```
chore(repo): add vite web scaffold and python requirement sets
feat(data): build person and hand labels for hagrid and coco subsets
feat(data): freeze subject-disjoint test set of 1000 images
feat(teacher): train yolo11n person and hand baseline
feat(detector): train fastestdet student on teacher pseudo-labels
feat(gesture): distil mobilenetv2 into 80k-parameter cnn
feat(export): convert models to tfjs fp32, fp16 and uint8
perf(quant): keep first and last detector layers at fp16
feat(eval): score every model rung on the frozen test set
feat(engine): decode fastestdet grid and run nms in javascript
perf(runtime): run gesture classifier every other frame
feat(web): register service worker after first detection
perf(web): ship model weights gzipped and inflate in browser
ci(deploy): deploy to s3 and invalidate cloudfront on merge to main
docs(demo): add results slide and judging script
fix(engine): map hand boxes to full-frame coordinates before crop
```

Rules:
- One logical change per commit. Commit early on the branch; the squash merges them anyway.
- Model numbers in commit bodies only if a script produced them, with the script name: `person AP@0.5 0.61 (eval/run.js, test set v1)`.
- Never commit datasets, images of people, checkpoints over 10 MB or secrets. Large weights go to a GitHub Release (section 8).

---

## 4. Scopes

| Scope | Area | Paths |
|---|---|---|
| `repo` | repository setup, templates, labels | root, `.github/` |
| `cloud` | Kaggle / Colab notebooks and setup | `ml/notebooks/` |
| `data` | datasets, labels, test set | `ml/scripts/01_*`, `ml/src/tinyvision/data*` |
| `teacher` | YOLO11n and MobileNetV2 baselines | `ml/scripts/02_*` |
| `detector` | FastestDet student | `ml/scripts/03_*`, `04_*`, `ml/third_party/` |
| `gesture` | gesture classifier | `ml/scripts/06_*` |
| `export` | ONNX / SavedModel / TF.js conversion | `ml/scripts/05_*` |
| `quant` | quantisation, mixed precision, QAT | `ml/scripts/05_*`, `qat.py` |
| `eval` | evaluation harness, results, chart | `eval/`, `results/` |
| `engine` | in-browser inference code | `web/src/engine/` |
| `runtime` | backend selection, speed tuning | `web/src/engine/backend.js`, `pipeline.js`, `web/src/perf/` |
| `web` | UI, loading, service worker | `web/` |
| `demo` | slides, scripts, recordings | `docs/demo/` |
| `infra` | CloudFormation templates | `infra/` |
| `deploy` | deployment workflow | `.github/workflows/deploy.yml` |

---

## 5. Issues

### Titles
Imperative sentence describing the outcome, capitalised, no trailing full stop, no "phase", no plan numbers.
- "Train FastestDet student detector with pseudo-label distillation"
- "Build evaluation harness and publish results table and chart"

### Template: `.github/ISSUE_TEMPLATE/work-package.md`
```markdown
---
name: Work package
about: One unit of planned work with clear acceptance criteria
labels: ["type: feature"]
---

## Goal
<!-- One paragraph: what exists when this is done. -->

## Spec
<!-- Link to the plan file, e.g. docs/plan/06-student-detector.md -->

## Tasks
- [ ] …

## Acceptance criteria
- [ ] …

## Out of scope
- …

## Depends on
- #…
```

### Template: `.github/ISSUE_TEMPLATE/bug.md`
```markdown
---
name: Bug
about: Something does not work as specified
labels: ["type: bug"]
---

## What happened
## What should happen
## Steps to reproduce
## Device / browser / model rung
## Logs or screenshots
```

### Labels
| Label | Colour (hex) | Meaning |
|---|---|---|
| `type: feature` | 1D76DB | new capability |
| `type: bug` | D73A4A | something broken |
| `type: perf` | FBCA04 | speed / size / load time |
| `type: docs` | 0075CA | documentation |
| `type: infra` | 5319E7 | CI, cloud, deployment |
| `area: data` | C2E0C6 | |
| `area: models` | BFD4F2 | teacher, detector, gesture, export, quant |
| `area: eval` | D4C5F9 | |
| `area: web` | F9D0C4 | engine, runtime, web |
| `area: demo` | FEF2C0 | |
| `priority: high` | B60205 | on the critical path |
| `blocked` | 000000 | waiting on something outside the repo |

Create them with `scripts/create-labels.sh`:
```bash
#!/usr/bin/env bash
set -euo pipefail
while IFS='|' read -r name color desc; do
  gh label create "$name" --color "$color" --description "$desc" --force
done <<'EOF'
type: feature|1D76DB|New capability
type: bug|D73A4A|Something broken
type: perf|FBCA04|Speed, size or load time
type: docs|0075CA|Documentation
type: infra|5319E7|CI, cloud, deployment
area: data|C2E0C6|Datasets and labels
area: models|BFD4F2|Training, export, quantisation
area: eval|D4C5F9|Evaluation and results
area: web|F9D0C4|Browser engine and UI
area: demo|FEF2C0|Demo and judging material
priority: high|B60205|On the critical path
blocked|000000|Waiting on something outside the repo
EOF
```

### Optional: a GitHub Project board
Columns: Todo → In progress → In review → Done. Add every issue. Do not name milestones after plan steps; if you want milestones, name them after outcomes, for example "Models under 1 MB" and "Live on phone".

---

## 6. Pull requests

### Title
The PR title is the squash commit message, so it must be a Conventional Commit:
`feat(detector): train fastestdet student on teacher pseudo-labels`

### Template: `.github/pull_request_template.md`
```markdown
## What
<!-- One or two sentences. -->

## Why
Closes #

## How
<!-- Key decisions; link decision records in docs/decisions/ if any. -->

## Evidence
<!-- Measured numbers with the script that produced them, screenshots,
     phone model for any fps / load-time claim. "n/a" if none. -->

## Checklist
- [ ] Branch name follows `<type>/<scope>-<short-description>`; no "phase" anywhere
- [ ] Commits follow Conventional Commits
- [ ] CI is green (build, lint, size budget)
- [ ] No datasets, images of people, secrets or files > 10 MB committed
- [ ] Numbers in docs/UI come from `results/results.json`, not typed by hand
- [ ] Acceptance criteria from the issue are all met
- [ ] README or docs updated if behaviour changed

## Follow-ups
<!-- Anything noticed but out of scope; open issues for them. -->
```

### Review and merge
- At least one human approval (with a team of one, read your own diff in the GitHub UI before merging; it catches surprisingly much).
- CI must pass.
- Merge method: **Squash and merge** only. Disable merge commits and rebase merging in repository settings.
- After merge: the branch is deleted automatically; close the issue via `Closes #N`.

---

## 7. Branch protection for `main`

GitHub → Settings → Branches (or Rules → Rulesets) → add a rule for `main`:
- Require a pull request before merging (approvals: 1, or 0 for a solo team)
- Require status checks to pass: `ci / web`, `ci / python`
- Require branches to be up to date before merging
- Block force pushes and deletion

Settings → General → Pull Requests: allow squash merging only; default commit message "Pull request title"; enable "Automatically delete head branches".

---

## 8. Large files and model artefacts

| Artefact | Size | Where it lives |
|---|---|---|
| Datasets, crops, frames of people | GBs | Kaggle datasets (private), never git |
| Training checkpoints (`.pt`, `.pth`) | 1–20 MB | Kaggle notebook output; final ones attached to a GitHub Release |
| ONNX files, SavedModels | 1–20 MB | GitHub Release assets |
| Shipped TF.js models (S1–S4) | < 1.3 MB each | committed under `web/public/models/` |
| S0 TF.js model (~10 MB) | large | GitHub Release asset, or Git LFS if you prefer |
| `results/results.json`, chart SVG | small | committed |

Release tags describe the content, not plan steps: `models-v1` (first trained set), `models-v2` (after QAT). App releases use semantic versions: `v0.1.0` first deploy, `v1.0.0` judged build.

```bash
gh release create models-v1 artefacts/*.onnx artefacts/*.pt \
  --title "Models v1: teacher and student checkpoints" \
  --notes "Produced by ml/scripts 02–06; metrics in results/results.json"
```

---

## 9. Daily flow, command by command

```bash
# 1. pick the issue
gh issue view 7

# 2. branch from fresh main
git switch main && git pull --ff-only
git switch -c feat/detector-fastestdet-distillation

# 3. work in small commits
git add ml/scripts/04_train_student.py
git commit -m "feat(detector): add fastestdet 2-class training config"

# 4. push and open the PR
git push -u origin HEAD
gh pr create --fill --title "feat(detector): train fastestdet student on teacher pseudo-labels" \
  --body-file .github/pull_request_template.md --label "type: feature" --label "area: models"

# 5. after review and green CI
gh pr merge --squash --delete-branch
```

---

## 10. Checklist for this file's own work

This file has no separate issue: it is applied by the repository setup work package (`02-repo-and-tooling.md`), which commits the templates, labels script and protection settings described here.
