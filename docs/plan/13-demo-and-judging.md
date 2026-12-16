# Demo and judging materials

## Goal
A 5–7 minute demo that proves every requirement with live evidence and measured numbers, with a **safe path** that always works: Mode A "Quick" (person only, no training needed) is the emergency demo if anything in Mode B "Full" is not ready or misbehaves.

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
- Deployed HTTPS app (file 14), or at worst a local build over `chrome://inspect` port forwarding.
- `results.json`, `results/quick.md`, `results/full.md`, `results/size-vs-accuracy.svg` (file 09), perf numbers (file 12), ready times (file 11).
- The budget phone, charged and cool; a laptop for DevTools; a backup video.

---

## Theory: what judges must see, mapped to evidence
| Requirement / demo point | Evidence shown live | Backup if live fails |
|---|---|---|
| Model < 1 MB | Network tab: model files and sizes; table column "Size" | screenshot |
| Runs fully in browser, no image sent | Network tab during detection: only static files; then airplane mode | video |
| Detects person + hand gestures | live camera: person box; hand box with "peace", "thumbs up" | video |
| 10+ fps on budget Android | overlay fps on the named phone after a few minutes | perf log table |
| Ready < 5 s on slow network | DevTools Slow 4G, cache disabled, reload, overlay "ready in X s" (each mode) | screen recording |
| Offline after first load | airplane mode, reload, still works | video |
| Phone model, size, load time, fps, accuracy | stats overlay | slide |
| Shrink steps with accuracy at each step | live rung switch S0 → S1 → S3; per-mode table; chart with 1 MB line | slide |
| Comparison with the original | S0 row (YOLO11n / MobileNetV2) vs shipped rung | slide |

**Honesty rules:** every number on screen came from the harness or the phone, with date and device; estimates are labelled "estimate"; if Full mode missed a target, say which and by how much. Quick mode on COCO val favours the pretrained model (it was trained on COCO); show its `test_own` number too.

---

## Tasks

### 1. Demo script (`docs/demo/script.md`), main path (~6 min)
1. **Problem in one line** (20 s): "A useful detector that fits in under 1 MB, runs on a cheap phone, offline, and never sends an image."
2. **Open the app on the phone** (40 s): name the phone model. Show ready time on the overlay. Point at a person: box appears.
3. **Quick vs Full** (60 s): explain the switch. Quick = pretrained person detector, no training, ~220 KB. Switch to Full: progress bar (first time), then person + hand + gesture labels. Do 3 gestures.
4. **Size and load** (60 s): laptop, DevTools Slow 4G, cache disabled, reload `?mode=quick` then `?mode=full`; read ready time; Network tab total size per mode.
5. **The shrink story** (90 s): `?demo=1` rung switch S0 → S1 → S3; table + chart: "S0 original is X MB with AP Y; distillation to FastestDet brings it to Z; uint8 cuts weights 4× with a W-point drop; mixed precision recovers V." Point to the 1 MB line.
6. **Privacy and offline** (40 s): Network tab shows no uploads; airplane mode; reload; still works in both modes.
7. **Close** (20 s): one line on what's next (more gestures, own data from more people/lighting).

### 2. Emergency path (`docs/demo/emergency.md`)
Decide before going on stage, by checking these in order:
```
 Full mode works on the phone ≥ 8 fps and gestures look right?  ── yes ─► main path
        │ no
        ▼
 Quick mode works? ── yes ─► Quick-only path: steps 1,2,4,5 (Quick table only),6;
        │                     say plainly: "gesture model trained; here are its offline numbers"
        │ no                  (show full.md table) or "gesture training didn't finish; here is why"
        ▼
 Backup video + slides with the measured numbers
```
Quick is deployed first (file 02 task 11 and file 14), so this path exists from hour ~3.

### 3. Slides (`docs/demo/slides.md`, export to PDF; 5 slides max)
1. Architecture (the context diagram).
2. Quick table and Full table (from `results/*.md`).
3. Size-vs-accuracy chart.
4. Speed and load: phone, fps (start / after 5 min), ready time per mode on Slow 4G (and strict 3G honestly).
5. What we did to keep accuracy: distillation (S1 vs S1b), mixed precision / QAT result.

### 4. Backup video (`docs/demo/backup.mp4`, not committed; attach to the GitHub Release)
Screen-record the phone (Android screen record) running both modes, gestures, airplane mode; and the laptop DevTools load test. Under 2 minutes.

### 5. Rehearse twice
Time it. Check: phone charged and cool, brightness up, camera permission already granted on the demo URL, both modes cached (for offline), DevTools throttling preset ready, tabs open in order.

### 6. Q&A sheet (`docs/demo/qa.md`)
Short honest answers ready for: why FastestDet; why not MediaPipe (size); what quantisation does in TF.js (weight-only, no speed change); dataset and licences (HaGRID licence, COCO annotations CC BY 4.0, Ultralytics AGPL-3.0 used only for teacher); what fails (far hands, low light); privacy; strict 3G.

---

## Acceptance criteria
- [ ] Script, emergency path, slides, Q&A sheet committed under `docs/demo/`
- [ ] Every number in slides traceable to `results.json` or a perf log
- [ ] Backup video recorded and attached to the release
- [ ] Two timed rehearsals done; total ≤ 7 minutes
- [ ] Emergency path tested once with Full mode deliberately disabled

## Deliverables
- `docs/demo/{script,emergency,slides,qa}.md`, slides PDF, backup video (release asset)

## Risks and fallbacks
| Risk | Fallback |
|---|---|
| Venue Wi-Fi slow or blocked | app cached for offline; DevTools load test can run on laptop against localhost build too |
| Camera fails on stage | backup video |
| A judge asks for a number we didn't measure | say it wasn't measured and how you would |

---

## Git
- **Issue title:** Prepare demo script, slides and backup materials
- **Labels:** `type: docs`, `area: demo`, `priority: high`
- **Branch:** `docs/demo-judging-materials`
- **Example commits:**
  - `docs(demo): add main demo script with live evidence for each requirement`
  - `docs(demo): add quick-only emergency path`
  - `docs(demo): add slides with per-mode tables and size chart`
  - `docs(demo): add q and a sheet with licences and limits`
- **PR title:** `docs(demo): add demo script, emergency path and slides`
- **PR checklist additions:** rehearsal timings, link to backup video release asset.
