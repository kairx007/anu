# On-device performance on a budget Android phone

## Goal
Measure and reach **10+ fps** for each mode on a real budget Android phone (the one shown to judges), with honest numbers for fps, per-stage time, ready time, heat and battery, recorded in `results.json`. Choose the speed levers only after measuring.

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
- Engine (file 10) and frontend (file 11) running; stats overlay with per-stage times.
- A real budget phone (e.g. 3–4 GB RAM, mid/low Snapdragon or MediaTek). Note its exact model. Borrow one in the first 2 hours if you don't own one.
- USB cable and Chrome on a laptop for `chrome://inspect` remote debugging.

---

## Theory

### 1. Where frame time goes
```
 frame ≤ 100 ms for 10 fps
 ┌──────┬─────────────────────────┬─────┬──────────┬───┐
 │ pre  │       detector          │ post│ classify │draw│
 │ 3 ms │   40–70 ms (estimate)   │ 3 ms│ 5–10 ms  │1 ms│
 └──────┴─────────────────────────┴─────┴──────────┴───┘
```
The detector dominates. Its cost grows with input area: 352² → 288² is 0.67× the work, 224² is 0.40×. Weight dtype (uint8/fp16) does **not** change speed in TF.js (weights are expanded to float32 at load).

### 2. Levers, cheapest first
| Lever | Effect | Cost |
|---|---|---|
| Input 288 instead of 352 | ~1.5× faster detector | some small-object recall; fine-tune 2–3 epochs (file 06 task 8) |
| Classify every other frame (Full) | saves 5–10 ms | gesture updates at half rate; smoothing hides it |
| Detector every other frame + reuse boxes | ~2× display fps | boxes lag on fast motion |
| Lower camera resolution (480×360) | less upload/resize | crops have fewer pixels (Full) |
| Web Worker + OffscreenCanvas | UI never blocks | more code; WebGL in worker support varies |
| WASM backend on phones with weak GPU | sometimes faster | measure both |

Display fps and model fps are different: say which one the overlay shows. Judges care about smoothness; the honest metric is model fps.

### 3. Heat and throttling
Phones slow down when hot. A 30-second test can show 14 fps and a 5-minute test 9 fps. The demo lasts minutes, so measure over 5 minutes.

### 4. Uncapped loop and automatic fallback
**Decision:** the inference loop is **uncapped**. Each frame starts as soon as the previous one finishes, so every phone runs at its own maximum. 10 fps is the minimum, not a target.

- **On-screen live fps counter:** a rolling average of detection (model) fps.
- **Automatic fallback:** if the 2-second average drops below 11 fps, the detector input switches from 352 px to 288 px (one way, for the rest of the session).
- **Display:** video is drawn at the native camera rate; boxes update at the detection rate.
- **Cost:** running uncapped costs battery and heat. It is for the demo only; keep the phone cool and charged.

Because the fallback is automatic, record in every perf log which input size was active and when it switched.

---

## Tasks

### 1. Measurement protocol (`docs/perf/protocol.md`)
For each mode and the shipped rung:
1. Phone at room temperature, battery > 50%, battery saver off, brightness fixed, other apps closed.
2. Open the deployed HTTPS URL (or local via port forwarding). Wait until ready.
3. Point at a fixed scene (one person, one hand doing a gesture) for **5 minutes**.
4. Record from the overlay every 30 s: model fps, det ms, cls ms, backend, `tf.memory().numTensors`.
5. Note battery % drop and whether the phone got hot (hand feel, or the battery temperature in Android settings).
6. Repeat with `?backend=wasm`.

### 2. `web/src/perf/log.js`
Optional button "copy perf log" that copies a JSON of the last 5 minutes of timings to the clipboard (no network). Paste into `results/perf-<phone>-<mode>.json`.

### 3. Apply levers only if below 10 fps
Input 288 is applied automatically by the fallback above. The remaining order: classify every other frame → detector every other frame → worker. After each change re-run the protocol and the eval harness (accuracy may change with input size). Record before/after.

### 4. Add to results
Add `fps_median`, `fps_5min`, `det_ms`, `cls_ms`, `backend`, `device` per mode and rung to `results.json`, so the demo table and overlay can show them.

---

## Acceptance criteria
- [ ] Phone model written down; perf logs saved for Quick and Full
- [ ] Quick ≥ 10 model-fps after 5 minutes on the phone (or the gap and the reason recorded)
- [ ] Full ≥ 10 model-fps after 5 minutes (or the levers tried, and the result, recorded)
- [ ] WebGL vs WASM compared on the phone
- [ ] Live fps counter and the 352 → 288 fallback checked on the phone
- [ ] Battery drop and heat of uncapped running recorded
- [ ] Every lever applied has a before/after fps and accuracy line in `docs/decisions/ADR-012-runtime.md`

## Deliverables
- `docs/perf/protocol.md`, `results/perf-*.json`, updated `results.json`, ADR-012
- Any engine changes from the levers

## Risks and fallbacks
| Risk | Fallback |
|---|---|
| No budget phone available | borrow one; at worst test on the oldest phone available and name it plainly |
| Full mode < 10 fps | Quick at full speed + Full at the measured fps, shown honestly; levers in task 3 |
| Phone overheats in demo | start demo with phone cool; keep the app closed until needed |

---

## Git
- **Issue title:** Measure and tune runtime on a budget Android phone
- **Labels:** `type: perf`, `area: web`
- **Branch:** `perf/runtime-budget-phone`
- **Example commits:**
  - `docs(runtime): add five minute on-device measurement protocol`
  - `feat(runtime): add local perf log export from stats overlay`
  - `perf(runtime): run detector at 288 input on slow devices`
  - `perf(runtime): classify hands every other frame`
- **PR title:** `perf(runtime): reach 10 fps on budget android for both modes`
- **PR checklist additions:** perf table (phone, mode, backend, fps start / after 5 min), accuracy change from each lever.
