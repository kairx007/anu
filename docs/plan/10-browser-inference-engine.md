# Browser inference engine

## Goal
A small, mode-agnostic JavaScript engine in `web/src/engine/` that loads a model set (Quick or Full), reads camera frames, runs detector → decode → NMS → (Full only) crop → classifier → smoothing, and returns results for drawing, at 10+ fps on a budget Android phone. The same decode/NMS code is imported by the evaluation harness.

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
- `08-export-and-quantisation.md`: model folders for both modes with `.bin.gz` weights, and recorded input/output shapes (ADR-008).
- Web scaffold from file 02: Vite 8, `@tensorflow/tfjs-core`, `@tensorflow/tfjs-converter`, `@tensorflow/tfjs-backend-webgl`, `@tensorflow/tfjs-backend-wasm` (all 4.22.0, imported individually, not the `@tensorflow/tfjs` bundle).
- For the first version (Mode A), only the Quick folders are needed.

---

## Theory

### 1. The per-frame loop and its time budget
```
 requestVideoFrameCallback / rAF
   │
   ├─ 1 grab frame from <video> (640×480)                       ~1 ms
   ├─ 2 tf.browser.fromPixels → resize 352 → /255 → [1,352,352,3]  ~2–4 ms
   ├─ 3 detector.execute                                         ~25–60 ms  ← most of the budget
   ├─ 4 output → decode grid → threshold → NMS                    ~2–5 ms
   ├─ 5 (Full) for each hand ≤ 2: crop from FULL frame +20%, 96×96
   │        → classifier (batched)                               ~5–10 ms
   ├─ 6 (Full) 5-frame majority vote per hand track               <1 ms
   └─ 7 draw boxes + labels on <canvas> over the video           ~1–2 ms
 total target ≤ 100 ms → ≥ 10 fps on a budget phone (times are estimates; measure)
```

### 2. Why WebGL first, WASM second
- WebGL runs convolutions as GPU shaders; on most phones it is the fastest TF.js backend for this kind of model. Its cost is the **first run**: shaders compile, which can take a second or more. So we warm it up (run one zero tensor) while the camera starts.
- WASM (SIMD + threads where available) is the fallback when WebGL is missing or broken. It needs its `.wasm` files served with `Content-Type: application/wasm` so the browser can compile while downloading (`instantiateStreaming`). Threads need cross-origin isolation headers; skip threads unless those headers are set (file 14 notes them as optional).
- WebGPU is not used: support on budget Android is uneven and it adds risk.

### 3. Memory: `tf.tidy` and `dispose`
Every op creates a GPU texture. If they are not freed, memory grows each frame until the tab crashes (often after ~1 minute). Wrap each frame's tensor work in `tf.tidy(() => …)`; dispose outputs you `await` with `dataSync`/`data`. Check `tf.memory().numTensors` stays flat in the stats overlay.

### 4. Decoding FastestDet output in JS
The converted output may be `[1, 22, 22, C+5]` (NHWC) or `[1, C+5, 22, 22]`. Read the shape once at load and choose the index function. Then, as in file 06:
```
 score = obj^0.6 · cls^0.4
 cx = (col + tanh(tx)) / W ;  cy = (row + tanh(ty)) / H ;  w = sigmoid(tw) ;  h = sigmoid(th)
```
Quick mode: 85 channels, read class channel 5 only (COCO person); do not renormalise. Full mode: 7 channels, classes at 5 (person) and 6 (hand). The mode config, not the code, says which.

### 5. NMS
Sort boxes by score; keep the best; drop any other box of the same class with IoU > 0.5 with it; repeat. With ≤ 484 candidates after thresholding this is cheap in plain JS (no need for `tf.image.nonMaxSuppression`, which forces a GPU→CPU sync anyway).

### 6. Smoothing
Single-frame gestures flicker. Keep, for each hand, the last 5 predicted classes; show the majority, and only if it appears ≥ 3 times; else show "…". Hands are matched frame to frame by highest IoU with the previous frame's boxes (simple tracking).

### 7. Loading compressed weights
```js
// web/src/engine/loader.js
async function gzFetch(url, init) {
  if (url.endsWith('.bin')) {
    const res = await fetch(url + '.gz', init);
    const stream = res.body.pipeThrough(new DecompressionStream('gzip'));
    return new Response(stream, { headers: { 'Content-Type': 'application/octet-stream' } });
  }
  return fetch(url, init);
}
export async function loadModel(url, onProgress) {
  return tf.loadGraphModel(url, { fetchFunc: gzFetch, onProgress });
}
```
`DecompressionStream` is in current Chrome, Firefox and Safari; if missing, fall back to raw `.bin` (keep them deployed only if space allows, or use a small JS inflate library as a lazy import). Check the actual `tfjs-converter` 4.22.0 `LoadOptions` for the exact `fetchFunc` signature and progress callback name before coding.

---

## Tasks

### 1. `engine/backend.js`
```js
import * as tf from '@tensorflow/tfjs-core';
import '@tensorflow/tfjs-backend-webgl';
import { setWasmPaths } from '@tensorflow/tfjs-backend-wasm';
export async function initBackend() {
  if (await tf.setBackend('webgl').catch(() => false)) { await tf.ready(); return 'webgl'; }
  setWasmPaths('/wasm/');          // copy the .wasm files to web/public/wasm at build time
  await tf.setBackend('wasm'); await tf.ready(); return 'wasm';
}
```
Allow `?backend=wasm` in the URL to force the fallback for testing.

### 2. `engine/modes.js`
```js
export const MODES = {
  quick: { label: 'Quick (person)', detector: '/models/quick/s3/detector/model.json',
           input: 352, classChannels: { person: 5 }, gesture: null },
  full:  { label: 'Full (person, hand, gesture)', detector: '/models/full/S/detector/model.json',
           gesture: '/models/full/S/gesture/model.json', input: 352,
           classChannels: { person: 5, hand: 6 }, gestureClasses: ['palm','fist','thumbs_up','peace','one','no_gesture'] },
};
```
`S` is the shipped Full rung chosen in ADR-008. A rung switcher (file 11) only changes the folder.

### 3. `engine/preprocess.js`, `engine/decode.js`, `engine/nms.js`
Pure functions with unit tests (Vitest): IoU, NMS on a hand-made set, decode on a tiny synthetic output (one cell with known values → expected box). These files are also imported by `eval/`.

### 4. `engine/classify.js`
`tf.image.cropAndResize(frameTensor, boxesNormalisedPadded, boxInd, [96, 96])` on the **full-resolution** frame tensor (not the 352 one), divide by 255, batch all hands (≤ 2) in one `execute`, softmax.

### 5. `engine/pipeline.js`
```js
export async function createPipeline(modeKey, { onProgress } = {}) {
  const mode = MODES[modeKey];
  const det = await loadModel(mode.detector, onProgress);
  const gest = mode.gesture ? await loadModel(mode.gesture, onProgress) : null;
  warmUp(det, mode.input); if (gest) warmUp(gest, 96);
  return { step: (video) => runFrame(video, det, gest, mode), dispose: () => { det.dispose(); gest?.dispose(); } };
}
```
- `runFrame` returns `{ boxes: [{cls, score, x, y, w, h, gesture?}], timings: {pre, det, post, cls} }`.
- Read results with one `await t.data()` per model output, not per box.
- Switching mode = `dispose()` the old pipeline, then create the new one (models of the other mode load on demand, see file 11).

### 6. Uncapped inference loop
**Decision:** the inference loop is **uncapped**. Each frame starts as soon as the previous one finishes, so every phone runs at its own maximum. 10 fps is the minimum, not a target.

- **Scheduling:** never start a frame before the previous one finished. Do not add a timer, fps cap or deliberate skip. Use `video.requestVideoFrameCallback` (else `requestAnimationFrame`) only to record that a new camera frame has arrived. When an inference finishes and a newer frame is already there, start on it at once (yield once, for example through a `MessageChannel`, so the page can paint). Otherwise start when it arrives, so one camera frame is never counted twice.
- **Display:** the `<video>` element plays at the native camera rate. Only the boxes and labels on the overlay canvas update, at the detection rate.
- **Live fps counter:** shown on screen at all times, a rolling average of detection fps over the last 30 frames.
- **Automatic fallback:** if the 2-second average detection fps drops below 11, switch the detector input from 352 px to 288 px (grid 22×22 → 18×18, read from the output shape). Start measuring after warm-up, ignore time while the tab is hidden, and switch one way only for the session so it cannot flip back and forth. The overlay shows the current input size.
- **Export requirement:** the shipped detector must accept both 352 and 288 input from the same files. Verify this on the first TF.js export (file 08); if the converted graph has a fixed shape, solve it there without adding a second weight download.
- **Cost:** running uncapped drains the battery and heats the phone. This setting is for the demo only.

---

## Acceptance criteria
- [ ] Quick mode runs end-to-end with only `/models/quick/s3/` loaded (no Full files requested: check the Network tab)
- [ ] Full mode runs with detector + gesture; at most 2 hands classified per frame
- [ ] Unit tests for IoU, NMS, decode pass (Vitest, in CI)
- [ ] `tf.memory().numTensors` flat over 2 minutes of running
- [ ] `?backend=wasm` works and is shown in the stats overlay
- [ ] Per-stage timings available to the overlay
- [ ] Inference loop is uncapped: the next frame starts as soon as the previous one finishes
- [ ] Live fps counter (rolling average) visible on screen
- [ ] Input switches from 352 to 288 when the 2-second average is below 11 fps
- [ ] Video plays at native camera rate; boxes update at detection rate
- [ ] Same decode/NMS code used by `eval/` (import, not copy)

## Deliverables
- `web/src/engine/{backend,modes,loader,preprocess,decode,nms,classify,smooth,pipeline}.js` + tests

## Risks and fallbacks
| Risk | Fallback |
|---|---|
| WebGL first frame slow (shader compile) | warm-up during camera start; show "warming up" |
| Output layout not as expected | read shape at load; decode test against eval harness numbers |
| Memory leak | `tf.tidy`, dispose; overlay shows tensor count |
| `DecompressionStream` missing on an old browser | serve raw `.bin` as fallback path |
| Too slow on phone | see file 12 levers (smaller input, skip frames, worker) |

---

## Git
- **Issue title:** Build the browser inference engine for both modes
- **Labels:** `type: feature`, `area: web`, `priority: high`
- **Branch:** `feat/engine-inference-loop`
- **Example commits:**
  - `feat(engine): pick webgl backend with wasm fallback and warm-up`
  - `feat(engine): load gzipped weight shards through decompression stream`
  - `feat(engine): decode fastestdet grid and run class-aware nms`
  - `feat(engine): classify hand crops from full frame with smoothing`
  - `test(engine): cover iou, nms and grid decoding`
- **PR title:** `feat(engine): add mode-agnostic tfjs inference pipeline`
- **PR checklist additions:** Network tab screenshot for Quick-only load, tensor count over time, fps on a laptop.
