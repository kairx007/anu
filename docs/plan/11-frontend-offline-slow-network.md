# Frontend: mode switch, fast first load, offline

## Goal
The web app people actually open: camera view with boxes, a **mode switch** (Quick / Full), a **rung switch** (S0 / S1 / S3 … for the demo comparison), a stats overlay, and a load path where **each mode on its own is ready in under 5 seconds on Chrome DevTools "Slow 4G"**, works **offline** after the first visit, and never sends an image anywhere.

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
- `10-browser-inference-engine.md` (`createPipeline`, `MODES`).
- Model folders and `web/public/results.json` (file 09).
- Vite 8, Preact 11.3.0 + htm 3.1.1 (or plain JS if preferred: ~5 KB difference).

---

## Theory

### 1. Where the 5 seconds go
```
 Slow 4G preset ≈ 1.44 Mbps down (~180 KB/s) + ~560 ms extra latency per request (DevTools numbers)

 0 s ─ HTML (small) ─► JS bundle (~150 KB br: TF.js core+webgl+converter, app) ─► model.json ─► weights
                       └── camera permission + getUserMedia start in parallel ──┘
                                                         └── WebGL warm-up while weights download
 ready = first frame with boxes drawn
```
Rough page budget (estimate from earlier research): TF.js WebGL ~148 KB br + app ~10 KB + Quick model ~220 KB gz (pretrained FastestDet uint8, 80-class head) ≈ 380–425 KB → ~3–4 s transfer + a few round trips. Full mode adds ~60–100 KB for the gesture model but uses a 2-class head (smaller detector). Each mode must pass alone.

Strict DevTools "3G" (400 kbps + 2 s latency) cannot fit 400 KB in 5 s. If organisers mean that preset, say so in the demo and show the Slow 4G number plus the strict 3G number honestly.

### 2. Tricks that matter (in order of effect)
1. **Fewer bytes**: individual TF.js packages, not the full bundle; uint8 weights, gzipped; no UI framework or a 5 KB one; no fonts, no icon libraries (inline SVG).
2. **Fewer round trips**: one weight shard per model (`--weight_shard_size_bytes` large enough); `<link rel="preload">` for `model.json` and the shard of the **default mode only**; `<link rel="modulepreload">` for the main JS chunk.
3. **Overlap**: ask for the camera and start WebGL warm-up while weights download; first paint shows the camera image immediately.
4. **Lazy other mode**: the non-selected mode's files are fetched only when the user switches. Its loading shows a progress bar.
5. **Cache forever, update safely**: hashed file names for JS; model folders versioned (`/models/v1/...` or hashed) so they can be cached `immutable`; `index.html` and `sw.js` never cached long.

### 3. Service worker (offline)
```
 first visit:  page ─► network ─► show result ─► register sw.js (after first detection, not before:
                                                  avoid competing for bandwidth during the 5 s)
               sw install: cache app shell (index.html, JS, CSS, wasm) + the mode files already used
 later visit:  sw: cache first for app + models → works in airplane mode
 mode switch:  sw: fetch other mode from network once, put it in the cache → both offline afterwards
 update:       new sw.js version → new cache name → old cache deleted on activate
```
Hand-written, ~60 lines; no Workbox (size and fewer surprises). The camera needs a **secure context** (HTTPS or localhost); so does the service worker.

### 4. Privacy by design
No `fetch` or `XMLHttpRequest` ever carries frame data. No analytics. Say "images never leave your phone" in the UI and prove it in the demo with the Network tab (only static files) and airplane mode.

---

## Tasks

### 1. `index.html`
- Inline critical CSS (< 2 KB). `<video playsinline muted>` and `<canvas>` stacked. 
- `<link rel="preload" as="fetch" crossorigin href="/models/quick/s3/detector/model.json">` and the `.bin.gz` shard. Default mode = Quick until Full is ready and tested; then decide (ADR-011). Keep Quick as the "emergency" mode always available.
- No external requests (fonts, CDNs).

### 2. UI (`web/src/ui/`)
```
 ┌───────────────────────────────────────────────┐
 │ [ Quick ● | Full ○ ]        [ S0  S1  S3 ]     │ ← mode switch, rung switch
 │                                               │
 │            camera + boxes + labels            │
 │                                               │
 │ person 0.91   hand: peace                      │
 ├───────────────────────────────────────────────┤
 │ Pixel 4a · webgl · 12.4 fps · det 58 ms        │ ← stats overlay (tap to expand)
 │ model 218 KB · ready in 3.6 s · AP 0.62 (S3)   │
 └───────────────────────────────────────────────┘
```
- **Mode switch**: Quick = person only, pretrained, no training needed; Full = person + hand + gesture. Switching disposes the old pipeline and loads the other mode with a progress bar (first time) or instantly (cached).
- **Rung switch** (demo only, behind `?demo=1` or a long-press): loads S0/S1/S3 of the current mode to show size and accuracy live. S0 is big and slow on purpose; label it "original".
- **Stats overlay**: device (from `navigator.userAgentData` model where available, else a text field the presenter fills), backend, fps (30-frame average), per-stage ms, model bytes (from `sizes.json`), ready time (`performance.now()` from navigation start to first drawn box), and accuracy from `results.json` for the active mode + rung.
- Errors in plain words: camera denied, no WebGL (switching to WASM), offline and mode not cached yet.

### 3. Load order (`web/src/main.js`)
1. Read mode from URL/localStorage (default Quick).
2. In parallel: `getUserMedia({ video: { facingMode: 'environment', width: 640, height: 480 } })`, `initBackend()`, `createPipeline(mode, { onProgress })`.
3. When all three resolve: start loop; record `ready` time.
4. After the first detection: `navigator.serviceWorker.register('/sw.js')`.

### 4. `web/public/sw.js`
- `CACHE = 'tvw-<version>'`; on install cache the app shell list (generated at build time by a tiny Vite plugin that writes `precache.json`) and the default mode's model files.
- Fetch: cache first for same-origin GET of `/assets/`, `/models/`, `/wasm/`; network first for `index.html` with cache fallback.
- When a model file of the other mode is fetched from network, `cache.put` it.
- On activate: delete caches not equal to `CACHE`.

### 5. Build checks
- `npm run build` then `node scripts/check-size.mjs web/dist quick=models/quick/s3 full=models/full/<shipped rung>` (from file 02): fails if either mode's model set is ≥ 1,000,000 bytes, or if page + that mode's models over the wire > 450 KB.
- Lighthouse in CI is optional; the real test is task 6.

### 6. Measure the 5 seconds (each mode separately)
- Chrome DevTools → Network → "Slow 4G", Disable cache, hard reload, `?mode=quick`; read `ready` from the overlay. Repeat 5 times, take the median. Same for `?mode=full`.
- Repeat on the phone via `chrome://inspect` port forwarding with throttling.
- Offline: load once, enable airplane mode, reload, both modes (after each was used once) must work.
- Record in `results.json` (`ready_ms_slow4g`, `offline_ok`) and in ADR-011.

---

## Acceptance criteria
**Mode A "Quick" (must pass before any training work is merged):**
- [ ] Model set < 1 MB; page + model ready in < 5 s on Slow 4G (median of 5, cache disabled)
- [ ] Only Quick files requested on first load (Network tab)
- [ ] Works offline after one visit
- [ ] Deployed and reachable over HTTPS (file 14)

**Mode B "Full":**
- [ ] Detector + gesture < 1 MB together; ready in < 5 s on Slow 4G when opened with `?mode=full`
- [ ] Switching Quick → Full loads only Full files, with a progress bar; offline after one use

**Both:**
- [ ] Stats overlay shows device, backend, fps, model size, ready time, accuracy for the active rung
- [ ] No request ever contains image data (checked in Network tab during a session)
- [ ] Clear messages for camera denied / no WebGL / offline-not-cached

## Deliverables
- `web/index.html`, `web/src/main.js`, `web/src/ui/*`, `web/public/sw.js`, Vite precache plugin
- ADR-011 with measured ready times per mode

## Risks and fallbacks
| Risk | Fallback |
|---|---|
| Over 5 s on Slow 4G | drop Preact (plain JS); smaller Quick input; remove unused TF.js kernels (custom bundle, see TF.js "size-optimized bundles" docs) |
| Full over 5 s alone | open Full from cached Quick shell; make Quick the default and say so |
| Service worker serves stale model after update | versioned cache name and model paths |
| iOS Safari camera quirks | `playsinline`, user gesture to start; test early if judges use iPhones |

---

## Git
- **Issue title:** Build the frontend with mode switch, fast first load and offline support
- **Labels:** `type: feature`, `area: web`, `priority: high`
- **Branch:** `feat/web-fast-load-offline`
- **Example commits:**
  - `feat(web): add quick and full mode switch with lazy loading`
  - `feat(web): preload default mode model and overlap camera start`
  - `feat(web): add stats overlay with fps, size, ready time and accuracy`
  - `feat(web): add cache-first service worker registered after first detection`
  - `perf(web): keep page under 450 kb compressed excluding models`
- **PR title:** `feat(web): add mode switch, fast load and offline service worker`
- **PR checklist additions:** ready-time table per mode (Slow 4G), Network tab screenshots, offline test result.
