# PS7 Live Demo Script

1. **Problem & Architecture (30 s)**
   - Explain: *"PS7 asks for a < 1 MB vision model running fully in the browser on a budget phone, loading fast on slow data, and working offline without uploading frames."*
   - Show that `anu` runs **both** a 2-class `person + hand` detector (`256×256` FastestDet `uint8`) and a 6-class gesture classifier (`96×96` tiny CNN `uint8`) in **~450 KB (`461,073 B`) total**, using single-threaded **WASM** on phones (`backend.js`).

2. **Live Phone Run (60 s)**
   - Open `https://anu.kairx.dev` on the named budget Android phone.
   - Show person detection (`person` box), then raise a hand to show `hand` boxes + gestures (`palm`, `fist`, `thumbs_up`, `peace`, `one`, `no_gesture`).
   - Tap the stats card to point out the **phone model chip**, **FPS**, **`ready in X.X s`**, **model size**, and **`person AP50 0.41`** (`hand AP50 0.90`, `99.2%` gesture crop accuracy).

3. **Privacy & Offline Verification (60 s)**
   - Point out `on-device · nothing uploaded` and show the laptop DevTools `Network` tab: only static files (`html`, `js`, `wasm`, `model.json`, `.bin.gz`) load; zero frame uploads.
   - Enable **Airplane Mode** on the phone and reload: `sw.js` serves the app and both models offline.

4. **Shrink Steps & Unshrunk Comparison (75 s)**
   - Walk through [comparison.md](./comparison.md):
     - Unshrunk fp16 teachers (`YOLO11n` + `MobileNetV2`): `~8.90 MB` (`9,329,815 B`).
     - Distilled + `uint8` quantized + gzipped student models (`tiny`, 256 px + 96 px): `461,073 B` (`~450.3 KB`, **20.2× smaller**), `0.411` person AP50, `0.903` hand AP50, `99.2%` gesture accuracy.
     - Optional `?input=288` comparison (`0.427` person AP50, `0.944` hand AP50).
