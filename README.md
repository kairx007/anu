# anu (the atom)

Person and hand detection with hand gestures that runs fully in the browser. No image leaves the phone.

Live: https://anu.kairx.dev

The app uses our own two-class FastestDet detector (person, hand), trained from the released FastestDet weights on labels merged with a YOLO11n teacher, and a small gesture network distilled from a MobileNetV2 teacher.

Plan: [docs/plan/00-overview.md](docs/plan/00-overview.md). Model decision: [ADR-018](docs/decisions/ADR-018-student-models.md).

## Run the app

```bash
cd web && npm ci && npm run dev     # then open http://localhost:5173/
```

On a phone, forward port 5173 in `chrome://inspect/#devices` and open the same URL (the camera needs `localhost` or HTTPS).

URL options: `?input=288` uses the larger detector, `?threshold=` sets the score cut-off (people and hands must also score above 0.8), `?backend=wasm` or `?backend=webgl` forces the engine.

## Results

AP50 of the files the browser loads, on 500 held-out photos per class (COCO val2017 for person, HaGRID for hand):

| Detector | Input | Person | Hand |
|---|---|---|---|
| Released FastestDet, float32 (baseline, not shipped) | 352 | 0.508 | - |
| Ours, uint8 | 288 | 0.427 | 0.944 |
| Ours, uint8 (default) | 256 | 0.411 | 0.903 |

Person boxes at the default input, on 500 COCO photos, half with no person:

| Cut-off | Person-free photos with a box | Boxes on a real person |
|---|---|---|
| 0.80 (used) | 24.0% | 72% |
| 0.90 | 0.8% | 96% |

All model files together are about 461 KB.
