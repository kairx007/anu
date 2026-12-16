# anu (the atom)

Tiny person and hand-gesture detection that runs fully in the browser. No image leaves the phone.

Two modes: **Quick** (pretrained FastestDet, person only) and **Full** (person, hand and gesture, to be trained).

Plan: [docs/plan/00-overview.md](docs/plan/00-overview.md)

## Run the smoke test

```bash
cd web && npm ci && npm run dev     # then open http://localhost:5173/smoke.html
```

On a phone, forward port 5173 in `chrome://inspect/#devices` and open the same URL (the camera needs `localhost` or HTTPS).

## Results

No measured results yet.
