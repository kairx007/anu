# Web app: load order, offline and measured ready times

- Plain JavaScript, no UI framework. Quick is the default mode; Full stays disabled until its models exist.
- Switching mode or model size reloads the page, so the other files are fetched only then.
- The service worker is registered after the first detection and saves only what the page loaded.
- Cache lookups ignore `Vary`; without that the offline reload failed with `vite preview`.

## Measured on 2026-12-16 (laptop, headless Chrome, `vite preview`, not a phone)

| Check | Result |
|---|---|
| Quick ready on "Slow 4G" emulation (1.44 Mbps, 562.5 ms), cache off, 5 runs | 3.9, 3.8, 3.8, 3.8, 3.8 s; median 3.8 s |
| Files requested on first load | page, script, s3 model, sizes.json, results.json |
| Requests that are not GET or go to another origin | none |
| Reload with the server stopped and HTTP cache cleared | works |

To repeat on the phone and on the deployed HTTPS URL.

## Score cut-off for Quick: 0.65

Reported: the app drew "person" on things that were not people. Measured on 2026-12-16 with the s3 model on 500 random COCO val2017 photos (250 with no person, 250 with people):

| Cut-off | Person-free photos with a box | Boxes on a real person | People found (at least 3% of the photo) |
|---|---|---|---|
| 0.50 | 12.8% | 68% | 81% |
| 0.60 | 8.8% | 77% | 79% |
| 0.65 | 5.2% | 83% | 77% |

Also requiring "person" to be the highest of the 80 classes changed these by at most 1 point, so it was not added.
