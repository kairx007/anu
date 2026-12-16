# Web app: load order, offline and measured ready times

- Plain JavaScript, no UI framework. Quick is the default mode; Full stays disabled until its models exist.
- Switching mode or model size reloads the page, so the other files are fetched only then.
- The service worker is registered after the first detection and saves only what the page loaded.
- Cache lookups ignore `Vary`; without that the offline reload failed with `vite preview`.

## Measured on 2026-12-16 (laptop, headless Chrome, `vite preview`, not a phone)

| Check | Result |
|---|---|
| Quick ready on "Slow 4G" emulation (1.44 Mbps, 562.5 ms), cache off, 5 runs | 3.9, 3.7, 3.7, 3.7, 3.7 s; median 3.7 s |
| Files requested on first load | page, script, s3 model, sizes.json, results.json |
| Requests that are not GET or go to another origin | none |
| Reload with the server stopped and HTTP cache cleared | works |

To repeat on the phone and on the deployed HTTPS URL.
