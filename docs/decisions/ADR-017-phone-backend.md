# Phones use single-threaded WASM

At 288 px a vivo V2431 gave about 8 fps with WebGL and 9 fps with single-threaded WASM. With multi-threaded WASM (COOP and COEP headers) it was slower, as reported on the phone on 2026-12-16; the figure was not recorded. Threads are off and the headers removed.
