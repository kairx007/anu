// Smoke test: Quick-mode model on the live camera, person boxes and timing only.
// URL options: ?rung=s1|s2|s3  ?backend=wasm
import * as tf from '@tensorflow/tfjs-core';
import '@tensorflow/tfjs-backend-webgl';
import { setWasmPaths } from '@tensorflow/tfjs-backend-wasm';
import { loadGraphModel } from '@tensorflow/tfjs-converter';
import wasm from '@tensorflow/tfjs-backend-wasm/dist/tfjs-backend-wasm.wasm?url';
import simd from '@tensorflow/tfjs-backend-wasm/dist/tfjs-backend-wasm-simd.wasm?url';
import threaded from '@tensorflow/tfjs-backend-wasm/dist/tfjs-backend-wasm-threaded-simd.wasm?url';

const params = new URLSearchParams(location.search);
const rung = params.get('rung') ?? 's3';
const video = document.querySelector('video');
const canvas = document.querySelector('canvas');
const stats = document.querySelector('#stats');
const SIZE = 352;
const GRID = 22;

async function gzFetch(url, init) {
  if (!url.endsWith('.bin')) return fetch(url, init);
  const res = await fetch(`${url}.gz`, init);
  let bytes = new Uint8Array(await res.arrayBuffer());
  // Some servers send .gz with Content-Encoding, so the browser has already inflated it.
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    bytes = new Uint8Array(await new Response(stream).arrayBuffer());
  }
  return new Response(bytes, { headers: { 'Content-Type': 'application/octet-stream' } });
}

async function initBackend() {
  if (params.get('backend') !== 'wasm' && (await tf.setBackend('webgl').catch(() => false))) return;
  setWasmPaths({
    'tfjs-backend-wasm.wasm': wasm,
    'tfjs-backend-wasm-simd.wasm': simd,
    'tfjs-backend-wasm-threaded-simd.wasm': threaded,
  });
  await tf.setBackend('wasm');
}

const sigmoid = (v) => 1 / (1 + Math.exp(-v));

const overlap = (a, b) => {
  const w = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const h = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = w * h;
  const area = (r) => (r.x2 - r.x1) * (r.y2 - r.y1);
  return inter / (area(a) + area(b) - inter);
};

// Person only: channel 5 of the 80-class softmax. Boxes are in 0..1.
function decode(out) {
  const boxes = [];
  for (let i = 0; i < GRID * GRID; i++) {
    const o = i * 85;
    const score = out[o] ** 0.6 * out[o + 5] ** 0.4;
    if (score < 0.5) continue;
    const cx = ((i % GRID) + Math.tanh(out[o + 1])) / GRID;
    const cy = (Math.floor(i / GRID) + Math.tanh(out[o + 2])) / GRID;
    const w = sigmoid(out[o + 3]);
    const h = sigmoid(out[o + 4]);
    boxes.push({ score, x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2 });
  }
  boxes.sort((a, b) => b.score - a.score);
  return boxes.filter((box, i) => boxes.slice(0, i).every((other) => overlap(box, other) < 0.45));
}

async function detect(model) {
  // The model expects BGR in 0..1; the camera gives RGB.
  const x = tf.tidy(() => {
    const frame = tf.image.resizeBilinear(tf.browser.fromPixels(video), [SIZE, SIZE]);
    return tf.expandDims(tf.div(tf.reverse(frame, 2), 255), 0);
  });
  const y = model.execute(x);
  const data = await y.data();
  tf.dispose([x, y]);
  return decode(data);
}

function draw(boxes) {
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = '#0f0';
  ctx.lineWidth = 3;
  for (const b of boxes) {
    ctx.strokeRect(b.x1 * canvas.width, b.y1 * canvas.height,
      (b.x2 - b.x1) * canvas.width, (b.y2 - b.y1) * canvas.height);
  }
}

async function main() {
  const started = performance.now();
  await initBackend();
  await tf.ready();
  const model = await loadGraphModel(`/models/quick/${rung}/detector/model.json`, { fetchFunc: gzFetch });
  video.srcObject = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: 'environment', width: { ideal: 640 }, height: { ideal: 480 } },
  });
  await video.play();
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  await detect(model); // warm-up
  const ready = performance.now() - started;

  const times = [];
  for (;;) {
    const t = performance.now();
    const boxes = await detect(model);
    times.push(performance.now() - t);
    if (times.length > 60) times.shift();
    draw(boxes);
    const median = [...times].sort((a, b) => a - b)[times.length >> 1];
    stats.textContent = `${rung} ${tf.getBackend()}  ready ${(ready / 1000).toFixed(1)} s\n`
      + `median ${median.toFixed(1)} ms  ${(1000 / median).toFixed(1)} fps (inference only)\n`
      + `people ${boxes.length}  tensors ${tf.memory().numTensors}`;
    await new Promise(requestAnimationFrame);
  }
}

main().catch((e) => { stats.textContent = `error: ${e.message}`; });
