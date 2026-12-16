// Smoke test: the engine on the live camera, with boxes and a few numbers.
// URL options: ?backend=wasm
import * as tf from '@tensorflow/tfjs-core';
import { initBackend } from './engine/backend.js';
import { startLoop } from './engine/loop.js';
import { createMeter } from './engine/meter.js';
import { createPipeline } from './engine/pipeline.js';

const video = document.querySelector('video');
const canvas = document.querySelector('canvas');
const stats = document.querySelector('#stats');
const fail = (e) => { stats.textContent = `error: ${e.message}`; };

function draw(boxes) {
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = '#0f0';
  ctx.lineWidth = 3;
  for (const b of boxes) {
    ctx.strokeRect(b.x * canvas.width, b.y * canvas.height, b.w * canvas.width, b.h * canvas.height);
  }
}

async function main() {
  const started = performance.now();
  const camera = navigator.mediaDevices.getUserMedia({
    video: { facingMode: 'environment', width: { ideal: 640 }, height: { ideal: 480 } },
  });
  const backend = await initBackend(new URLSearchParams(location.search).get('backend'));
  const pipeline = await createPipeline('quick');
  video.srcObject = await camera;
  await video.play();
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  await pipeline.step(video); // first run on a real frame
  const ready = performance.now() - started;

  const meter = createMeter();
  document.addEventListener('visibilitychange', () => meter.reset());
  startLoop(video, async () => {
    const { boxes, timings } = await pipeline.step(video);
    draw(boxes);
    meter.add(performance.now());
    if (!document.hidden && meter.shouldShrink()) await pipeline.shrink();
    stats.textContent = `${backend}  ${pipeline.size} px  ready ${(ready / 1000).toFixed(1)} s\n`
      + `${meter.fps().toFixed(1)} fps  detector ${timings.det.toFixed(0)} ms\n`
      + `people ${boxes.length}  tensors ${tf.memory().numTensors}`;
  }, { onError: fail });
}

main().catch(fail);
