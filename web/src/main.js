import * as tf from '@tensorflow/tfjs-core';
import { initBackend } from './engine/backend.js';
import { startLoop } from './engine/loop.js';
import { createMeter } from './engine/meter.js';
import { MODES } from './engine/modes.js';
import { createPipeline } from './engine/pipeline.js';
import { draw } from './ui/draw.js';
import { explain, statsView } from './ui/text.js';

const $ = (selector) => document.querySelector(selector);
const params = new URLSearchParams(location.search);
const wanted = params.get('mode') ?? localStorage.getItem('mode');
const modeKey = MODES[wanted]?.available ? wanted : 'quick';
const mode = MODES[modeKey];
const rung = mode.rungs.includes(params.get('rung')) ? params.get('rung') : mode.rungs.at(-1);
localStorage.setItem('mode', modeKey);

// Switching reloads the page: the other mode's files are fetched only then.
function switcher(container, keys, current, name, label, enabled = () => true) {
  for (const key of keys) {
    const button = document.createElement('button');
    button.textContent = label(key);
    button.disabled = !enabled(key);
    button.setAttribute('aria-pressed', String(key === current));
    button.onclick = () => {
      const next = new URLSearchParams(location.search);
      next.set(name, key);
      location.search = next;
    };
    container.append(button);
  }
}
switcher($('#modes'), Object.keys(MODES), modeKey, 'mode',
  (k) => (MODES[k].available ? MODES[k].label : `${MODES[k].label} · soon`),
  (k) => MODES[k].available);
if (params.has('demo')) {
  $('#rungs').hidden = false;
  switcher($('#rungs'), mode.rungs, rung, 'rung', (k) => ({ s1: 'fp32', s2: 'fp16', s3: 'uint8' })[k]);
}

const device = $('#device');
device.value = localStorage.getItem('device') ?? '';
device.onchange = () => localStorage.setItem('device', device.value);
navigator.userAgentData?.getHighEntropyValues(['model']).then(({ model }) => {
  if (model && !device.value) device.value = model;
});

const json = (url) => fetch(url).then((r) => (r.ok ? r.json() : null)).catch(() => null);

async function cacheForOffline() {
  if (!import.meta.env.PROD || !('serviceWorker' in navigator)) return;
  await navigator.serviceWorker.register('/sw.js');
  const { active } = await navigator.serviceWorker.ready;
  const loaded = performance.getEntriesByType('resource').map((e) => e.name)
    .filter((url) => url.startsWith(location.origin));
  active.postMessage({ urls: ['/', ...loaded] });
}

async function main() {
  const video = $('video');
  const canvas = $('canvas');
  const message = $('#message');
  const stats = $('#stats');
  if (!navigator.mediaDevices) throw new Error('The camera needs an https:// address.');

  // Camera, backend and model load side by side; the picture shows as soon as it can.
  const camera = navigator.mediaDevices
    .getUserMedia({ video: { facingMode: 'environment', width: { ideal: 640 }, height: { ideal: 480 } } })
    .then(async (stream) => {
      video.srcObject = stream;
      await video.play();
    });
  const model = initBackend(params.get('backend')).then(async (backend) => ({
    backend,
    pipeline: await createPipeline(modeKey, { rung, onProgress: (p) => { $('#progress').value = p; } }),
  }));
  const [, { backend, pipeline }] = await Promise.all([camera, model]);

  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  draw(canvas, (await pipeline.step(video)).boxes);
  const ready = performance.now(); // counted from the start of the page load
  $('#progress').hidden = true;
  message.textContent = backend === 'wasm' ? 'WebGL is not in use; running on WASM.' : '';
  $('#card').hidden = false;

  const meter = createMeter();
  document.addEventListener('visibilitychange', () => meter.reset());
  let expanded = false;
  stats.onclick = () => {
    expanded = !expanded;
    stats.setAttribute('aria-expanded', String(expanded));
    $('#phone').hidden = !expanded;
  };
  let sizes = null;
  let results = null;

  startLoop(video, async () => {
    const { boxes, timings } = await pipeline.step(video);
    draw(canvas, boxes);
    meter.add(performance.now());
    if (!document.hidden && meter.shouldShrink()) await pipeline.shrink();
    const view = statsView({
      device: device.value, backend, fps: meter.fps(), timings, ready, rung, expanded,
      modelBytes: sizes?.[rung] && sizes[rung].weights_gzip_bytes + sizes[rung].model_json_bytes,
      accuracy: results?.[modeKey]?.[rung]?.person_ap50,
      input: pipeline.size, tensors: tf.memory().numTensors,
      people: boxes.filter((b) => b.cls === 'person').length,
    });
    $('#fps').innerHTML = `${view.fps} <small>fps</small>`;
    $('#count').textContent = view.count;
    $('#chips').replaceChildren(...view.chips.map((text) =>
      Object.assign(document.createElement('span'), { textContent: text })));
    $('#details').textContent = view.details;
  }, { onError: (e) => { message.textContent = explain(e); } });

  // Only after the first detection, so nothing competes with the model download.
  [sizes, results] = await Promise.all([json(`/models/${modeKey}/sizes.json`), json('/results.json')]);
  await cacheForOffline().catch((e) => console.warn('offline copy failed', e));
}

main().catch((e) => {
  $('#progress').hidden = true;
  $('#message').textContent = explain(e);
});
