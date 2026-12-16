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
const wanted = params.get('mode'); // not remembered: the app always opens on Pretrained
const modeKey = MODES[wanted]?.available ? wanted : 'tiny';
const mode = MODES[modeKey];
// ?input=288 loads our larger detector, ?threshold= changes the score cut-off.
if (modeKey === 'tiny' && params.get('input') === '288') {
  Object.assign(mode, { detector: '/models/tiny-288/s3/detector/model.json', input: 288 });
}
if (params.has('threshold')) mode.threshold = Number(params.get('threshold'));
// ?input=352 loads the larger detector, to compare detection and speed.
if (modeKey === 'quick' && params.get('input') === '352') {
  Object.assign(mode, { detector: '/models/quick/s3/detector/model.json', input: 352 });
}
// ?input=352 loads the larger detector, to compare detection and speed.
if (params.get('input') === '352') {
  Object.assign(MODES.quick, { detector: '/models/quick/s3/detector/model.json', input: 352 });
}
const rung = mode.rungs.includes(params.get('rung')) ? params.get('rung') : mode.rungs.at(-1);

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
// Only deployed modes get a button, and a single button is no choice.
const deployed = Object.keys(MODES).filter((k) => MODES[k].available);
if (deployed.length > 1) switcher($('#modes'), deployed, modeKey, 'mode', (k) => MODES[k].label);
else $('#modes').hidden = true;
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
  // Saved too, so a slow phone can still switch to it offline.
  const spare = mode.detectorSmall
    ? [mode.detectorSmall, mode.detectorSmall.replace('model.json', 'group1-shard1of1.bin.gz')] : [];
  active.postMessage({ urls: ['/', ...loaded, ...spare] });
}

async function main() {
  const video = $('video');
  const canvas = $('canvas');
  const message = $('#message');
  const stats = $('#stats');
  if (!navigator.mediaDevices) throw new Error('The camera needs an https:// address.');

  // Camera, backend and model load side by side; the picture shows as soon as it can.
  let facing = localStorage.getItem('camera') === 'user' ? 'user' : 'environment';
  let switching = false;
  const openCamera = async (side) => {
    video.srcObject = await navigator.mediaDevices
      .getUserMedia({ video: { facingMode: side, width: { ideal: 640 }, height: { ideal: 480 } } });
    await video.play();
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    facing = side;
    video.classList.toggle('mirrored', side === 'user');
    localStorage.setItem('camera', side);
  };
  const camera = openCamera(facing);
  const model = initBackend(params.get('backend')).then(async (backend) => ({
    backend,
    pipeline: await createPipeline(modeKey, { rung, onProgress: (p) => { $('#progress').value = p; } }),
  }));
  const [, { backend, pipeline }] = await Promise.all([camera, model]);

  draw(canvas, (await pipeline.step(video)).boxes, facing === 'user');
  const ready = performance.now(); // counted from the start of the page load
  $('#progress').hidden = true;
  message.textContent = '';
  $('#card').hidden = false;
  const flip = $('#flip');
  flip.hidden = false;
  flip.onclick = async () => {
    const previous = facing;
    switching = true;
    flip.disabled = true;
    message.textContent = '';
    // Many phones cannot open the second camera until the first one is released.
    video.srcObject.getTracks().forEach((track) => track.stop());
    try {
      await openCamera(previous === 'user' ? 'environment' : 'user');
    } catch (e) {
      message.textContent = explain(e);
      await openCamera(previous);
    }
    meter.reset();
    switching = false;
    flip.disabled = false;
  };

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
    if (switching || !video.videoWidth) return;
    const { boxes, timings } = await pipeline.step(video);
    if (switching) return;
    draw(canvas, boxes, facing === 'user');
    meter.add(performance.now());
    if (!document.hidden && meter.shouldShrink()) await pipeline.shrink();
    const view = statsView({
      device: device.value, backend, fps: meter.fps(), timings, ready, rung, expanded,
      modelBytes: sizes?.[rung] && sizes[rung].weights_gzip_bytes + sizes[rung].model_json_bytes,
      accuracy: results?.[modeKey]?.[pipeline.size === 288 ? 'small' : rung]?.person_ap50,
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
  await pipeline.loadGesture().catch((e) => { message.textContent = explain(e); });
  [sizes, results] = await Promise.all([json(`/models/${modeKey}/sizes.json`), json('/results.json')]);
  await cacheForOffline().catch((e) => console.warn('offline copy failed', e));
}

main().catch((e) => {
  $('#progress').hidden = true;
  $('#message').textContent = explain(e);
});
