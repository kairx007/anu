import * as tf from '@tensorflow/tfjs-core';
import { classify } from './classify.js';
import { decode, decodeYolo, unpad } from './decode.js';
import { loadModel } from './loader.js';
import { MODES } from './modes.js';
import { nms } from './nms.js';
import { detectorInput, squareInput } from './preprocess.js';
import { createSmoother } from './smooth.js';

const MAX_HANDS = 2;

async function warmUp(model, size) {
  const zero = tf.zeros([1, size, size, 3]);
  const out = model.execute(zero);
  await out.data();
  tf.dispose([zero, out]);
}

export async function createPipeline(modeKey, { onProgress, rung = 's3' } = {}) {
  const mode = MODES[modeKey];
  let detector = await loadModel(mode.detector.replace('/s3/', `/${rung}/`), onProgress);
  let gesture = null; // loaded after the first detection, so the camera view is not held up
  let size = mode.input;
  await warmUp(detector, size);
  const smooth = createSmoother();

  async function step(video) {
    const t0 = performance.now();
    const frame = tf.browser.fromPixels(video);
    const yolo = mode.format === 'yolo';
    const input = yolo ? squareInput(frame, size) : detectorInput(frame, size);
    const t1 = performance.now();
    const output = detector.execute(input);
    const data = await output.data();
    const t2 = performance.now();
    let found;
    if (yolo) {
      const [height, width] = frame.shape;
      const { classes, threshold } = mode;
      found = unpad(decodeYolo(data, { shape: output.shape, size, classes, threshold }), width, height);
    } else {
      const [, grid, , channels] = output.shape;
      found = decode(data, { grid, channels, classChannels: mode.classChannels, threshold: mode.threshold });
    }
    let boxes = nms(found).filter((b) => b.score > (mode.minScore?.[b.cls] ?? 0));
    const t3 = performance.now();
    if (gesture) {
      const hands = boxes.filter((b) => b.cls === 'hand').slice(0, MAX_HANDS);
      const named = smooth(await classify(gesture, frame, hands));
      boxes = [...boxes.filter((b) => b.cls !== 'hand'), ...named];
    }
    tf.dispose([frame, input, output]);
    return {
      boxes,
      timings: { pre: t1 - t0, det: t2 - t1, post: t3 - t2, cls: performance.now() - t3 },
    };
  }

  return {
    step,
    async loadGesture() {
      if (!mode.gesture || gesture) return;
      const loaded = await loadModel(mode.gesture);
      await warmUp(loaded, 96);
      gesture = loaded;
    },
    get size() {
      return size;
    },
    // Switches to the 288 px detector. Returns false if this mode has none.
    async shrink() {
      if (!mode.detectorSmall || size === 288) return false;
      let small;
      try {
        small = await loadModel(mode.detectorSmall);
        await warmUp(small, 288);
      } catch (e) {
        console.warn('smaller model not loaded, keeping the current one', e);
        return false;
      }
      const old = detector;
      [detector, size] = [small, 288];
      old.dispose();
      return true;
    },
    dispose() {
      detector.dispose();
      gesture?.dispose();
    },
  };
}
