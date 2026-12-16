import * as tf from '@tensorflow/tfjs-core';
import { GESTURE_CLASSES } from './modes.js';

// Same rule as crop_box in ml/src/tinyvision/data.py: square, 20% wider on each side.
// Returns [y1, x1, y2, x2] in 0..1, the order cropAndResize takes.
export function cropArea(box, width, height) {
  const cx = (box.x + box.w / 2) * width;
  const cy = (box.y + box.h / 2) * height;
  const half = (Math.max(box.w * width, box.h * height) * 1.4) / 2;
  const clamp = (v) => Math.min(Math.max(v, 0), 1);
  return [clamp((cy - half) / height), clamp((cx - half) / width),
    clamp((cy + half) / height), clamp((cx + half) / width)];
}

const MIN_GESTURE = 0.8;

// Crops the hands from the full-resolution frame and names a gesture for each.
// Expects a model that takes RGB in 0..1 and returns logits; confirm when it is trained.
export async function classify(model, frame, hands) {
  if (hands.length === 0) return [];
  const probabilities = tf.tidy(() => {
    const [height, width] = frame.shape;
    const image = tf.expandDims(tf.cast(frame, 'float32'), 0);
    const crops = tf.image.cropAndResize(image, hands.map((h) => cropArea(h, width, height)),
      hands.map(() => 0), [96, 96]);
    // The exported graph takes one crop at a time.
    const logits = tf.split(tf.div(crops, 255), hands.length).map((crop) => model.execute(crop));
    return tf.softmax(tf.concat(logits));
  });
  const data = await probabilities.data();
  probabilities.dispose();
  const n = GESTURE_CLASSES.length;
  return hands.map((hand, i) => {
    const row = data.subarray(i * n, (i + 1) * n);
    const best = Math.max(...row);
    // A guess the model is unsure of counts as no gesture.
    return { ...hand, gesture: best > MIN_GESTURE ? GESTURE_CLASSES[row.indexOf(best)] : 'no_gesture' };
  });
}
