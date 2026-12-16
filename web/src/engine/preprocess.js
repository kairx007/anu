import * as tf from '@tensorflow/tfjs-core';

// Detector input: [1, size, size, 3], BGR in 0..1. `frame` is the RGB camera tensor.
export function detectorInput(frame, size) {
  return tf.tidy(() => {
    const small = tf.image.resizeBilinear(frame, [size, size]);
    return tf.expandDims(tf.div(tf.reverse(small, 2), 255), 0);
  });
}

// YOLO input: [1, size, size, 3], RGB in 0..1, padded to a square with grey so nothing is stretched.
export function squareInput(frame, size) {
  return tf.tidy(() => {
    const [height, width] = frame.shape;
    const side = Math.max(width, height);
    const square = tf.pad(tf.cast(frame, 'float32'), [[0, side - height], [0, side - width], [0, 0]], 114);
    return tf.expandDims(tf.div(tf.image.resizeBilinear(square, [size, size]), 255), 0);
  });
}
