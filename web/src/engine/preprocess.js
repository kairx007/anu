import * as tf from '@tensorflow/tfjs-core';

// Detector input: [1, size, size, 3], BGR in 0..1. `frame` is the RGB camera tensor.
export function detectorInput(frame, size) {
  return tf.tidy(() => {
    const small = tf.image.resizeBilinear(frame, [size, size]);
    return tf.expandDims(tf.div(tf.reverse(small, 2), 255), 0);
  });
}
