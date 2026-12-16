// FastestDet output, NHWC [1, grid, grid, channels]: obj, tx, ty, tw, th, class probabilities.
const sigmoid = (v) => 1 / (1 + Math.exp(-v));

export function decode(data, { grid, channels, classChannels, threshold = 0.5 }) {
  const boxes = [];
  const classes = Object.entries(classChannels);
  for (let row = 0; row < grid; row++) {
    for (let col = 0; col < grid; col++) {
      const o = (row * grid + col) * channels;
      let cls;
      let best = 0;
      for (const [name, channel] of classes) {
        if (data[o + channel] > best) [cls, best] = [name, data[o + channel]];
      }
      const score = data[o] ** 0.6 * best ** 0.4;
      if (!(score > threshold)) continue;
      const w = sigmoid(data[o + 3]);
      const h = sigmoid(data[o + 4]);
      const cx = (col + Math.tanh(data[o + 1])) / grid;
      const cy = (row + Math.tanh(data[o + 2])) / grid;
      boxes.push({ cls, score, x: cx - w / 2, y: cy - h / 2, w, h });
    }
  }
  return boxes;
}
