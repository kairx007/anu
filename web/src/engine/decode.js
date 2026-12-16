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

// YOLO11 output: [1, 4 + classes, anchors] (or transposed): cx, cy, w, h in input pixels, then
// class scores. Boxes come back as fractions of the square input.
export function decodeYolo(data, { shape, size, classes, threshold }) {
  const channels = 4 + classes.length;
  const channelsFirst = shape[1] === channels;
  const anchors = channelsFirst ? shape[2] : shape[1];
  const at = (a, c) => data[channelsFirst ? c * anchors + a : a * channels + c];
  const boxes = [];
  for (let a = 0; a < anchors; a++) {
    let best = 0;
    for (let c = 1; c < classes.length; c++) if (at(a, 4 + c) > at(a, 4 + best)) best = c;
    const score = at(a, 4 + best);
    if (!(score > threshold)) continue;
    const w = at(a, 2) / size;
    const h = at(a, 3) / size;
    boxes.push({ cls: classes[best], score, x: at(a, 0) / size - w / 2, y: at(a, 1) / size - h / 2, w, h });
  }
  return boxes;
}

// Boxes found on a frame padded to a square (right or bottom) back to fractions of the frame.
export function unpad(boxes, width, height) {
  const side = Math.max(width, height);
  const [sx, sy] = [side / width, side / height];
  return boxes.map((b) => ({ ...b, x: b.x * sx, y: b.y * sy, w: b.w * sx, h: b.h * sy }));
}
