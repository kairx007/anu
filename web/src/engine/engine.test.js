import { decodeYolo, unpad } from './decode.js';
import { describe, expect, it } from 'vitest';
import { cropArea } from './classify.js';
import { decode } from './decode.js';
import { createMeter } from './meter.js';
import { iou, nms } from './nms.js';
import { createSmoother } from './smooth.js';

const box = (x, score = 0.9, cls = 'person') => ({ cls, score, x, y: 0, w: 0.4, h: 0.4 });

describe('nms', () => {
  it('computes overlap', () => {
    expect(iou(box(0), box(0))).toBeCloseTo(1);
    expect(iou(box(0), box(0.5))).toBe(0);
    expect(iou(box(0), box(0.2))).toBeCloseTo(1 / 3);
  });
  it('drops overlapping boxes of the same class only', () => {
    const kept = nms([box(0.01, 0.6), box(0), box(0, 0.5, 'hand'), box(0.5, 0.7)]);
    expect(kept.map((b) => [b.cls, b.score])).toEqual([['person', 0.9], ['person', 0.7], ['hand', 0.5]]);
  });
});

describe('decode', () => {
  it('turns one cell into one box', () => {
    const data = new Float32Array(4 * 7);
    data.set([1, 0, 0, 0, 0, 0, 1], 2 * 7); // row 1, column 0, a certain hand
    const found = decode(data, { grid: 2, channels: 7, classChannels: { person: 5, hand: 6 } });
    expect(found).toEqual([{ cls: 'hand', score: 1, x: -0.25, y: 0.25, w: 0.5, h: 0.5 }]);
  });
});

describe('smoother', () => {
  it('names a gesture after three matching frames and keeps it through one flicker', () => {
    const smooth = createSmoother();
    const frame = (gesture) => smooth([{ ...box(0, 0.9, 'hand'), gesture }])[0].gesture;
    expect(['fist', 'fist', 'fist', 'palm'].map(frame)).toEqual([null, null, 'fist', 'fist']);
  });
});

describe('meter', () => {
  const feed = (meter, gap, count) => {
    let asked = 0;
    for (let i = 0; i < count; i++) {
      meter.add(i * gap);
      if (meter.shouldShrink()) asked++;
    }
    return asked;
  };
  it('counts frames per second', () => {
    const meter = createMeter();
    feed(meter, 50, 40);
    expect(meter.fps()).toBeCloseTo(20);
  });
  it('asks for the smaller input once, and only when slow', () => {
    expect(feed(createMeter(), 80, 100)).toBe(0); // 12.5 fps
    expect(feed(createMeter(), 100, 100)).toBe(1); // 10 fps
    expect(feed(createMeter(), 100, 15)).toBe(0); // under 2 s of data
  });
});

describe('cropArea', () => {
  it('matches the training crop', () => {
    // data.crop_box((0.4, 0.4, 0.2, 0.1), 100, 100) -> (36, 31, 64, 59)
    const [y1, x1, y2, x2] = cropArea({ x: 0.4, y: 0.4, w: 0.2, h: 0.1 }, 100, 100);
    expect([x1, y1, x2, y2].map((v) => Math.round(v * 100))).toEqual([36, 31, 64, 59]);
  });
});

it('reads YOLO output in either layout and undoes the padding', () => {
  // two anchors, channels first: cx, cy, w, h, person, hand
  const data = [96, 10, 48, 10, 192, 4, 96, 4, 0.1, 0.2, 0.9, 0.1];
  const boxes = decodeYolo(data, { shape: [1, 6, 2], size: 384, classes: ['person', 'hand'], threshold: 0.5 });
  expect(boxes).toEqual([{ cls: 'hand', score: 0.9, x: 0, y: 0, w: 0.5, h: 0.25 }]);
  expect(unpad(boxes, 640, 480)[0].h).toBeCloseTo(1 / 3);
});
