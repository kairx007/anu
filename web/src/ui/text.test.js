import { describe, expect, it } from 'vitest';
import { explain, statsText } from './text.js';

describe('text', () => {
  it('explains a denied camera', () => {
    expect(explain({ name: 'NotAllowedError', message: '' })).toMatch(/denied/);
  });
  it('does not invent an accuracy', () => {
    const text = statsText({ fps: 12, timings: { det: 50 }, ready: 3000, backend: 'webgl', rung: 's3' });
    expect(text).toContain('accuracy not measured');
    expect(text).toContain('12.0 fps');
  });
});
