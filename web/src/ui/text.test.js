import { describe, expect, it } from 'vitest';
import { explain, statsView } from './text.js';

describe('text', () => {
  it('explains a denied camera', () => {
    expect(explain({ name: 'NotAllowedError', message: '' })).toMatch(/denied/);
  });
  it('does not invent an accuracy', () => {
    const text = statsView({ fps: 12, timings: { det: 50 }, ready: 3000, backend: 'webgl', rung: 's3' });
    expect(text.chips).toContain('accuracy not measured');
    expect(text.fps).toBe('12.0');
    expect(text.details).toBe('');
  });
  it('shows the phone model as a chip when provided', () => {
    const text = statsView({ device: 'Redmi 12', fps: 10, timings: { det: 80 }, ready: 4000, backend: 'wasm', rung: 's3' });
    expect(text.chips[0]).toBe('Redmi 12');
  });
});
