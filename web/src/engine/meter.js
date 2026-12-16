// Frame rate counter and the one-way switch to the smaller input.
export function createMeter({ window = 30, slowFps = 11, slowMs = 2000 } = {}) {
  let times = [];
  let slowWindow = [];
  let dropped = false;
  return {
    // `now` is the time a detection finished, in ms.
    add(now) {
      times = [...times, now].slice(-(window + 1));
      slowWindow.push(now);
      while (slowWindow[1] <= now - slowMs) slowWindow.shift();
    },
    fps() {
      if (times.length < 2) return 0;
      return ((times.length - 1) * 1000) / (times.at(-1) - times[0]);
    },
    // True once, when the average over a full 2 s drops below the limit.
    shouldShrink() {
      const span = slowWindow.length > 1 ? slowWindow.at(-1) - slowWindow[0] : 0;
      if (dropped || span < slowMs) return false;
      dropped = ((slowWindow.length - 1) * 1000) / span < slowFps;
      return dropped;
    },
    // Call after a pause (hidden tab), so the gap does not count as slowness.
    reset() {
      times = [];
      slowWindow = [];
    },
  };
}
