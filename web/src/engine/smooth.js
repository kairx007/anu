import { iou } from './nms.js';

// Follows each hand between frames and shows a gesture only once it is steady:
// the majority of the last 5 predictions, seen at least 3 times, else null.
export function createSmoother({ history = 5, needed = 3, match = 0.3 } = {}) {
  let tracks = [];
  return (hands) => {
    const free = [...tracks];
    tracks = hands.map((hand) => {
      let best = -1;
      free.forEach((t, i) => {
        if (iou(t.box, hand) > match && (best < 0 || iou(t.box, hand) > iou(free[best].box, hand))) best = i;
      });
      const seen = best < 0 ? [] : free.splice(best, 1)[0].seen;
      return { box: hand, seen: [...seen, hand.gesture].slice(-history) };
    });
    return tracks.map(({ box, seen }) => {
      const counts = new Map();
      for (const g of seen) counts.set(g, (counts.get(g) ?? 0) + 1);
      const [gesture, count] = [...counts].sort((a, b) => b[1] - a[1])[0];
      return { ...box, gesture: count >= needed ? gesture : null };
    });
  };
}
