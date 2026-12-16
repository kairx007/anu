// Boxes are {cls, score, x, y, w, h} with x, y the top-left corner, all in 0..1.
export function iou(a, b) {
  const w = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const h = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  const inter = w * h;
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}

// Keeps the best box and drops same-class boxes that overlap it too much.
export function nms(boxes, threshold = 0.5) {
  const kept = [];
  for (const box of [...boxes].sort((a, b) => b.score - a.score)) {
    if (kept.every((k) => k.cls !== box.cls || iou(k, box) <= threshold)) kept.push(box);
  }
  return kept;
}
