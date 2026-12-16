// Boxes with a filled label. Sizes follow the camera resolution, so they look alike on any phone.
// `mirrored` flips box positions to match a mirrored front-camera picture; the text stays readable.
export function draw(canvas, boxes, mirrored = false) {
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const unit = Math.max(canvas.width, canvas.height) / 640;
  const size = 15 * unit;
  ctx.font = `600 ${size}px system-ui, sans-serif`;
  ctx.textBaseline = 'middle';
  ctx.lineWidth = 2.5 * unit;
  const taken = [];
  for (const b of boxes) {
    const [x, y, w, h] = [(mirrored ? 1 - b.x - b.w : b.x) * canvas.width, b.y * canvas.height, b.w * canvas.width, b.h * canvas.height];
    const color = b.cls === 'hand' ? '#fbbf24' : '#4ade80';
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 8 * unit);
    ctx.stroke();

    const label = b.cls === 'hand' ? `hand · ${b.gesture ?? '…'}` : `${b.cls} ${Math.round(b.score * 100)}%`;
    const tag = { x: Math.max(x, 0), y: Math.max(y - size * 1.5, 0), w: ctx.measureText(label).width + size * 0.8, h: size * 1.4 };
    // Move a label down while it would cover an earlier one.
    while (taken.some((o) => tag.x < o.x + o.w && o.x < tag.x + tag.w && tag.y < o.y + o.h && o.y < tag.y + tag.h)) {
      tag.y += tag.h;
    }
    taken.push(tag);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.roundRect(tag.x, tag.y, tag.w, tag.h, 5 * unit);
    ctx.fill();
    ctx.fillStyle = '#04130a';
    ctx.fillText(label, tag.x + size * 0.4, tag.y + tag.h / 2);
  }
}
