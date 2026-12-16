export function draw(canvas, boxes) {
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.lineWidth = 3;
  ctx.font = '16px system-ui, sans-serif';
  for (const b of boxes) {
    const [x, y, w, h] = [b.x * canvas.width, b.y * canvas.height, b.w * canvas.width, b.h * canvas.height];
    const label = b.cls === 'hand' ? `hand: ${b.gesture ?? '…'}` : `${b.cls} ${b.score.toFixed(2)}`;
    ctx.strokeStyle = ctx.fillStyle = b.cls === 'hand' ? '#fa0' : '#0f0';
    ctx.strokeRect(x, y, w, h);
    ctx.fillText(label, x + 4, Math.max(y - 4, 16));
  }
}
