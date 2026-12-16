// What the user reads: errors in plain words and the stats panel.
export function explain(error) {
  if (error.name === 'NotAllowedError') return 'Camera access was denied. Allow it in the site settings and reload.';
  if (error.name === 'NotFoundError') return 'No camera was found on this device.';
  if (/fetch|network|HTTP|404|504/i.test(error.message)) {
    return 'These model files are not saved yet and could not be downloaded. Connect to the internet and reload.';
  }
  return `Something went wrong: ${error.message}`;
}

export function statsText(s) {
  const size = s.modelBytes ? `${(s.modelBytes / 1024).toFixed(0)} KB` : 'unknown size';
  const accuracy = s.accuracy == null ? 'accuracy not measured' : `AP ${s.accuracy.toFixed(2)}`;
  const lines = [
    `${s.device || 'phone not named'} · ${s.backend} · ${s.fps.toFixed(1)} fps · det ${s.timings.det.toFixed(0)} ms`,
    `model ${size} (${s.rung}) · ready in ${(s.ready / 1000).toFixed(1)} s · ${accuracy}`,
  ];
  if (s.expanded) {
    const t = s.timings;
    lines.push(`input ${s.input} px · pre ${t.pre.toFixed(0)} · post ${t.post.toFixed(0)} · gesture ${t.cls.toFixed(0)} ms`,
      `tensors ${s.tensors} · boxes ${s.boxes}`);
  }
  return lines.join('\n');
}
