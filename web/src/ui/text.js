// What the user reads: errors in plain words and the stats panel.
export function explain(error) {
  if (error.name === 'NotAllowedError') return 'Camera access was denied. Allow it in the site settings and reload.';
  if (error.name === 'NotFoundError') return 'No camera was found on this device.';
  if (/fetch|network|HTTP|404|504/i.test(error.message)) {
    return 'These model files are not saved yet and could not be downloaded. Connect to the internet and reload.';
  }
  return `Something went wrong: ${error.message}`;
}

// Words for the stats card: the frame rate, what is seen, short facts and, when open, details.
export function statsView(s) {
  const size = s.modelBytes ? `${(s.modelBytes / 1024).toFixed(0)} KB` : 'size unknown';
  const accuracy = s.accuracy == null ? 'accuracy not measured' : `person AP50 ${s.accuracy.toFixed(2)}`;
  const t = s.timings;
  return {
    fps: s.fps.toFixed(1),
    count: s.people === 1 ? '1 person' : `${s.people ?? 0} people`,
    chips: [
      ...(s.device ? [s.device] : []),
      `model ${size}`,
      `ready in ${(s.ready / 1000).toFixed(1)} s`,
      s.backend,
      accuracy,
    ],
    details: s.expanded
      ? [`${s.device || 'phone not named'} · ${s.rung} · input ${s.input} px`,
        `detector ${t.det.toFixed(0)} · pre ${t.pre.toFixed(0)} · post ${t.post.toFixed(0)} · gesture ${t.cls.toFixed(0)} ms`,
        `tensors ${s.tensors}`].join('\n')
      : '',
  };
}
