// Uncapped loop: the next detection starts as soon as the previous one has finished
// and the camera has a frame that was not processed yet. No timer and no fps cap.
export function startLoop(video, step, { onError = console.error } = {}) {
  let frame = 1;
  let done = 0;
  let wake = null;
  let running = true;
  const useCallback = 'requestVideoFrameCallback' in HTMLVideoElement.prototype;
  const next = () => {
    if (!running) return;
    frame++;
    wake?.();
    if (useCallback) video.requestVideoFrameCallback(next);
    else requestAnimationFrame(next);
  };
  next();

  // Lets the page paint between two frames without waiting for a timer.
  const pause = () => new Promise((resolve) => {
    const channel = new MessageChannel();
    channel.port1.onmessage = resolve;
    channel.port2.postMessage(null);
  });

  (async () => {
    while (running) {
      if (frame === done) await new Promise((resolve) => { wake = resolve; });
      wake = null;
      if (!running) break;
      done = frame;
      await step();
      await pause();
    }
  })().catch(onError);

  return () => {
    running = false;
    wake?.();
  };
}
