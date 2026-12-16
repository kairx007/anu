import * as tf from '@tensorflow/tfjs-core';
import '@tensorflow/tfjs-backend-webgl';
import { setWasmPaths } from '@tensorflow/tfjs-backend-wasm';
import wasm from '@tensorflow/tfjs-backend-wasm/dist/tfjs-backend-wasm.wasm?url';
import simd from '@tensorflow/tfjs-backend-wasm/dist/tfjs-backend-wasm-simd.wasm?url';
import threaded from '@tensorflow/tfjs-backend-wasm/dist/tfjs-backend-wasm-threaded-simd.wasm?url';

// Phones use WASM, computers WebGL; ?backend=wasm or ?backend=webgl overrides.
// WASM runs on several cores only when the server sends the COOP and COEP headers.
export async function initBackend(wanted) {
  const phone = navigator.userAgentData?.mobile ?? /Android|iPhone|iPad/.test(navigator.userAgent);
  if ((wanted ?? (phone ? 'wasm' : 'webgl')) !== 'wasm' && (await tf.setBackend('webgl').catch(() => false))) {
    await tf.ready();
    return 'webgl';
  }
  setWasmPaths({
    'tfjs-backend-wasm.wasm': wasm,
    'tfjs-backend-wasm-simd.wasm': simd,
    'tfjs-backend-wasm-threaded-simd.wasm': threaded,
  });
  await tf.setBackend('wasm');
  await tf.ready();
  // Plain 'wasm' in the stats card means one core.
  return self.crossOriginIsolated ? 'wasm threads' : 'wasm';
}
