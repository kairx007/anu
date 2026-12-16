import * as tf from '@tensorflow/tfjs-core';
import '@tensorflow/tfjs-backend-webgl';
import { setWasmPaths } from '@tensorflow/tfjs-backend-wasm';
import wasm from '@tensorflow/tfjs-backend-wasm/dist/tfjs-backend-wasm.wasm?url';
import simd from '@tensorflow/tfjs-backend-wasm/dist/tfjs-backend-wasm-simd.wasm?url';
import threaded from '@tensorflow/tfjs-backend-wasm/dist/tfjs-backend-wasm-threaded-simd.wasm?url';

// Phones use WASM on one core, computers WebGL; ?backend=wasm or ?backend=webgl overrides.
// Several threads were slower on the test phone (ADR-017).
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
  return 'wasm';
}
