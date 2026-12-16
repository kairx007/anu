import { createHash } from 'node:crypto';
import { readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { defineConfig } from 'vite';

const walk = (dir) => readdirSync(dir).flatMap((name) => {
  const path = join(dir, name);
  return statSync(path).isDirectory() ? walk(path) : [path];
});

// The threaded WASM loader starts its workers from a copy of its own source text, which
// minification breaks ("e is not defined"). Point them at the library's untouched file instead.
const threadWorkerFile = () => ({
  name: 'thread-worker-file',
  apply: 'build',
  transform(code, id) {
    if (!id.endsWith('tfjs-backend-wasm/dist/backend_wasm.js')) return null;
    const copy = /new Blob\(\[`var WasmBackendModuleThreadedSimd = ` \+\s*wasmFactoryThreadedSimd\.toString\(\)\], \{ type: 'text\/javascript' \}\)/;
    if (!copy.test(code)) this.error('the threaded WASM loader changed; check thread-worker-file');
    // Absolute, because the worker itself runs from a blob: URL.
    return code.replace(copy, "self.location.origin + '/wasm-threads.js'");
  },
  generateBundle() {
    const source = readFileSync('node_modules/@tensorflow/tfjs-backend-wasm/wasm-out/tfjs-backend-wasm-threaded-simd.js');
    this.emitFile({ type: 'asset', fileName: 'wasm-threads.js', source });
  },
});

// Stamps sw.js with a hash of everything built, models included.
const versionServiceWorker = () => ({
  name: 'version-service-worker',
  apply: 'build',
  closeBundle() {
    const hash = createHash('sha256');
    for (const file of walk('dist').sort()) hash.update(file).update(readFileSync(file));
    const sw = readFileSync('dist/sw.js', 'utf8').replace('__VERSION__', hash.digest('hex').slice(0, 12));
    writeFileSync('dist/sw.js', sw);
  },
});

// The same two headers the live site sends, so WASM threads behave alike here.
const isolation = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' };

export default defineConfig({
  plugins: [threadWorkerFile(), versionServiceWorker()],
  preview: { headers: isolation },
});
