// node scripts/check-size.mjs web/dist tiny=models/tiny full=models/full/s3
import { readdirSync, statSync, readFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { brotliCompressSync } from 'node:zlib';

const [dist, ...modes] = process.argv.slice(2);
const walk = d => readdirSync(d).flatMap(f => {
  const p = join(d, f); return statSync(p).isDirectory() ? walk(p) : [p]; });
const wire = f => f.endsWith('.gz') ? statSync(f).size : brotliCompressSync(readFileSync(f)).length;

// page = everything in dist except models and the wasm fallback (loaded only if WebGL fails)
const allFiles = walk(dist);
const page = allFiles.filter(f => !/[\\/]models[\\/]/.test(f) && !f.endsWith('.wasm'))
  .reduce((s, f) => s + wire(f), 0);
const wasmSimd = allFiles.filter(f => f.includes('wasm-simd') && !f.includes('threaded') && f.endsWith('.wasm'))
  .reduce((s, f) => s + wire(f), 0);
const MODEL_LIMIT = 1_000_000, FIRST_LOAD_LIMIT = 450 * 1024;
let ok = true;
console.log(`page over the wire: ${(page / 1024).toFixed(1)} KB (+wasm simd ${(wasmSimd / 1024).toFixed(1)} KB on mobile)`);
for (const arg of modes) {
  const [name, rel] = arg.split('=');
  const dir = join(dist, rel);
  if (!existsSync(dir)) { console.log(`${name}: ${rel} not built yet, skipped`); continue; }
  const files = walk(dir);
  const disk = files.reduce((s, f) => s + statSync(f).size, 0);   // gz shards + model.json
  const first = page + files.reduce((s, f) => s + wire(f), 0);
  console.log(`${name}: models ${(disk / 1024).toFixed(1)} KB on disk, first load ${(first / 1024).toFixed(1)} KB`);
  // Full is the large comparison option, loaded only when picked, so it has no limit.
  if (name !== 'full' && (disk >= MODEL_LIMIT || first > FIRST_LOAD_LIMIT)) ok = false;
}
process.exit(ok ? 0 : 1);
