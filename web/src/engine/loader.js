import { loadGraphModel } from '@tensorflow/tfjs-converter';

// Weight files are stored gzipped. model.json names them without the .gz suffix.
export async function gzFetch(url, init) {
  if (!url.endsWith('.bin')) return fetch(url, init);
  const res = await fetch(`${url}.gz`, init);
  if (!res.ok) return res;
  let bytes = new Uint8Array(await res.arrayBuffer());
  // Some servers send .gz with Content-Encoding, so the browser has already inflated it.
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    bytes = new Uint8Array(await new Response(stream).arrayBuffer());
  }
  return new Response(bytes, { headers: { 'Content-Type': 'application/octet-stream' } });
}

export const loadModel = (url, onProgress) => loadGraphModel(url, { fetchFunc: gzFetch, onProgress });
