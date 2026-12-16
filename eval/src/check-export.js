// Compares each shipped TF.js rung with the source ONNX on one real image.
// Run from the repository root: node eval/src/check-export.js (needs uv for the ONNX reference).
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { gunzipSync } from 'node:zlib';
import * as tf from '@tensorflow/tfjs-core';
import '@tensorflow/tfjs-backend-wasm';
import { loadGraphModel } from '@tensorflow/tfjs-converter';

const dir = mkdtempSync(join(tmpdir(), 'anu-'));
const py = `
import sys, numpy as np, cv2, onnxruntime as ort
src = 'ml/third_party/FastestDet/'
img = cv2.resize(cv2.imread(src + 'data/3.jpg'), (352, 352), interpolation=cv2.INTER_AREA)
x = img.astype('float32') / 255          # HWC, BGR, as upstream runtime.py
x.tofile(sys.argv[1] + '/in.bin')
s = ort.InferenceSession(src + 'example/onnx-runtime/FastestDet.onnx')
y = s.run([], {s.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0]
y.transpose(0, 2, 3, 1).tofile(sys.argv[1] + '/ref.bin')
`;
execFileSync('uv', ['run', '-q', '--no-project', '--with', 'numpy', '--with', 'onnxruntime',
  '--with', 'opencv-python-headless', 'python', '-I', '-c', py, dir], { stdio: 'inherit' });
const floats = (f) => new Float32Array(new Uint8Array(readFileSync(join(dir, f))).buffer);
const input = floats('in.bin');
const ref = floats('ref.bin');

function fromDisk(modelDir) {
  return {
    load: async () => {
      const json = JSON.parse(readFileSync(join(modelDir, 'model.json')));
      const shards = json.weightsManifest.flatMap((g) => g.paths)
        .map((p) => gunzipSync(readFileSync(join(modelDir, `${p}.gz`))));
      return {
        modelTopology: json.modelTopology,
        signature: json.signature,
        weightSpecs: json.weightsManifest.flatMap((g) => g.weights),
        weightData: new Uint8Array(Buffer.concat(shards)).buffer,
      };
    },
  };
}

// Cells whose person score (obj^0.6 * p^0.4) passes the threshold.
function people(out, grid, threshold = 0.4) {
  const found = [];
  for (let i = 0; i < grid * grid; i++) {
    const score = out[i * 85] ** 0.6 * out[i * 85 + 5] ** 0.4;
    if (score > threshold) found.push([i, +score.toFixed(3)]);
  }
  return found;
}

await tf.setBackend('wasm');
console.log('reference person cells', people(ref, 22).length);
for (const rung of ['s1', 's2', 's3']) {
  const model = await loadGraphModel(fromDisk(`web/public/models/quick/${rung}/detector`));
  const run = async (size, data) => {
    const x = tf.tensor4d(data, [1, size, size, 3]);
    const y = await model.executeAsync(x);
    const result = { shape: y.shape, data: await y.data() };
    tf.dispose([x, y]);
    return result;
  };
  const { shape, data } = await run(352, input);
  let max = 0;
  let sum = 0;
  for (let i = 0; i < ref.length; i++) {
    const d = Math.abs(data[i] - ref[i]);
    max = Math.max(max, d);
    sum += d;
  }
  console.log(rung, 'input', JSON.stringify(model.inputs[0].shape), 'output', JSON.stringify(shape),
    'mean diff', (sum / ref.length).toFixed(5), 'max diff', max.toFixed(3),
    'person cells', people(data, 22).length);
  try {
    const small = await run(288, new Float32Array(288 * 288 * 3));
    console.log(rung, '288 input ->', JSON.stringify(small.shape));
  } catch (e) {
    console.log(rung, '288 input fails:', e.message.slice(0, 160));
  }
}
