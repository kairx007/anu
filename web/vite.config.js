import { createHash } from 'node:crypto';
import { readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { defineConfig } from 'vite';

const walk = (dir) => readdirSync(dir).flatMap((name) => {
  const path = join(dir, name);
  return statSync(path).isDirectory() ? walk(path) : [path];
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

export default defineConfig({ plugins: [versionServiceWorker()] });
