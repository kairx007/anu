// Offline copy. The build stamps the version below, so a new build gets a new cache.
const CACHE = 'anu-__VERSION__';

self.addEventListener('install', () => self.skipWaiting());

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    for (const key of await caches.keys()) if (key !== CACHE) await caches.delete(key);
    await self.clients.claim();
  })());
});

// The page sends what it has loaded, so only the mode in use is saved.
self.addEventListener('message', (event) => {
  event.waitUntil(caches.open(CACHE).then((cache) => cache.addAll([...new Set(event.data.urls)])));
});

self.addEventListener('fetch', (event) => {
  const { request } = event;
  if (request.method !== 'GET' || new URL(request.url).origin !== location.origin) return;
  event.respondWith((async () => {
    const cache = await caches.open(CACHE);
    // ignoreVary: the same static file is asked for with and without an Origin header.
    const match = (key) => cache.match(key, { ignoreVary: true });
    const save = (response) => {
      if (response.ok) event.waitUntil(cache.put(request, response.clone()));
      return response;
    };
    // The page itself comes from the network when possible, everything else from the cache.
    if (request.mode === 'navigate') {
      return fetch(request).then(save).catch(async () => (await match('/')) ?? Response.error());
    }
    return (await match(request)) ?? save(await fetch(request));
  })());
});
