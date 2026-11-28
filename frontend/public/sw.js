// Minimal offline support: the app shell works without internet. Analysis (/api) always needs the network and is never cached here.
const CACHE = "cropsense-shell-v1";
const SHELL = ["/", "/manifest.webmanifest", "/icon-192.png", "/icon-512.png"];

self.addEventListener("install", (e) => {
  // precache the shell plus the hashed JS/CSS referenced by index.html, so the app opens with no network
  e.waitUntil((async () => {
    const c = await caches.open(CACHE);
    const html = await (await fetch("/", { cache: "no-store" })).text();
    const assets = [...html.matchAll(/(?:src|href)="(\/assets\/[^"]+)"/g)].map((m) => m[1]);
    await c.addAll([...SHELL, ...assets]);
    await self.skipWaiting();
  })());
});
self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== CACHE).map((k) => caches.delete(k)))).then(() => self.clients.claim()));
});
self.addEventListener("fetch", (e) => {
  const req = e.request, url = new URL(req.url);
  if (req.method !== "GET" || url.origin !== self.location.origin) return;       // API and Open-Meteo are cross-origin: untouched
  if (req.mode === "navigate") {                                                  // network first so new deploys show up
    e.respondWith(fetch(req).then((r) => { caches.open(CACHE).then((c) => c.put("/", r.clone())); return r; })
      .catch(() => caches.match("/", { ignoreVary: true })));
    return;
  }
  e.respondWith(caches.match(req, { ignoreVary: true }).then((hit) => hit || fetch(req).then((r) => {   // hashed assets: cache on first use
    if (r.ok) caches.open(CACHE).then((c) => c.put(req, r.clone()));
    return r;
  })));
});
