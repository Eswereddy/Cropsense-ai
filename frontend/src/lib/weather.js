// Weather auto-fill from Open-Meteo (free, no API key). Runs in the BROWSER: the place or GPS position goes to Open-Meteo only,
// never to the CropSense server. Gives the season-to-date totals/means the farm form asks for.
const GEO = "https://geocoding-api.open-meteo.com/v1/search";
const ARCHIVE = "https://archive-api.open-meteo.com/v1/archive";
const MAX_SEASON_DAYS = 150;
const ARCHIVE_LAG_DAYS = 5;          // ERA5 archive trails real time by a few days

const iso = (d) => d.toISOString().slice(0, 10);

export async function geocode(name) {
  const r = await fetch(`${GEO}?name=${encodeURIComponent(name)}&count=5&language=en&format=json`);
  if (!r.ok) throw new Error("place search failed");
  const j = await r.json();
  return (j.results || []).map((p) => ({
    name: [p.name, p.admin1, p.country].filter(Boolean).join(", "), lat: p.latitude, lon: p.longitude,
  }));
}

/** Season window: from the 1st of the sowing month (this year, or last year if that is in the future) to today-lag, max 150 days. */
export function seasonWindow(sowingMonth, now = new Date()) {
  const end = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate() - ARCHIVE_LAG_DAYS));
  let start = new Date(Date.UTC(end.getUTCFullYear(), Number(sowingMonth) - 1, 1));
  if (start > end) start = new Date(Date.UTC(end.getUTCFullYear() - 1, Number(sowingMonth) - 1, 1));
  const minStart = new Date(end.getTime() - (MAX_SEASON_DAYS - 1) * 86400000);
  if (start < minStart) start = minStart;
  return { start: iso(start), end: iso(end), days: Math.round((end - start) / 86400000) + 1 };
}

const mean = (a) => { const v = a.filter((x) => typeof x === "number" && !Number.isNaN(x)); return v.length ? v.reduce((s, x) => s + x, 0) / v.length : null; };
const sum = (a) => a.filter((x) => typeof x === "number" && !Number.isNaN(x)).reduce((s, x) => s + x, 0);

/** Pure: Open-Meteo archive JSON -> form values (strings, 1 decimal). */
export function aggregate(json) {
  const d = json?.daily || {}, h = json?.hourly || {};
  const rain = d.precipitation_sum ? sum(d.precipitation_sum) : null;
  const temp = mean(d.temperature_2m_mean || []);
  const hum = mean(h.relative_humidity_2m || []);
  if (rain === null || temp === null || hum === null) throw new Error("weather data incomplete");
  return { rainfall_mm: rain.toFixed(0), temperature_c: temp.toFixed(1), humidity_pct: hum.toFixed(0) };
}

export async function seasonWeather(lat, lon, sowingMonth) {
  const w = seasonWindow(sowingMonth);
  const q = new URLSearchParams({
    latitude: lat, longitude: lon, start_date: w.start, end_date: w.end,
    daily: "temperature_2m_mean,precipitation_sum", hourly: "relative_humidity_2m", timezone: "auto",
  });
  const r = await fetch(`${ARCHIVE}?${q}`);
  if (!r.ok) throw new Error("weather service unavailable");
  return { ...aggregate(await r.json()), window: w };
}

export function myPosition() {
  return new Promise((res, rej) => {
    if (!navigator.geolocation) return rej(new Error("no GPS"));
    navigator.geolocation.getCurrentPosition((p) => res({ lat: p.coords.latitude, lon: p.coords.longitude }),
      () => rej(new Error("location permission denied")), { timeout: 10000 });
  });
}
