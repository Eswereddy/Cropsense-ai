let BASE = import.meta.env.VITE_API_URL || "";
// Render's fromService "host" is a bare hostname: add the scheme.
if (BASE && !/^https?:\/\//.test(BASE)) BASE = `https://${BASE}`;
BASE = BASE.replace(/\/$/, "");

async function json(res) {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch (_) {}
    const err = new Error(detail || `HTTP ${res.status}`);
    err.status = res.status;
    throw err;
  }
  return res.json();
}

export const getMeta = () =>
  fetch(`${BASE}/api/meta`).then(json).then((m) => {
    try { localStorage.setItem("cs_meta", JSON.stringify(m)); } catch (_) {}
    return m;
  }).catch((e) => {
    try { const c = localStorage.getItem("cs_meta"); if (c) return JSON.parse(c); } catch (_) {}   // offline: last known crops/classes
    throw e;
  });
export const getModelCard = () => fetch(`${BASE}/api/model-card`).then(json);
export const reliabilityUrl = `${BASE}/api/report-figure/reliability`;

const tok = () => { try { return localStorage.getItem("cs_token") || ""; } catch (_) { return ""; } };
export const getToken = tok;
export const setToken = (v) => { try { v ? localStorage.setItem("cs_token", v) : localStorage.removeItem("cs_token"); } catch (_) {} };
const authH = () => (tok() ? { Authorization: `Bearer ${tok()}` } : {});
const jpost = (path, body, method = "POST") =>
  fetch(`${BASE}${path}`, { method, headers: { "Content-Type": "application/json", ...authH() }, body: JSON.stringify(body) }).then(json);
export const register = (b) => jpost("/api/auth/register", b);
export const login = (b) => jpost("/api/auth/login", b);
export const getMe = () => fetch(`${BASE}/api/me`, { headers: authH() }).then(json);
export const setDistrict = (district) => jpost("/api/me/district", { district }, "PUT");
export const deleteMe = () => fetch(`${BASE}/api/me`, { method: "DELETE", headers: authH() }).then(json);
export const getScans = () => fetch(`${BASE}/api/scans`, { headers: authH() }).then(json);
export const deleteScan = (id) => fetch(`${BASE}/api/scans/${id}`, { method: "DELETE", headers: authH() }).then(json);
export const reportOutbreak = (scan_id) => jpost("/api/outbreak/report", { scan_id });
export const getOutbreak = (days = 30) => fetch(`${BASE}/api/outbreak?days=${days}`).then(json);
export const askGuidance = (q, lang) => fetch(`${BASE}/api/guidance/ask?q=${encodeURIComponent(q)}&lang=${lang}`).then(json);

export function predict({ image, farm, lang }) {
  const fd = new FormData();
  if (tok()) fd.append("save_history", "true");
  if (image) fd.append("image", image, image.name || "leaf.jpg");
  if (farm) fd.append("farm", JSON.stringify(farm));
  fd.append("lang", lang);
  fd.append("explain", "true");
  return fetch(`${BASE}/api/predict`, { method: "POST", body: fd, headers: authH() }).then(json);
}

/** Downscale big phone photos before upload (rural networks, paper Sec. V-C). */
export function shrinkImage(file, maxSide = 1024, quality = 0.9) {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      const s = Math.min(1, maxSide / Math.max(img.width, img.height));
      if (s >= 1 && file.size < 1.5 * 1024 * 1024) {
        URL.revokeObjectURL(url);
        return resolve(file);
      }
      const c = document.createElement("canvas");
      c.width = Math.round(img.width * s);
      c.height = Math.round(img.height * s);
      c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
      c.toBlob(
        (b) => {
          URL.revokeObjectURL(url);
          resolve(b ? new File([b], "leaf.jpg", { type: "image/jpeg" }) : file);
        },
        "image/jpeg",
        quality
      );
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      resolve(file);
    };
    img.src = url;
  });
}

export function sendFeedback({ rec, verdict, trueLabel, consent, image, lang }) {
  const fd = new FormData();
  fd.append("record_id", rec.id);
  fd.append("verdict", verdict);
  if (trueLabel) fd.append("true_label", trueLabel);
  if (rec.disease) {
    fd.append("predicted", rec.disease.key);
    fd.append("confidence", String(rec.disease.confidence));
    fd.append("withheld", String(!!rec.disease.withheld));
  }
  fd.append("lang", lang);
  fd.append("consent", consent ? "true" : "false");
  if (consent && image) fd.append("image", image, image.name || "leaf.jpg");
  return fetch(`${BASE}/api/feedback`, { method: "POST", body: fd }).then(json);
}

// Tomato specialist (15 classes + weather early warning)
export function tomatoPredict(image, lang) {
  const fd = new FormData();
  fd.append("image", image, image.name || "leaf.jpg");
  fd.append("lang", lang);
  return fetch(`${BASE}/api/tomato/predict`, { method: "POST", body: fd }).then(json);
}
export const tomatoWarning = (days, lang) => jpost("/api/tomato/early-warning", { days, lang });
