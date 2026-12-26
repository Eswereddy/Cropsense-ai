import React, { useState } from "react";
import { shrinkImage, tomatoPredict, tomatoWarning } from "../api.js";
import { DISTRICT_XY } from "../lib/districts.js";

const TXT = {
  en: {
    photo: "Tomato leaf check", pick: "Choose or take a tomato leaf photo", check: "Check leaf", busy: "Checking…",
    warn: "Early warning (next 7 days)", district: "District", forecast: "Show risks",
    causes: "Causes", effects: "Effects", spread: "How it spreads", prevention: "What to do", sources: "Sources", organism: "Organism",
    not_leaf: "This does not look like a leaf. Photograph one tomato leaf close up.",
    poor_photo: "Photo quality is too low. Retake in good light.",
    low_confidence: "Not sure enough to name it. Retake the photo or ask your agriculture officer. Closest guesses:",
    high: "High risk", watch: "Watch", low: "Low", days: "favourable days",
    nopredict: "Weather cannot forecast these, scout for them:",
    note: "Estimates only. The weather rules are simple screening checks and have not been field-tested. Confirm with your KVK / agriculture officer.",
  },
  te: {
    photo: "టమాటా ఆకు పరీక్ష", pick: "టమాటా ఆకు ఫోటో ఎంచుకోండి లేదా తీయండి", check: "ఆకు పరీక్షించు", busy: "పరిశీలిస్తున్నాం…",
    warn: "ముందస్తు హెచ్చరిక (వచ్చే 7 రోజులు)", district: "జిల్లా", forecast: "ప్రమాదాలు చూపు",
    causes: "కారణాలు", effects: "ప్రభావాలు", spread: "వ్యాప్తి", prevention: "ఏం చేయాలి", sources: "ఆధారాలు", organism: "కారక జీవి",
    not_leaf: "ఇది ఆకులా లేదు. ఒక టమాటా ఆకును దగ్గరగా ఫోటో తీయండి.",
    poor_photo: "ఫోటో నాణ్యత తక్కువ. మంచి వెలుతురులో మళ్లీ తీయండి.",
    low_confidence: "ఖచ్చితంగా చెప్పలేం. మళ్లీ ఫోటో తీయండి లేదా వ్యవసాయ అధికారిని అడగండి. దగ్గరి అంచనాలు:",
    high: "అధిక ప్రమాదం", watch: "గమనించండి", low: "తక్కువ", days: "అనుకూల రోజులు",
    nopredict: "వీటిని వాతావరణంతో ముందే చెప్పలేం, పొలంలో పరిశీలించండి:",
    note: "ఇవి అంచనాలు మాత్రమే. వాతావరణ నియమాలు పొలంలో పరీక్షించబడలేదు. KVK / వ్యవసాయ అధికారితో నిర్ధారించుకోండి.",
  },
};
const LEVEL_CLASS = { high: "bad", watch: "warn", low: "ok" };

function Details({ t, d }) {
  return (
    <div>
      <p className="muted">{t.organism}: {d.organism} · {d.type}</p>
      {["causes", "effects", "spread", "prevention"].map((k) => (
        <p key={k}><b>{t[k]}:</b> {d[k]}</p>
      ))}
      <p className="muted">{t.sources}: {d.sources.map((s, i) => <a key={s} href={s} target="_blank" rel="noreferrer" style={{ color: "var(--teal2)" }}>[{i + 1}] </a>)}</p>
    </div>
  );
}

async function fetchForecast([lat, lon]) {
  const q = new URLSearchParams({
    latitude: lat, longitude: lon, forecast_days: 7, timezone: "auto",
    daily: "temperature_2m_mean,relative_humidity_2m_mean,precipitation_sum",
  });
  const r = await fetch(`https://api.open-meteo.com/v1/forecast?${q}`);
  if (!r.ok) throw new Error("weather service unavailable");
  const d = (await r.json()).daily;
  return d.time.map((date, i) => ({
    date, temp_c: d.temperature_2m_mean[i], humidity_pct: d.relative_humidity_2m_mean[i], rain_mm: d.precipitation_sum[i] ?? 0,
  })).filter((x) => x.temp_c != null && x.humidity_pct != null);
}

export default function TomatoDoctor({ lang }) {
  const t = TXT[lang];
  const [file, setFile] = useState(null);
  const [district, setDistrict] = useState("Kurnool");
  const [res, setRes] = useState(null);
  const [warn, setWarn] = useState(null);
  const [busy, setBusy] = useState("");
  const [err, setErr] = useState(null);

  const run = async (kind, fn, set) => {
    setBusy(kind); setErr(null); set(null);
    try { set(await fn()); } catch (e) { setErr(e.message); } finally { setBusy(""); }
  };

  return (
    <div className="grid">
      <div className="card">
        <h2>🍅 {t.photo}</h2>
        <label className="f">{t.pick}
          <input type="file" accept="image/*" onChange={(e) => { setFile(e.target.files?.[0] || null); setRes(null); }} />
        </label>
        <button className="btn full" style={{ marginTop: 10 }} disabled={!file || !!busy}
          onClick={() => run("leaf", async () => tomatoPredict(await shrinkImage(file), lang), setRes)}>
          {busy === "leaf" ? t.busy : t.check}
        </button>
        {err && <div className="banner bad" style={{ marginTop: 10 }}>{err}</div>}
        {res && res.status !== "ok" && (
          <div className="banner warn" style={{ marginTop: 10 }}>
            {t[res.status]}
            {res.top_k.map((k) => <div key={k.key}>{k.name}: {(k.probability * 100).toFixed(0)}%</div>)}
          </div>
        )}
        {res?.disease && (
          <div style={{ marginTop: 12 }}>
            <h2>{res.disease.name} ({(res.confidence * 100).toFixed(0)}%)</h2>
            {res.gradcam_png_b64 && <div className="preview"><img src={`data:image/png;base64,${res.gradcam_png_b64}`} alt="Grad-CAM" /></div>}
            <Details t={t} d={res.disease} />
          </div>
        )}
      </div>
      <div className="card">
        <h2>{t.warn}</h2>
        <label className="f">{t.district}
          <select value={district} onChange={(e) => { setDistrict(e.target.value); setWarn(null); }}>
            {Object.keys(DISTRICT_XY).map((d) => <option key={d}>{d}</option>)}
          </select>
        </label>
        <button className="btn full" style={{ marginTop: 10 }} disabled={!!busy}
          onClick={() => run("warn", async () => tomatoWarning(await fetchForecast(DISTRICT_XY[district]), lang), setWarn)}>
          {busy === "warn" ? t.busy : t.forecast}
        </button>
        {warn && warn.risks.map((r) => (
          <details key={r.key} style={{ marginTop: 10 }}>
            <summary>
              <span className={`chip ${LEVEL_CLASS[r.level]}`}>{t[r.level]}</span> {r.name} · {r.favourable_days.length} {t.days}
            </summary>
            <Details t={t} d={r} />
          </details>
        ))}
        {warn && <p className="muted">{t.nopredict} {warn.not_weather_predictable.join(", ")}</p>}
        <p className="muted">{t.note}</p>
      </div>
    </div>
  );
}
