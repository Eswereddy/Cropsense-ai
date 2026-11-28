import React, { useEffect, useState } from "react";
import { getOutbreak } from "../api.js";
import { DISTRICT_XY } from "../lib/districts.js";

const W = 340, H = 300, LAT = [12.4, 19.3], LON = [76.6, 84.9];
const px = (lat, lon) => [((lon - LON[0]) / (LON[1] - LON[0])) * W, H - ((lat - LAT[0]) / (LAT[1] - LAT[0])) * H];

export default function Outbreak({ t, lang, meta }) {
  const [data, setData] = useState(null);
  const [sel, setSel] = useState(null);
  useEffect(() => { getOutbreak(30).then(setData).catch(() => setData({ districts: [] })); }, []);
  const name = (key) => {
    const c = (meta?.classes || []).find((x) => x.key === key);
    return c ? (lang === "te" ? c.name_te : c.name) : key;
  };
  if (!data) return <div className="card muted">…</div>;
  const max = Math.max(1, ...data.districts.map((d) => d.total));
  const active = data.districts.find((d) => d.district === sel);
  return (
    <div className="card">
      <h2>{t.mapTitle}</h2>
      <div className="muted">{t.mapHint}</div>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", maxWidth: 460, background: "rgba(255,255,255,.04)", borderRadius: 12, marginTop: 8 }} role="img" aria-label={t.mapTitle}>
        {Object.entries(DISTRICT_XY).map(([n, [lat, lon]]) => { const [x, y] = px(lat, lon); return <circle key={n} cx={x} cy={y} r="2.5" fill="rgba(255,255,255,.25)" />; })}
        {data.districts.map((d) => {
          const [x, y] = px(d.lat, d.lon);
          const hot = d.diseases.some((s) => s.rising);
          return <circle key={d.district} cx={x} cy={y} r={7 + 16 * Math.sqrt(d.total / max)} fill={hot ? "rgba(239,68,68,.55)" : "rgba(245,158,11,.5)"}
            stroke="#fff" strokeWidth="1" onClick={() => setSel(d.district)} style={{ cursor: "pointer" }} />;
        })}
      </svg>
      {!data.districts.length && <div className="muted" style={{ marginTop: 8 }}>{t.mapEmpty}</div>}
      <div style={{ marginTop: 10, display: "grid", gap: 6 }}>
        {data.districts.map((d) => (
          <div key={d.district} className="banner info" onClick={() => setSel(d.district)} style={{ cursor: "pointer", outline: sel === d.district ? "1px solid #fff" : "none" }}>
            <b>{d.district}</b> · {d.total} {t.reports}
            {(active?.district === d.district ? d.diseases : d.diseases.slice(0, 2)).map((s) => (
              <div key={s.disease_key} className="muted">{name(s.disease_key)}: {s.reports} ({s.last_7_days} {t.last7}){s.rising ? ` ↑ ${t.rising}` : ""}</div>
            ))}
          </div>
        ))}
      </div>
    </div>
  );
}
