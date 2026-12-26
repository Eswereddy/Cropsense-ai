import React, { useState } from "react";
import { geocode, myPosition, seasonWeather } from "../lib/weather.js";

export default function WeatherFill({ t, farm, setFarm }) {
  const [q, setQ] = useState("Kurnool");
  const [hits, setHits] = useState([]);
  const [state, setState] = useState({ kind: "idle", msg: "" });

  const apply = async (lat, lon, label) => {
    setState({ kind: "busy", msg: "" });
    try {
      const w = await seasonWeather(lat, lon, farm.sowing_month);
      setFarm((f) => ({ ...f, rainfall_mm: w.rainfall_mm, temperature_c: w.temperature_c, humidity_pct: w.humidity_pct }));
      setState({ kind: "ok", msg: `${t.wxDone}: ${label} (${w.window.start} → ${w.window.end})` });
      setHits([]);
    } catch (e) {
      setState({ kind: "err", msg: `${t.wxFail}: ${e.message}` });
    }
  };
  const search = async () => {
    setState({ kind: "busy", msg: "" });
    try {
      const r = await geocode(q);
      setHits(r);
      setState({ kind: r.length ? "idle" : "err", msg: r.length ? "" : `${t.wxFail}: ${q}?` });
    } catch (e) {
      setState({ kind: "err", msg: `${t.wxFail}: ${e.message}` });
    }
  };
  const gps = async () => {
    try { const p = await myPosition(); apply(p.lat, p.lon, "GPS"); }
    catch (e) { setState({ kind: "err", msg: `${t.wxFail}: ${e.message}` }); }
  };

  return (
    <div className="wx">
      <h3 style={{ margin: "0 0 6px" }}>☁️ {t.wxTitle}</h3>
      <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder={t.wxPlace} style={{ flex: "1 1 140px" }}
          onKeyDown={(e) => e.key === "Enter" && search()} />
        <button className="btn ghost small" onClick={search} disabled={state.kind === "busy"}>{t.wxSearch}</button>
        <button className="btn ghost small" onClick={gps} disabled={state.kind === "busy"}>{t.wxGps}</button>
      </div>
      {hits.length > 0 && (
        <div style={{ display: "flex", flexDirection: "column", gap: 4, marginTop: 6 }}>
          {hits.map((h) => (
            <button key={`${h.lat},${h.lon}`} className="btn ghost small" style={{ textAlign: "left" }} onClick={() => apply(h.lat, h.lon, h.name)}>
              {h.name}
            </button>
          ))}
        </div>
      )}
      {state.kind === "busy" && <div className="muted"><span className="spinner" /></div>}
      {state.msg && <div className={`banner ${state.kind === "ok" ? "info" : "warn"}`} style={{ marginTop: 6 }}>{state.msg}</div>}
      <div className="muted" style={{ marginTop: 4 }}>{t.wxPrivacy}</div>
    </div>
  );
}
