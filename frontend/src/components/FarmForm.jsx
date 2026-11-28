import React from "react";
import WeatherFill from "./WeatherFill.jsx";
import Mic from "./Mic.jsx";

const NUM = (v) => (v === "" || v === null || v === undefined ? null : Number(v));

/** Convert the string-valued form state to the API payload. */
export function toPayload(f) {
  return {
    crop: f.crop,
    soil_ph: NUM(f.soil_ph),
    nitrogen: NUM(f.nitrogen),
    phosphorus: NUM(f.phosphorus),
    potassium: NUM(f.potassium),
    rainfall_mm: NUM(f.rainfall_mm),
    temperature_c: NUM(f.temperature_c),
    humidity_pct: NUM(f.humidity_pct),
    irrigation: f.irrigation,
    area_acres: NUM(f.area_acres),
    sowing_month: NUM(f.sowing_month),
    prev_yield_1: NUM(f.prev_yield_1),
    prev_yield_2: NUM(f.prev_yield_2),
  };
}

export const EMPTY_FARM = {
  crop: "tomato", soil_ph: "", nitrogen: "", phosphorus: "", potassium: "", rainfall_mm: "",
  temperature_c: "", humidity_pct: "", irrigation: "rainfed", area_acres: "", sowing_month: "7",
  prev_yield_1: "", prev_yield_2: "",
};

export function farmComplete(f) {
  return ["soil_ph", "nitrogen", "phosphorus", "potassium", "rainfall_mm", "temperature_c", "humidity_pct", "area_acres"]
    .every((k) => f[k] !== "" && !Number.isNaN(Number(f[k])));
}

export default function FarmForm({ t, lang, meta, include, setInclude, farm, setFarm }) {
  const set = (k) => (e) => setFarm({ ...farm, [k]: e.target.value });
  const field = (k, label, props = {}) => (
    <label className="f" key={k}>
      {label}
      <span className="inwrap">
        <input type="number" inputMode="decimal" step="any" value={farm[k]} onChange={set(k)} {...props} />
        <Mic lang={lang} title={t.micTitle} onValue={(v) => setFarm((f) => ({ ...f, [k]: v }))} />
      </span>
    </label>
  );

  return (
    <div>
      <h2>{t.farmDetails}</h2>
      <label className="check">
        <input type="checkbox" checked={include} onChange={(e) => setInclude(e.target.checked)} />
        {t.includeFarm}
      </label>
      {include && (
        <>
          <WeatherFill t={t} farm={farm} setFarm={setFarm} />
          <div className="formgrid">
            <label className="f">
              {t.crop}
              <select value={farm.crop} onChange={set("crop")}>
                {(meta?.crops || []).map((c) => (
                  <option key={c.key} value={c.key}>
                    {lang === "te" ? c.te : c.key[0].toUpperCase() + c.key.slice(1)}
                  </option>
                ))}
              </select>
            </label>
            <label className="f">
              {t.irrigation}
              <select value={farm.irrigation} onChange={set("irrigation")}>
                {(meta?.irrigation || []).map((i) => (
                  <option key={i} value={i}>{t[i]}</option>
                ))}
              </select>
            </label>
            {field("soil_ph", t.soilPh, { min: 3.5, max: 10 })}
            {field("area_acres", t.area, { min: 0.01 })}
            {field("nitrogen", t.nitrogen, { min: 0 })}
            {field("phosphorus", t.phosphorus, { min: 0 })}
            {field("potassium", t.potassium, { min: 0 })}
            {field("rainfall_mm", t.rainfall, { min: 0 })}
            {field("temperature_c", t.temperature, { min: 0, max: 50 })}
            {field("humidity_pct", t.humidity, { min: 0, max: 100 })}
            <label className="f full">
              {t.sowingMonth}
              <select value={farm.sowing_month} onChange={set("sowing_month")}>
                {t.months.map((m, i) => (
                  <option key={i} value={i + 1}>{m}</option>
                ))}
              </select>
            </label>
            {field("prev_yield_1", t.prev1, { min: 0 })}
            {field("prev_yield_2", t.prev2, { min: 0 })}
          </div>
          <div style={{ marginTop: 10 }}>
            <button className="btn ghost small" onClick={() => meta?.sample_farm && setFarm(Object.fromEntries(
              Object.entries(meta.sample_farm).map(([k, v]) => [k, v === null ? "" : String(v)])))}>
              {t.sample}
            </button>
          </div>
        </>
      )}
    </div>
  );
}
