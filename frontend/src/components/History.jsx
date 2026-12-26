import React, { useEffect, useState } from "react";

export default function History({ t, lang, onClear }) {
  const [rows, setRows] = useState(null);
  useEffect(() => {
    try {
      const parsed = JSON.parse(localStorage.getItem("cs_history") || "[]");
      setRows(Array.isArray(parsed) ? parsed : []);
    } catch (_) {
      setRows([]);
    }
  }, []);
  if (rows === null) return <div className="card muted">…</div>;
  if (!rows.length) return <div className="card muted">{t.historyEmpty}</div>;
  return (
    <div className="card" style={{ overflowX: "auto" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
        <h3 style={{ margin: 0 }}>{t.localHistoryTitle}</h3>
        {onClear && <button className="btn ghost small" onClick={onClear}>{t.clearHistory}</button>}
      </div>
      <table className="t">
        <thead>
          <tr><th>{t.time}</th><th>{t.mode}</th><th>{t.disease_}</th><th>{t.yield_}</th></tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.id}>
              <td className="mono">{r.created_at?.replace("T", " ").slice(0, 16)}</td>
              <td>{r.mode}</td>
              <td>
                {r.disease
                  ? `${lang === "te" ? r.disease.name_te : r.disease.name} (${(r.disease.confidence * 100).toFixed(0)}%)${r.disease.withheld ? " ⚠" : ""}`
                  : "–"}
              </td>
              <td className="mono">{r.yield ? `${r.yield.quintal_per_acre.toFixed(1)} q/ac` : "–"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
