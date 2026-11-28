import React, { useState } from "react";
import { askGuidance } from "../api.js";

const Passage = ({ p, t }) => (
  <div style={{ marginTop: 8 }}>
    <b>{p.title}</b>
    <div style={{ whiteSpace: "pre-wrap" }}>{p.text}</div>
    <div className="muted">{t.srcs}: {p.sources.map((s, i) => <span key={s.url}>{i ? " · " : ""}<a href={s.url} target="_blank" rel="noreferrer">{s.title}</a></span>)}</div>
  </div>
);

export default function Guidance({ t, lang, passages }) {
  const [q, setQ] = useState("");
  const [res, setRes] = useState(null);
  const ask = async () => { if (q.trim()) { try { setRes((await askGuidance(q, lang)).results); } catch (_) { setRes([]); } } };
  return (
    <div className="card">
      <h2>{t.guideTitle}</h2>
      <div className="muted">{t.guideNote}</div>
      {(passages || []).map((p) => <Passage key={p.id} p={p} t={t} />)}
      <div style={{ display: "flex", gap: 6, marginTop: 12 }}>
        <input style={{ flex: 1 }} value={q} placeholder={t.guideAsk} onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => e.key === "Enter" && ask()} />
        <button className="btn ghost small" onClick={ask}>{t.guideAskBtn}</button>
      </div>
      {res && (res.length ? res.map((p) => <Passage key={p.id} p={p} t={t} />) : <div className="muted" style={{ marginTop: 6 }}>{t.guideNone}</div>)}
    </div>
  );
}
