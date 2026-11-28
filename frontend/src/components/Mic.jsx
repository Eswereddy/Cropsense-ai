import React, { useState } from "react";
import { canListen, listenNumber } from "../lib/voice.js";

export default function Mic({ lang, title, onValue }) {
  const [on, setOn] = useState(false);
  const [err, setErr] = useState("");
  if (!canListen()) return null;
  const go = async () => {
    setOn(true); setErr("");
    try { const r = await listenNumber(lang); onValue(String(r.value)); }
    catch (e) { setErr(e.message); }
    finally { setOn(false); }
  };
  return (
    <>
      <button type="button" className={`mic ${on ? "on" : ""}`} onClick={go} aria-label={title} title={title}>🎤</button>
      {err && <span className="muted" style={{ fontSize: 11 }}>{err}</span>}
    </>
  );
}
