import React, { useEffect, useState } from "react";
import { sendFeedback } from "../api.js";

export default function Feedback({ t, lang, rec, file, classes }) {
  const [verdict, setVerdict] = useState(null);
  const [label, setLabel] = useState("");
  const [consent, setConsent] = useState(false);
  const [state, setState] = useState("idle"); // idle | sending | done | error
  const [msg, setMsg] = useState("");
  useEffect(() => {
    setVerdict(null); setLabel(""); setConsent(false); setState("idle"); setMsg("");
  }, [rec?.id]);
  const te = lang === "te";
  if (!rec.disease && !(rec.leaf_check && rec.leaf_check.is_leaf === false)) return null;

  const send = async () => {
    setState("sending");
    try {
      const r = await sendFeedback({ rec, verdict, trueLabel: verdict === "wrong" ? label || undefined : undefined, consent, image: file, lang });
      setMsg(r.photo_stored ? t.fbThanksPhoto : t.fbThanks);
      setState("done");
    } catch (e) {
      setMsg(e.message);
      setState("error");
    }
  };

  if (state === "done") return <div className="card"><div className="banner info">{msg}</div></div>;
  return (
    <div className="card no-print">
      <h3>{t.fbTitle}</h3>
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
        {[["correct", t.fbYes], ["wrong", t.fbNo], ["unsure", t.fbUnsure]].map(([k, l]) => (
          <button key={k} className={`btn small ${verdict === k ? "" : "ghost"}`} onClick={() => setVerdict(k)}>{l}</button>
        ))}
      </div>
      {verdict === "wrong" && (
        <label style={{ display: "block", marginTop: 10 }}>
          <span className="muted">{t.fbWhich}</span>
          <select value={label} onChange={(e) => setLabel(e.target.value)} style={{ width: "100%", marginTop: 4 }}>
            <option value="">{t.fbPick}</option>
            <option value="other">{t.fbOther}</option>
            <option value="not_leaf">{t.fbNotLeaf}</option>
            {classes.map((c) => (
              <option key={c.key} value={c.key}>
                {(te ? c.crop_label_te : c.crop_label)} – {te ? c.name_te : c.name}
              </option>
            ))}
          </select>
        </label>
      )}
      {verdict && file && (
        <label style={{ display: "flex", gap: 8, marginTop: 10, alignItems: "flex-start" }}>
          <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} style={{ marginTop: 3 }} />
          <span className="muted">{t.fbConsent}</span>
        </label>
      )}
      {verdict && (
        <button className="btn small" style={{ marginTop: 10 }} disabled={state === "sending"} onClick={send}>
          {state === "sending" ? <span className="spinner" /> : t.fbSend}
        </button>
      )}
      {state === "error" && <div className="banner bad" style={{ marginTop: 8 }}>{msg}</div>}
    </div>
  );
}
