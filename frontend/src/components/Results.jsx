import React from "react";
import Feedback from "./Feedback.jsx";
import Revenue from "./Revenue.jsx";
import Guidance from "./Guidance.jsx";
import { getToken, reportOutbreak } from "../api.js";
import { canSpeak, hasVoice, speak, stopSpeaking } from "../lib/voice.js";

const pct = (x) => `${(x * 100).toFixed(0)}%`;
const num = (x, d = 1) => (x == null ? "–" : Number(x).toFixed(d));

function Ring({ value, size = 104, color = "#14b8a6" }) {
  const r = size / 2 - 9, c = 2 * Math.PI * r, off = c * (1 - Math.max(0, Math.min(1, value)));
  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} role="img" aria-label={`confidence ${pct(value)}`}>
      <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="rgba(255,255,255,.12)" strokeWidth="9" />
      <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke={color} strokeWidth="9" strokeLinecap="round"
        strokeDasharray={c} strokeDashoffset={off} transform={`rotate(-90 ${size / 2} ${size / 2})`} />
      <text x="50%" y="50%" textAnchor="middle" dominantBaseline="central" fill="currentColor" fontSize="22" fontWeight="700">
        {pct(value)}
      </text>
    </svg>
  );
}

function ShapChart({ items, t }) {
  if (!items?.length) return null;
  const rows = items.slice(0, 9);
  const max = Math.max(...rows.map((r) => Math.abs(r.shap_t_ha)), 1e-6);
  const W = 560, labelW = 190, mid = labelW + (W - labelW) / 2, half = (W - labelW) / 2 - 56, rowH = 30;
  return (
    <svg viewBox={`0 0 ${W} ${rows.length * rowH + 10}`} width="100%" role="img" aria-label="SHAP feature contributions">
      <line x1={mid} x2={mid} y1="0" y2={rows.length * rowH + 4} stroke="rgba(255,255,255,.25)" />
      {rows.map((r, i) => {
        const w = (Math.abs(r.shap_t_ha) / max) * half, pos = r.shap_t_ha >= 0, y = i * rowH + 4;
        return (
          <g key={r.feature}>
            <text x={labelW - 8} y={y + 12} textAnchor="end" fontSize="12" fill="#cfe6df">{r.label}</text>
            {r.value && <text x={labelW - 8} y={y + 25} textAnchor="end" fontSize="10" fill="#9bb5ad">{r.value}</text>}
            <rect x={pos ? mid : mid - w} y={y + 4} width={Math.max(w, 1.5)} height="16" rx="4" fill={pos ? "#10b981" : "#ef4444"} />
            <text x={pos ? mid + w + 6 : mid - w - 6} y={y + 17} textAnchor={pos ? "start" : "end"} fontSize="11" fill="#e8f3ef">
              {(pos ? "+" : "") + r.shap_t_ha.toFixed(2)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function ShareOutbreak({ t, rec }) {
  const [st, setSt] = React.useState({ done: false, err: "" });
  if (!rec.scan_id || !getToken()) return null;
  if (st.done) return <div className="banner info">{t.shared}</div>;
  return (
    <div>
      <button className="btn ghost small" onClick={async () => { try { await reportOutbreak(rec.scan_id); setSt({ done: true }); } catch (e) { setSt({ done: false, err: e.message === "Choose your district first" ? t.needDistrict : e.message }); } }}>🗺 {t.shareOutbreak}</button>
      {st.err && <div className="muted">{st.err}</div>}
    </div>
  );
}

export default function Results({ t, lang, rec, previewUrl, file, classes = [], meta }) {
  const te = lang === "te";
  const d = rec.disease, y = rec.yield, ex = rec.explanation || {};
  const modeText = { fused: t.modeFused, parallel: t.modeParallel, structured_only: t.modeStructured, disease_only: t.modeDisease }[rec.mode];

  const spoken = () => {
    const parts = [];
    if (d && !d.withheld) parts.push(`${te ? d.crop_label_te : d.crop_label}. ${te ? d.name_te : d.name}.`, te ? d.advice_te : d.advice);
    else if (d) parts.push(t.withheldBody);
    if (y) parts.push(te ? `ఎకరాకు సుమారు ${num(y.quintal_per_acre)} క్వింటాళ్ల దిగుబడి అంచనా.` : `Estimated yield about ${num(y.quintal_per_acre)} quintals per acre.`);
    parts.push(...(rec.notes || []).filter((n) => ["not_leaf", "poor_photo"].includes(n.code)).map((n) => (te ? n.te : n.en)));
    return parts.filter(Boolean).join(" ");
  };
  const listen = () => (hasVoice(lang) ? speak(spoken(), lang) : window.alert(t.noVoice));

  const download = () => {
    const slim = { ...rec, explanation: { ...ex, gradcam_png_b64: ex.gradcam_png_b64 ? "(omitted)" : null } };
    const url = URL.createObjectURL(new Blob([JSON.stringify(slim, null, 2)], { type: "application/json" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = `cropsense-${rec.id}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  return (
    <div className="stack">
      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
          <h2 style={{ margin: 0 }}>{t.result}</h2>
          <div className="no-print" style={{ display: "flex", gap: 8 }}>
            {canSpeak() && <button className="btn ghost small" onClick={listen}>{t.listen}</button>}
            {canSpeak() && <button className="btn ghost small" onClick={stopSpeaking}>{t.stop}</button>}
            <button className="btn ghost small" onClick={() => window.print()}>{t.print}</button>
            <button className="btn ghost small" onClick={download}>{t.download}</button>
          </div>
        </div>
        <div className="muted" style={{ marginTop: 6 }}>
          {modeText} · {rec.model_version} · {rec.latency_ms} ms · #{rec.id}
        </div>
      </div>

      {rec.notes?.length > 0 && (
        <div className="notes">
          {rec.notes.map((n) => (
            <div key={n.code} className={`banner ${["low_confidence", "bad_image", "crop_mismatch", "vision_smoke", "not_leaf", "poor_photo", "photo_warning", "experimental_crop"].includes(n.code) ? "warn" : "info"}`}>
              {te ? n.te : n.en}
            </div>
          ))}
        </div>
      )}

      {rec.quality?.issues?.length > 0 && (
        <div className="card">
          <h3>{t.qualityTips}</h3>
          <ul style={{ margin: 0, paddingLeft: 18 }}>{rec.quality.issues.map((i) => <li key={i.code}>{i.message}</li>)}</ul>
        </div>
      )}

      {d && (
        <div className="card">
          <h2>{t.disease}</h2>
          <div className="disease">
            <Ring value={d.confidence} color={d.withheld ? "#f59e0b" : "#14b8a6"} />
            <div>
              {d.withheld && <div className="muted" style={{ marginBottom: 4 }}>{t.mostLikely}</div>}
              <p className="dname">
                {te ? d.name_te : d.name}
                {d.withheld ? <span className="badge warn">{t.withheld}</span>
                  : d.healthy ? <span className="badge good">{t.healthy}</span>
                  : <span className="badge bad">{d.kind}</span>}
              </p>
              <div className="dsub">
                {te ? d.crop_label_te : d.crop_label} · {t.confidence}: <span className="mono">{pct(d.confidence)}</span>
                {d.raw_confidence != null && <> · {t.rawConfidence}: <span className="mono">{pct(d.raw_confidence)}</span></>}
                {d.threshold != null && <> · {t.thresholdLabel}: <span className="mono">{pct(d.threshold)}</span></>}
                {d.experimental && <span className="badge warn">{t.expBanner}</span>}
              </div>
            </div>
          </div>
          {d.withheld && <div className="banner warn" style={{ marginTop: 12 }}>{t.withheldBody}</div>}
          {!d.withheld && d.advice && (
            <div style={{ marginTop: 14 }}>
              <h3>{t.advice}</h3>
              <div className="pre">{te ? d.advice_te : d.advice}</div>
            </div>
          )}
          {d.top_k?.length > 1 && (
            <div style={{ marginTop: 14 }}>
              <h3>{t.alternatives}</h3>
              <div className="bars">
                {d.top_k.map((k) => (
                  <div key={k.key} className="bar">
                    <div>{te ? k.name_te : k.name}<div className="track"><div className="fill" style={{ width: pct(k.probability) }} /></div></div>
                    <div className="mono" style={{ textAlign: "right" }}>{pct(k.probability)}</div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {ex.gradcam_png_b64 && (
        <div className="card">
          <h2>{t.gradcam}</h2>
          <div className="cams">
            {previewUrl && <figure><img src={previewUrl} alt={t.original} /><figcaption>{t.original}</figcaption></figure>}
            <figure><img src={`data:image/png;base64,${ex.gradcam_png_b64}`} alt={t.heat} /><figcaption>{t.heat}</figcaption></figure>
          </div>
          <div className="legend" />
          <div className="muted" style={{ marginTop: 8 }}>{t.gradcamNote}</div>
        </div>
      )}

      {y && (
        <div className="card">
          <h2>{t.yieldTitle}</h2>
          <div className="yieldbig">
            <span className="n">{num(y.quintal_per_acre)}</span><span className="u">{t.perAcre}</span>
            <span className="u">≈ {num(y.t_ha, 2)} {t.perHa}</span>
          </div>
          <div className="kv">
            <div><b>{num(y.low_quintal_per_acre)} – {num(y.high_quintal_per_acre)}</b><span>{t.range} ({t.perAcre})</span></div>
            <div><b>{num(y.total_tonnes, 2)} t</b><span>{t.total} ({num(y.area_acres, 1)} ac)</span></div>
            <div><b>{y.model}</b><span>{y.used_disease_evidence ? t.usedDisease : t.notUsedDisease}</span></div>
          </div>
          <div className="muted" style={{ marginTop: 10 }}>{y.interval_note}</div>
        </div>
      )}

      {rec.severity?.percent != null && (
        <div className="card">
          <h2>{t.sevTitle}</h2>
          <div className="yieldbig"><span className="n">~{Math.round(rec.severity.percent)}%</span><span className="u">{t[rec.severity.band]}</span></div>
          {rec.severity.overlay_png_b64 && <img alt="" style={{ maxWidth: 200, borderRadius: 8 }} src={`data:image/png;base64,${rec.severity.overlay_png_b64}`} />}
          <div className="muted" style={{ marginTop: 6 }}>{t.sevNote}</div>
        </div>
      )}

      {rec.guidance?.length > 0 && <Guidance t={t} lang={lang} passages={rec.guidance} />}

      <ShareOutbreak key={`share-${rec.id}`} t={t} rec={rec} />

      {y && <Revenue t={t} y={y} meta={meta} />}

      {ex.shap?.length > 0 && (
        <div className="card">
          <h2>{t.shapTitle}</h2>
          <ShapChart items={ex.shap} t={t} />
          <div className="muted" style={{ marginTop: 6 }}>{t.shapNote}</div>
        </div>
      )}

      <div className="disc">{te ? rec.disclaimer_te : rec.disclaimer_en}</div>
      <Feedback key={`fb-${rec.id}`} t={t} lang={lang} rec={rec} file={file} classes={classes} />
    </div>
  );
}
