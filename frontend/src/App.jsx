import React, { useEffect, useMemo, useState } from "react";
import { STR } from "./i18n.js";
import { getMeta, predict, shrinkImage } from "./api.js";
import ImageInput from "./components/ImageInput.jsx";
import FarmForm, { EMPTY_FARM, farmComplete, toPayload } from "./components/FarmForm.jsx";
import Results from "./components/Results.jsx";
import History from "./components/History.jsx";
import Account from "./components/Account.jsx";
import Outbreak from "./components/Outbreak.jsx";
import Research from "./components/Research.jsx";
import TomatoDoctor from "./components/TomatoDoctor.jsx";

export default function App() {
  const [lang, setLang] = useState(() => localStorage.getItem("cs_lang") || "en");
  const [tab, setTab] = useState("diagnose");
  const [meta, setMeta] = useState(null);
  const [metaErr, setMetaErr] = useState(null);
  const [waking, setWaking] = useState(false);
  const [file, setFile] = useState(null);
  const [include, setInclude] = useState(true);
  const [farm, setFarm] = useState(EMPTY_FARM);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState(null);
  const [rec, setRec] = useState(null);
  const [shownFile, setShownFile] = useState(null);
  const [histVer, setHistVer] = useState(0);
  const [online, setOnline] = useState(typeof navigator === "undefined" ? true : navigator.onLine);
  const [installEv, setInstallEv] = useState(null);
  const t = STR[lang];

  useEffect(() => {
    const on = () => setOnline(true), off = () => setOnline(false);
    const bip = (e) => { e.preventDefault(); setInstallEv(e); };
    window.addEventListener("online", on); window.addEventListener("offline", off); window.addEventListener("beforeinstallprompt", bip);
    try { const last = localStorage.getItem("cs_last_rec"); if (last) setRec(JSON.parse(last)); } catch (_) {}
    return () => { window.removeEventListener("online", on); window.removeEventListener("offline", off); window.removeEventListener("beforeinstallprompt", bip); };
  }, []);

  useEffect(() => { localStorage.setItem("cs_lang", lang); document.documentElement.lang = lang; }, [lang]);
  useEffect(() => {
    const timer = setTimeout(() => setWaking(true), 3500);   // free-tier cold start
    const load = (n) => getMeta().then((m) => { setMeta(m); setWaking(false); })
      .catch((e) => (n < 6 ? setTimeout(() => load(n + 1), 5000) : (setWaking(false), setMetaErr(e.message))));
    load(0);
    return () => clearTimeout(timer);
  }, []);

  const previewUrl = useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);
  useEffect(() => () => previewUrl && URL.revokeObjectURL(previewUrl), [previewUrl]);
  const shownPreview = useMemo(() => (shownFile ? URL.createObjectURL(shownFile) : null), [shownFile]);
  useEffect(() => () => shownPreview && URL.revokeObjectURL(shownPreview), [shownPreview]);

  const farmOK = include && farmComplete(farm);
  const canRun = online && !busy && (file || farmOK);

  async function run() {
    setBusy(true); setErr(null);
    try {
      const uploaded = file;
      const img = uploaded ? await shrinkImage(uploaded) : null;
      const out = await predict({ image: img, farm: farmOK ? toPayload(farm) : null, lang });
      setRec(out);
      try {   // keep the last result + local session history (without the heat-map image) so it is readable offline and private to this browser
        const slim = { ...out, explanation: { ...out.explanation, gradcam_png_b64: null } };
        localStorage.setItem("cs_last_rec", JSON.stringify(slim));
        const entry = {
          id: out.id, created_at: out.created_at, mode: out.mode,
          disease: out.disease ? { name: out.disease.name, name_te: out.disease.name_te, confidence: out.disease.confidence, withheld: out.disease.withheld } : null,
          yield: out.yield ? { quintal_per_acre: out.yield.quintal_per_acre } : null,
        };
        const rawPrev = JSON.parse(localStorage.getItem("cs_history") || "[]");
        const prev = Array.isArray(rawPrev) ? rawPrev : [];
        localStorage.setItem("cs_history", JSON.stringify([entry, ...prev].slice(0, 20)));
        setHistVer((v) => v + 1);
      } catch (_) {}
      setShownFile(uploaded);
    } catch (e) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  }

  const clearLocalHistory = () => {
    try { localStorage.removeItem("cs_history"); localStorage.removeItem("cs_last_rec"); } catch (_) {}
    setRec(null); setShownFile(null); setHistVer((v) => v + 1);
  };

  const st = meta?.status;
  const chip = (ok, yes, no, extra) => (
    <span className={`chip ${ok ? (extra ? "warn" : "ok") : "bad"}`}>{ok ? yes : no}{extra ? ` · ${extra}` : ""}</span>
  );

  return (
    <div className="wrap">
      <header className="top">
        <div className="brand">
          <div className="logo">🌾</div>
          <div>
            <h1>{t.appName}</h1>
            <p>{t.tagline}</p>
          </div>
        </div>
        <div className="actions">
          {st && chip(st.vision.loaded, t.visionOK, t.visionNo, st.vision.smoke_test_checkpoint ? t.smoke : null)}
          {st && chip(st.yield.loaded, t.yieldOK, t.yieldNo, st.yield.synthetic_training_data ? t.synthetic : null)}
          <div className="seg" role="tablist">
            {["diagnose", "tomato", "history", "map", "research"].map((k) => (
              <button key={k} className={tab === k ? "on" : ""} onClick={() => setTab(k)}>
                {t[`tab${k[0].toUpperCase() + k.slice(1)}`]}
              </button>
            ))}
          </div>
          <div className="seg">
            <button className={lang === "en" ? "on" : ""} onClick={() => setLang("en")}>EN</button>
            <button className={lang === "te" ? "on" : ""} onClick={() => setLang("te")}>తె</button>
          </div>
        </div>
      </header>

      {!online && <div className="banner warn" style={{ marginBottom: 12 }}>{t.offline}</div>}
      {installEv && (
        <div style={{ marginBottom: 12 }}>
          <button className="btn small" onClick={() => { installEv.prompt(); setInstallEv(null); }}>⬇ {t.installApp}</button>
        </div>
      )}
      {waking && !meta && <div className="banner info" style={{ marginBottom: 12 }}><span className="spinner" />{t.waking}</div>}
      {metaErr && <div className="banner bad" style={{ marginBottom: 12 }}>{t.errorPrefix}: {metaErr}</div>}

      {tab === "diagnose" && (
        <div className="grid">
          <div className="stack no-print">
            <div className="card"><ImageInput t={t} file={file} previewUrl={previewUrl} onChange={setFile} /></div>
            <div className="card">
              <FarmForm t={t} lang={lang} meta={meta} include={include} setInclude={setInclude} farm={farm} setFarm={setFarm} />
            </div>
            <button className="btn full" disabled={!canRun} onClick={run}>
              {busy ? <><span className="spinner" />{t.analysing}</> : t.analyse}
            </button>
            {!file && !farmOK && <div className="muted">{t.needInput}</div>}
            {err && <div className="banner bad">{t.errorPrefix}: {err}</div>}
            <div className="muted">{t.privacy}</div>
          </div>
          <div>
            {rec ? <Results t={t} lang={lang} rec={rec} previewUrl={shownPreview} file={shownFile} classes={meta?.classes || []} meta={meta} />
              : <div className="card muted">{t.needInput}</div>}
          </div>
        </div>
      )}
      {tab === "history" && (
        <>
          <Account t={t} lang={lang} meta={meta} onSignOut={clearLocalHistory} />
          <History key={histVer} t={t} lang={lang} onClear={clearLocalHistory} />
        </>
      )}
      {tab === "map" && <Outbreak t={t} lang={lang} meta={meta} />}
      {tab === "research" && <Research t={t} />}
      {tab === "tomato" && <TomatoDoctor lang={lang} />}
    </div>
  );
}
