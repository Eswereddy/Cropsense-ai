import React, { useEffect, useState } from "react";
import { deleteMe, deleteScan, getMe, getScans, getToken, login, register, setDistrict, setToken } from "../api.js";

export default function Account({ t, lang, meta, onAuth, onSignOut }) {
  const [me, setMe] = useState(null);
  const [scans, setScans] = useState([]);
  const [f, setF] = useState({ username: "", password: "", district: "" });
  const [err, setErr] = useState("");
  const districts = meta?.districts || [];

  const load = async () => {
    if (!getToken()) { setMe(null); setScans([]); return; }
    try { setMe(await getMe()); setScans(await getScans()); setErr(""); }
    catch (e) {
      if (e?.status === 401) { setToken(""); setMe(null); setScans([]); }
      else { setErr(e?.message || "Failed to load account"); }
    }
  };
  useEffect(() => { load(); }, []);                     // eslint-disable-line
  const auth = (fn) => async () => {
    setErr("");
    try { const r = await fn({ username: f.username, password: f.password, district: f.district || undefined }); setToken(r.token); onAuth?.(); await load(); }
    catch (e) { setErr(e.message); }
  };
  const out = () => { setToken(""); setMe(null); setScans([]); onAuth?.(); onSignOut?.(); };

  if (!me) {
    return (
      <div className="card">
        <h3>{t.acctTitle}</h3>
        <div className="muted">{t.acctHint}</div>
        <div style={{ display: "grid", gap: 8, marginTop: 8 }}>
          <input placeholder={t.username} value={f.username} autoCapitalize="none" onChange={(e) => setF({ ...f, username: e.target.value })} />
          <input type="password" placeholder={t.password} value={f.password} onChange={(e) => setF({ ...f, password: e.target.value })} />
          <select value={f.district} onChange={(e) => setF({ ...f, district: e.target.value })}>
            <option value="">{t.chooseDistrict}</option>
            {districts.map((d) => <option key={d}>{d}</option>)}
          </select>
          <div style={{ display: "flex", gap: 8 }}>
            <button className="btn small" onClick={auth(login)}>{t.signIn}</button>
            <button className="btn ghost small" onClick={auth(register)}>{t.signUp}</button>
          </div>
          {err && <div className="banner bad">{err}</div>}
        </div>
      </div>
    );
  }
  return (
    <>
      <div className="card">
        <h3>👤 {me.username}</h3>
        <label className="f">{t.myDistrict}
          <select value={me.district || ""} onChange={async (e) => {
            const val = e.target.value;
            if (!val) return;
            setErr("");
            try { await setDistrict(val); await load(); } catch (ex) { setErr(ex.message); }
          }}>
            <option value="">{t.chooseDistrict}</option>
            {districts.map((d) => <option key={d}>{d}</option>)}
          </select>
        </label>
        {err && <div className="banner bad" style={{ marginTop: 8 }}>{err}</div>}
        <div style={{ display: "flex", gap: 8, marginTop: 8, flexWrap: "wrap" }}>
          <button className="btn ghost small" onClick={out}>{t.signOut}</button>
          <button className="btn ghost small" onClick={async () => { if (window.confirm(t.delConfirm)) { await deleteMe(); out(); } }}>{t.deleteAcct}</button>
        </div>
      </div>
      <div className="card" style={{ overflowX: "auto" }}>
        <h3>{t.myScans}</h3>
        {!scans.length ? <div className="muted">{t.noScans}</div> : (
          <table className="t"><tbody>
            {scans.map((s) => (
              <tr key={s.id}>
                <td className="mono">{(s.created_at || "").replace("T", " ").slice(0, 16)}</td>
                <td>{s.crop || "–"}</td>
                <td>{s.disease_key ? `${lang === "te" ? s.disease_name_te : s.disease_name} (${Math.round((s.confidence || 0) * 100)}%)${s.withheld ? " ⚠" : ""}` : "–"}</td>
                <td>{s.severity_pct != null ? `${Math.round(s.severity_pct)}%` : ""}</td>
                <td className="mono">{s.yield_t_ha != null ? `${Number(s.yield_t_ha).toFixed(2)} t/ha` : "–"}</td>
                <td><button className="btn ghost small" onClick={async () => { await deleteScan(s.id); load(); }}>{t.deleteScan}</button></td>
              </tr>
            ))}
          </tbody></table>
        )}
      </div>
    </>
  );
}
