import React, { useEffect, useState } from "react";
import { inr, revenue } from "../lib/revenue.js";

export default function Revenue({ t, y, meta }) {
  const msp = meta?.msp?.prices_rs_per_quintal || {};
  const key = `cs_price_${y.crop}`;
  const read = () => { try { return localStorage.getItem(key) || ""; } catch (_) { return ""; } };
  const mspPrice = msp[y.crop] ? String(msp[y.crop]) : "";
  const [price, setPrice] = useState(read() || mspPrice);
  useEffect(() => { setPrice(read() || mspPrice); }, [y.crop, mspPrice]);   // eslint-disable-line
  const onChange = (e) => { setPrice(e.target.value); try { localStorage.setItem(key, e.target.value); } catch (_) {} };
  const r = revenue(y, price);
  return (
    <div className="card">
      <h2>{t.revTitle}</h2>
      <label className="f">
        {t.revPrice}
        <input type="number" inputMode="decimal" min="0" value={price} onChange={onChange} />
      </label>
      {msp[y.crop] && <div className="muted" style={{ marginTop: 4 }}>{t.revMsp}</div>}
      {r ? (
        <>
          <div className="yieldbig"><span className="n">{inr(r.mid)}</span><span className="u">≈ {inr(r.perAcre)} {t.revPerAcre}</span></div>
          <div className="muted">{t.revRange}: {inr(r.low)} – {inr(r.high)}</div>
        </>
      ) : <div className="muted" style={{ marginTop: 8 }}>{t.revNoPrice}</div>}
      <div className="muted" style={{ marginTop: 8 }}>{t.revNote}</div>
    </div>
  );
}
