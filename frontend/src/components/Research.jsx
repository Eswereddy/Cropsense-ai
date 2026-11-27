import React, { useEffect, useState } from "react";
import { getModelCard, reliabilityUrl } from "../api.js";

const f = (x, d = 3) => (x == null ? "–" : Number(x).toFixed(d));

function Diagram() {
  const box = (x, y, w, h, label, fill = "rgba(255,255,255,.07)", stroke = "rgba(255,255,255,.25)") => (
    <g>
      <rect x={x} y={y} width={w} height={h} rx="10" fill={fill} stroke={stroke} />
      <text x={x + w / 2} y={y + h / 2} textAnchor="middle" dominantBaseline="central" fontSize="12" fill="#e8f3ef">
        {label.split("\n").map((l, i, a) => (
          <tspan key={i} x={x + w / 2} dy={i === 0 ? `${-(a.length - 1) * 0.6}em` : "1.2em"}>{l}</tspan>
        ))}
      </text>
    </g>
  );
  const arrow = (x1, y1, x2, y2) => <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="#14b8a6" strokeWidth="1.6" markerEnd="url(#a)" />;
  return (
    <svg viewBox="0 0 720 360" width="100%" role="img" aria-label="CropSense-XAI architecture">
      <defs>
        <marker id="a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill="#14b8a6" />
        </marker>
      </defs>
      {box(40, 10, 230, 44, "Leaf image", "rgba(245,158,11,.12)", "rgba(245,158,11,.5)")}
      {box(450, 10, 230, 44, "Soil · weather · crop · history", "rgba(245,158,11,.12)", "rgba(245,158,11,.5)")}
      {arrow(155, 54, 155, 76)}{arrow(565, 54, 565, 76)}
      {box(40, 76, 230, 40, "Resize · normalise · augment (train)")}
      {box(450, 76, 230, 40, "Clean · encode · scale (train-fit)")}
      {arrow(155, 116, 155, 138)}{arrow(565, 116, 565, 138)}
      {box(40, 138, 230, 40, "EfficientNet / MobileNet / ResNet")}
      {box(450, 138, 230, 40, "Linear · RF · GB · XGB · NN")}
      {arrow(155, 178, 155, 200)}{arrow(565, 178, 565, 200)}
      {box(40, 200, 230, 40, "Disease class + Grad-CAM")}
      {box(450, 200, 230, 40, "Yield (t/ha) + SHAP")}
      {arrow(155, 240, 280, 272)}{arrow(565, 240, 440, 272)}
      {box(250, 272, 220, 44, "Decision-level fusion\n+ temperature scaling", "rgba(5,150,105,.18)", "rgba(52,211,153,.6)")}
      {arrow(360, 316, 360, 338)}
      <text x="360" y="352" textAnchor="middle" fontSize="12" fill="#6ee7b7">Decision-support record D = (ĉ, p_M, ŷ, G, S)</text>
      <path d="M 275 158 Q 360 190 450 158" stroke="#f59e0b" strokeDasharray="4 3" fill="none" markerEnd="url(#a)" />
      <text x="360" y="186" textAnchor="middle" fontSize="10" fill="#fcd34d">p_M → yield regressor</text>
    </svg>
  );
}

function Table({ head, rows }) {
  return (
    <div style={{ overflowX: "auto" }}>
      <table className="t">
        <thead><tr>{head.map((h) => <th key={h}>{h}</th>)}</tr></thead>
        <tbody>{rows.map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j} className="mono">{c}</td>)}</tr>)}</tbody>
      </table>
    </div>
  );
}

export default function Research({ t }) {
  const [mc, setMc] = useState(null);
  useEffect(() => { getModelCard().then(setMc).catch(() => setMc({})); }, []);
  const ve = mc?.vision_eval, vx = mc?.vision_external, ya = mc?.yield_ablation, ee = mc?.explanation_eval;
  const none = mc && !ve && !vx && !ya && !ee;

  return (
    <div className="stack">
      <div className="card">
        <h2>Architecture</h2>
        <Diagram />
        <p className="muted">
          Two independent branches meet only at the fusion layer, so a missing image or missing farm record degrades gracefully.
          Disease probabilities are calibrated with temperature scaling, <code>p_M = softmax(l / τ)</code>, and attached to the
          structured input of the yield regressor: <code>ŷ = M_r(X, p_M)</code>.
        </p>
      </div>

      <div className="card">
        <h2>Evaluation protocol</h2>
        <Table
          head={["Setting", "Inputs", "Isolates", "Metrics"]}
          rows={[
            ["Image-only", "Leaf image", "Vision baseline", "Acc, P, R, F1, ECE"],
            ["Structured-only", "Soil, weather, crop", "Yield baseline", "MAE, RMSE, R²"],
            ["Decision-level fusion", "Image + structured; p_M", "Gain from disease evidence", "MAE, RMSE, R², ECE"],
            ["Fusion, no calibration", "Raw softmax", "Value of temperature scaling", "ECE, reliability"],
            ["Explanation layer", "Trained models", "Faithfulness, stability", "Deletion/insertion, stability"],
          ]}
        />
        <p className="muted">Farm-disjoint 70/15/15 splits, test set untouched until final evaluation, mean ± std over seeds, McNemar and paired Wilcoxon tests, external field validation.</p>
      </div>

      <div className="card">
        <h2>Results</h2>
        {mc === null && <div className="muted">…</div>}
        {none && <div className="banner info">{t.resultsPending}</div>}

        {ve && (
          <>
            <h3>Vision (lab test split) {ve.checkpoint_smoke && <span className="chip warn">{t.smoke}</span>}</h3>
            <Table head={["n", "Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)", "ECE raw", "ECE calibrated"]}
              rows={[[ve.n, f(ve.accuracy), f(ve.precision_macro), f(ve.recall_macro), f(ve.f1_macro), f(ve.ece_uncalibrated), f(ve.ece_calibrated)]]} />
            {ve.data_note && <p className="muted">{ve.data_note}</p>}
            <img src={reliabilityUrl} alt="reliability diagram" style={{ maxWidth: 300, marginTop: 12, borderRadius: 10 }}
              onError={(e) => (e.currentTarget.style.display = "none")} />
            {vx && (
              <>
                <h3 style={{ marginTop: 16 }}>External field images</h3>
                <Table head={["n", "Accuracy", "F1 (macro)", "ECE calibrated", "Drop vs lab"]}
                  rows={[[vx.n, f(vx.accuracy), f(vx.f1_macro), f(vx.ece_calibrated), f(vx.accuracy_drop_vs_lab)]]} />
              </>
            )}
          </>
        )}

        {ya && (
          <>
            <h3 style={{ marginTop: 16 }}>Yield ablation ({ya.model}, {ya.seeds} seeds, {ya.split} split) {ya.synthetic_data && <span className="chip warn">{t.synthetic}</span>}</h3>
            <Table head={["Setting", "MAE (index)", "RMSE (index)", "R² (index)", "MAE t/ha", "R² t/ha"]}
              rows={Object.entries(ya.settings).map(([k, v]) => [k,
                `${f(v.mae_index.mean)} ± ${f(v.mae_index.std, 4)}`, `${f(v.rmse_index.mean)} ± ${f(v.rmse_index.std, 4)}`,
                `${f(v.r2_index.mean)} ± ${f(v.r2_index.std, 3)}`, f(v.mae_t_ha.mean, 2), f(v.r2_t_ha.mean)])} />
            <p className="muted">
              Wilcoxon p (fusion vs structured): {ya.tests?.fusion_vs_structured?.p_value?.toExponential(2)} · (fusion vs uncalibrated): {ya.tests?.fusion_vs_uncalibrated?.p_value?.toFixed(3)}
              {ya.note ? ` — ${ya.note}` : ""}
            </p>
          </>
        )}

        {ee && (
          <>
            <h3 style={{ marginTop: 16 }}>Explanations</h3>
            <Table head={["Grad-CAM deletion AUC ↓", "Grad-CAM insertion AUC ↑", "SHAP rank stability (ρ)", "SHAP agronomic sign agreement"]}
              rows={[[f(ee.gradcam?.deletion_auc_mean), f(ee.gradcam?.insertion_auc_mean), f(ee.shap?.rank_stability_spearman_mean), f(ee.shap?.agronomic_sign_agreement)]]} />
          </>
        )}
      </div>
    </div>
  );
}
