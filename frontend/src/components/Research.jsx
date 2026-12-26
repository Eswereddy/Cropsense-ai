import React, { useEffect, useState } from "react";
import { getModelCard, reliabilityUrl } from "../api.js";

const f = (x, d = 3) => (x == null || Number.isNaN(Number(x)) ? "–" : Number(x).toFixed(d));
const p = (x, d = 1) => (x == null || Number.isNaN(Number(x)) ? "–" : `${(Number(x) * 100).toFixed(d)}%`);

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
  const vt = mc?.vision_training;
  const ve = mc?.vision_eval;
  const vx = mc?.vision_external;
  const fe = mc?.field_eval;
  const lg = mc?.leaf_gate;
  const pq = mc?.photo_quality;
  const sp = mc?.severity_proxy_eval;
  const ya = mc?.yield_ablation;
  const ee = mc?.explanation_eval;
  const none = mc && !vt && !ve && !vx && !fe && !lg && !pq && !sp && !ya && !ee;

  const fieldSources = fe ? [
    ["pv", "PlantVillage (laboratory test split)", fe.pv],
    ["pd", "PlantDoc official test (external field photos)", fe.pd],
    ["cotton", "Cotton (experimental, tiny slice)", fe.cotton],
    ["rice", "Rice (experimental, tiny slice)", fe.rice],
  ].filter(([, , v]) => v) : [];

  return (
    <div className="stack">
      <div className="card">
        <h2>Architecture</h2>
        <Diagram />
        <p className="muted">
          Two independent branches meet only at the fusion layer, so a missing image or missing farm record degrades gracefully.
          Disease probabilities are calibrated with temperature scaling, <code>p_M = softmax(l / τ)</code>, and attached to the
          structured input of the yield regressor via decision-level fusion.
        </p>
      </div>

      <div className="card">
        <h2>{t.researchIntegrityTitle}</h2>
        <ul style={{ margin: 0, paddingLeft: 18, display: "grid", gap: 6 }} className="muted">
          {(t.researchIntegrityPoints || []).map((pt, i) => <li key={i}>{pt}</li>)}
        </ul>
        {mc?.dataset_note && <div className="banner info" style={{ marginTop: 10 }}>{mc.dataset_note}</div>}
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

        {(vt || ve) && (
          <>
            <h3>Vision &amp; Temperature Calibration (combined held-out test split) {(ve?.checkpoint_smoke || vt?.smoke) && <span className="chip warn">{t.smoke}</span>}</h3>
            {vt && (
              <Table
                head={["Backbone", "Train / Val / Test", "Temperature (τ)", "Val ECE (raw → cal)", "Threshold"]}
                rows={[[
                  vt.backbone || "–",
                  Array.isArray(vt.n) ? vt.n.join(" / ") : "–",
                  f(vt.temperature),
                  `${f(vt.ece_before, 4)} → ${f(vt.ece_after, 4)}`,
                  f(vt.threshold, 2),
                ]]}
              />
            )}
            {ve && (
              <div style={{ marginTop: 10 }}>
                <Table
                  head={["n", "Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)", "Test ECE (raw → cal)"]}
                  rows={[[
                    ve.n,
                    f(ve.accuracy),
                    f(ve.precision_macro),
                    f(ve.recall_macro),
                    f(ve.f1_macro),
                    `${f(ve.ece_uncalibrated, 4)} → ${f(ve.ece_calibrated, 4)}`,
                  ]]}
                />
              </div>
            )}
            <p className="muted" style={{ marginTop: 8 }}>{t.calibrationNote}</p>
            {ve?.data_note && <p className="muted">{ve.data_note}</p>}
            {ve && (
              <img src={reliabilityUrl} alt="reliability diagram" style={{ maxWidth: 300, marginTop: 8, borderRadius: 10 }}
                onError={(e) => (e.currentTarget.style.display = "none")} />
            )}
            {vx && (
              <>
                <h3 style={{ marginTop: 16 }}>External field images</h3>
                <Table head={["n", "Accuracy", "F1 (macro)", "ECE calibrated", "Drop vs lab"]}
                  rows={[[vx.n, f(vx.accuracy), f(vx.f1_macro), f(vx.ece_calibrated), f(vx.accuracy_drop_vs_lab)]]} />
              </>
            )}
          </>
        )}

        {fe && fieldSources.length > 0 && (
          <>
            <h3 style={{ marginTop: 18 }}>Laboratory (PlantVillage) vs. External Field (PlantDoc) Evaluation</h3>
            <Table
              head={["Source", "n", "Accuracy", "Macro F1 (present)", "Top-3", "ECE", `Coverage (≥ ${f(fe.threshold, 2)})`, "Acc on accepted"]}
              rows={fieldSources.map(([, label, s]) => [
                label, s.n, f(s.accuracy, 4), f(s.macro_f1_present_classes, 4), f(s.top3, 4),
                f(s.ece, 4), f(s.coverage_at_threshold, 4), f(s.accuracy_on_accepted, 4),
              ])}
            />
            {fe.before_retraining_plantdoc_test && (
              <p className="muted" style={{ marginTop: 6 }}>
                Baseline before field retraining (PlantDoc test, n={fe.before_retraining_plantdoc_test.n}):
                {" "}Accuracy {f(fe.before_retraining_plantdoc_test.accuracy, 4)} · Top-3 {f(fe.before_retraining_plantdoc_test.top3, 4)} · ECE {f(fe.before_retraining_plantdoc_test.ece, 4)} · Accepted acc {f(fe.before_retraining_plantdoc_test.acc_accepted, 4)}.
              </p>
            )}
            {fe.note && <p className="muted">{fe.note}</p>}
          </>
        )}

        {lg && (
          <>
            <h3 style={{ marginTop: 18 }}>LeafGate (Out-of-Distribution Non-Leaf Gate)</h3>
            <Table
              head={["Train / Val / Test", "Threshold", "Leaf accepted (test)", "PlantDoc leaf accepted", "Non-leaf rejected (ImageNet)"]}
              rows={[[
                `${lg.n_train ?? "–"} / ${lg.n_val ?? "–"} / ${lg.n_test ?? "–"}`,
                f(lg.threshold),
                `${p(lg.test_leaf_accepted)} (n=${lg.test_leaf_n ?? "–"})`,
                p(lg.plantdoc_test_leaf_accepted),
                `${p(lg.test_nonleaf_rejected)} (n=${lg.test_nonleaf_n ?? "–"})`,
              ]]}
            />
            {lg.note && <p className="muted">{lg.note}</p>}
          </>
        )}

        {pq && (
          <>
            <h3 style={{ marginTop: 18 }}>Photo Quality Gate (n={pq.n_clean ?? "–"} clean photos, any issue false alarm: {p(pq.clean_any_issue)})</h3>
            <Table
              head={["Issue", "Threshold", "False alarm (clean)", "Detection (degraded)"]}
              rows={["too_small", "dark", "bright", "low_contrast", "blur"].map((k) => [
                k,
                k === "too_small" ? `< ${pq.thresholds?.min_side ?? "–"} px`
                  : k === "dark" ? `< ${pq.thresholds?.dark ?? "–"} luma`
                  : k === "bright" ? `> ${pq.thresholds?.bright ?? "–"} luma`
                  : k === "low_contrast" ? `< ${pq.thresholds?.contrast ?? "–"} std`
                  : `< ${pq.thresholds?.blur ?? "–"} Lap. var`,
                p(pq.false_alarm?.[k]),
                p(pq.detect?.[k]),
              ])}
            />
          </>
        )}

        {sp && (
          <>
            <h3 style={{ marginTop: 18 }}>Severity Proxy Evaluation (color/GrabCut heuristic, no pixel ground truth)</h3>
            <Table
              head={["Dataset", "n (healthy / diseased)", "Median % (healthy / diseased)", "AUC (diseased > healthy)", "Healthy called mild", "Diseased called mild"]}
              rows={[
                ["pv", "PlantVillage (lab)", sp.pv],
                ["pd", "PlantDoc test (field)", sp.pd],
              ].filter(([, , v]) => v).map(([, label, s]) => [
                label,
                `${s.n_healthy ?? "–"} / ${s.n_diseased ?? "–"}`,
                `${f(s.median_pct_healthy, 1)}% / ${f(s.median_pct_diseased, 1)}%`,
                f(s.auc_diseased_vs_healthy, 3),
                p(s.healthy_called_mild),
                p(s.diseased_called_mild),
              ])}
            />
            {(sp.verdict || sp.note) && <p className="muted">{sp.verdict || sp.note}</p>}
          </>
        )}

        {ya && (
          <>
            <h3 style={{ marginTop: 18 }}>
              Yield ablation ({ya.model}, {ya.seeds} seeds, {ya.split} split){" "}
              {ya.synthetic_data && <span className="chip warn">{t.synthetic}</span>}
            </h3>
            <Table head={["Setting", "MAE (index)", "RMSE (index)", "R² (index)", "MAE t/ha", "RMSE t/ha", "R² t/ha"]}
              rows={Object.entries(ya.settings || {}).map(([k, v]) => [
                k,
                `${f(v.mae_index?.mean)} ± ${f(v.mae_index?.std, 4)}`,
                `${f(v.rmse_index?.mean)} ± ${f(v.rmse_index?.std, 4)}`,
                `${f(v.r2_index?.mean)} ± ${f(v.r2_index?.std, 3)}`,
                `${f(v.mae_t_ha?.mean, 2)} ± ${f(v.mae_t_ha?.std, 2)}`,
                `${f(v.rmse_t_ha?.mean, 2)} ± ${f(v.rmse_t_ha?.std, 2)}`,
                f(v.r2_t_ha?.mean),
              ])} />
            <p className="muted">
              Wilcoxon p (fusion vs structured): {ya.tests?.fusion_vs_structured?.p_value != null ? ya.tests.fusion_vs_structured.p_value.toExponential(2) : "–"}
              {" · "}(fusion vs uncalibrated): {ya.tests?.fusion_vs_uncalibrated?.p_value != null ? ya.tests.fusion_vs_uncalibrated.p_value.toFixed(3) : "–"}
              {Array.isArray(ya.mae_index_ci95_fusion) && ` · Fusion MAE(idx) 95% CI: [${f(ya.mae_index_ci95_fusion[0], 4)}, ${f(ya.mae_index_ci95_fusion[1], 4)}]`}
              {ya.note ? ` — ${ya.note}` : ""}
            </p>
          </>
        )}

        {ee && (
          <>
            <h3 style={{ marginTop: 18 }}>Explanations (automated proxy checks only)</h3>
            <Table head={["Grad-CAM deletion AUC ↓ (n)", "Grad-CAM insertion AUC ↑ (n)", "SHAP rank stability ρ (n)", "SHAP agronomic sign agreement"]}
              rows={[[
                `${f(ee.gradcam?.deletion_auc_mean)} (n=${ee.gradcam?.n ?? "–"})`,
                `${f(ee.gradcam?.insertion_auc_mean)} (n=${ee.gradcam?.n ?? "–"})`,
                `${f(ee.shap?.rank_stability_spearman_mean)} (n=${ee.shap?.n_farms ?? "–"})`,
                `${f(ee.shap?.agronomic_sign_agreement)} (${ee.shap?.agronomic_checks ?? "–"} checks)`,
              ]]} />
          </>
        )}
      </div>
    </div>
  );
}
