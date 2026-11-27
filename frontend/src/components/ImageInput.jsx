import React, { useRef, useState } from "react";

export default function ImageInput({ t, file, previewUrl, onChange }) {
  const ref = useRef(null);
  const [over, setOver] = useState(false);

  const pick = (f) => {
    if (f && f.type.startsWith("image/")) onChange(f);
  };

  return (
    <div>
      <h2>{t.leafPhoto}</h2>
      <input
        ref={ref}
        type="file"
        accept="image/*"
        capture="environment"
        hidden
        onChange={(e) => pick(e.target.files?.[0])}
      />
      {file ? (
        <div className="preview">
          <img src={previewUrl} alt="leaf" />
          <div style={{ display: "flex", gap: 8, marginTop: 10 }}>
            <button className="btn ghost small" onClick={() => ref.current?.click()}>
              ↻
            </button>
            <button className="btn ghost small" onClick={() => onChange(null)}>
              {t.remove}
            </button>
          </div>
        </div>
      ) : (
        <div
          className={`drop ${over ? "over" : ""}`}
          onClick={() => ref.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setOver(true);
          }}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setOver(false);
            pick(e.dataTransfer.files?.[0]);
          }}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => (e.key === "Enter" ? ref.current?.click() : null)}
        >
          <div className="big">🍃</div>
          <p>{t.dropHint}</p>
          <small>{t.dropSub}</small>
        </div>
      )}
    </div>
  );
}
