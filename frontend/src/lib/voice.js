// Browser speech: read advice aloud (Telugu/English) and fill number fields by voice. No audio leaves the device through our server.
// Availability depends on the phone/browser: Telugu voices exist on most Android Chrome devices; recognition is Chrome/Edge/Safari only
// (Chrome sends audio to its own speech service).
export const canSpeak = () => typeof window !== "undefined" && "speechSynthesis" in window;
export const SR = () => (typeof window !== "undefined" ? window.SpeechRecognition || window.webkitSpeechRecognition : null);
export const canListen = () => !!SR();

export function hasVoice(lang) {
  if (!canSpeak()) return false;
  const want = lang === "te" ? "te" : "en";
  return speechSynthesis.getVoices().some((v) => v.lang.toLowerCase().startsWith(want));
}

export function speak(text, lang) {
  if (!canSpeak() || !text) return false;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = lang === "te" ? "te-IN" : "en-IN";
  const v = speechSynthesis.getVoices().find((x) => x.lang.toLowerCase().replace("_", "-").startsWith(u.lang.toLowerCase()))
    || speechSynthesis.getVoices().find((x) => x.lang.toLowerCase().startsWith(lang === "te" ? "te" : "en"));
  if (v) u.voice = v;
  u.rate = 0.92;
  speechSynthesis.speak(u);
  return true;
}
export const stopSpeaking = () => canSpeak() && speechSynthesis.cancel();

const TE_DIGITS = { "సున్నా": 0, "ఒకటి": 1, "ఒక": 1, "రెండు": 2, "మూడు": 3, "నాలుగు": 4, "ఐదు": 5, "ఆరు": 6, "ఏడు": 7, "ఎనిమిది": 8, "తొమ్మిది": 9, "పది": 10 };

/** Pure: pull the first number out of a spoken phrase ("ఇరవై"-style compound numbers are NOT handled: digits, decimals, "point", and 0-10 in Telugu). */
export function parseSpokenNumber(text) {
  const t = String(text).toLowerCase().replace(/,/g, "").replace(/\bpoint\b|\bdot\b/g, ".").replace(/\s*\.\s*/g, ".");
  const m = t.match(/\d+(\.\d+)?/);
  if (m) return Number(m[0]);
  for (const [w, n] of Object.entries(TE_DIGITS)) if (t.includes(w)) return n;
  return null;
}

export function listenNumber(lang) {
  return new Promise((resolve, reject) => {
    const R = SR();
    if (!R) return reject(new Error("voice input not supported on this browser"));
    const rec = new R();
    rec.lang = lang === "te" ? "te-IN" : "en-IN";
    rec.maxAlternatives = 3;
    rec.onresult = (e) => {
      for (const alt of Array.from(e.results[0])) {
        const n = parseSpokenNumber(alt.transcript);
        if (n !== null) return resolve({ value: n, heard: alt.transcript });
      }
      reject(new Error(`heard "${e.results[0][0].transcript}" – no number found`));
    };
    rec.onerror = (e) => reject(new Error(e.error || "voice error"));
    rec.onnomatch = () => reject(new Error("nothing heard"));
    rec.start();
  });
}
