/** Expected income = yield (quintal/acre) x acres x price (Rs/quintal). Returns low / mid / high from the model's 90 % band. */
export function revenue(y, pricePerQuintal) {
  const p = Number(pricePerQuintal);
  if (!y || !(p > 0)) return null;
  const a = Number(y.area_acres);
  const f = (q) => Math.round(q * a * p);
  return { low: f(y.low_quintal_per_acre), mid: f(y.quintal_per_acre), high: f(y.high_quintal_per_acre),
           perAcre: Math.round(y.quintal_per_acre * p) };
}
export const inr = (n) => "₹" + Math.round(n).toLocaleString("en-IN");
