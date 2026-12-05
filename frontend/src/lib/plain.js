// Plain-English sentences for farmers: what is predicted, where to go first, and how it changed. No numbers a farmer has to interpret first.
import { fmtAcres, fmtDate } from "./geo.js";

export const weeksText = (days) => {
  const w = Math.max(1, Math.round(days / 7));
  return w === 1 ? "about a week" : `about ${w} weeks`;
};

const place = (z) => (z.field ? `${z.field}${z.crop ? ` (${z.crop})` : ""}` : "an area outside the field boundaries");

// One sentence for a priority zone, e.g. "Check Field B2 (maize) first: about 41 acres are predicted at risk in about 3 weeks."
export function zoneSentence(z, horizonDays, rank = 0) {
  const when = weeksText(horizonDays);
  const lead = rank === 0 ? "Check" : "Then check";
  const acres = z.acres < 1 ? "less than an acre" : `about ${Math.round(z.acres)} acre${Math.round(z.acres) === 1 ? "" : "s"}`;
  return `${lead} ${place(z)}${rank === 0 ? " first" : ""}: ${acres} ${Math.round(z.acres) === 1 || z.acres < 1 ? "is" : "are"} predicted at risk in ${when}.`;
}

// The headline for the whole farm.
export function farmSentence({ risk, meta, zones = [], prev = null, threshold = 0.6 }) {
  if (!risk) return "";
  const s = risk.summary;
  if (risk.kind === "stress_index") {
    return s.acres_high < 0.5
      ? "Nothing in this scene looks unusually stressed compared with the rest of it. This is a relative index, not a disease prediction."
      : `About ${fmtAcres(s.acres_high)} acres (${((s.acres_high / meta.farm_acres) * 100).toFixed(0)}% of the scene) look more stressed than the rest. This is a relative index, not a disease prediction.`;
  }
  const when = weeksText(risk.horizon_days);
  if (s.acres_high < 0.5) {
    return `No area is predicted to reach high risk in ${when}. The highest risk anywhere is ${s.peak_risk.toFixed(2)} out of 1.`;
  }
  const share = ((s.acres_high / meta.farm_acres) * 100).toFixed(0);
  let text = `About ${fmtAcres(s.acres_high)} acres (${share}% of the farm) are predicted to be at high risk in ${when}.`;
  if (zones.length) text += ` ${zones.length === 1 ? "One area needs a visit" : `${zones.length} areas need a visit`}, starting with ${place(zones[0])}.`;
  if (prev) {
    const d = s.acres_high - prev.summary.acres_high;
    if (Math.abs(d) >= 0.5) text += ` That is ${fmtAcres(Math.abs(d))} acres ${d > 0 ? "more" : "fewer"} than at the scan of ${fmtDate(prev.date)}.`;
  }
  return text;
}
