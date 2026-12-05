import assert from "node:assert/strict";
import { farmSentence, weeksText, zoneSentence } from "../src/lib/plain.js";

const meta = { farm_acres: 1000 };
const risk = (acres, extra = {}) => ({ date: "2026-11-10", horizon_days: 21, summary: { acres_high: acres, peak_risk: 0.92 }, ...extra });
const zone = { field: "B2", crop: "Maize", acres: 41.4 };
let n = 0;
const t = (name, fn) => { fn(); n++; console.log("ok  ", name); };

t("weeks", () => { assert.equal(weeksText(21), "about 3 weeks"); assert.equal(weeksText(7), "about a week"); assert.equal(weeksText(3), "about a week"); assert.equal(weeksText(30), "about 4 weeks"); });
t("zone sentence names the field, crop, acres and time", () => {
  const s = zoneSentence(zone, 21);
  assert.match(s, /Check B2 \(Maize\) first/); assert.match(s, /about 41 acres are predicted at risk in about 3 weeks/);
});
t("second zone says then check, and singular grammar", () => {
  assert.match(zoneSentence({ field: "A1", acres: 1, crop: "" }, 21, 1), /^Then check A1: about 1 acre is predicted/);
  assert.match(zoneSentence({ field: null, acres: 0.4 }, 21), /an area outside the field boundaries.*less than an acre is predicted/);
});
t("farm sentence with zones and change", () => {
  const prev = { date: "2026-11-03", summary: { acres_high: 80 } };
  const s = farmSentence({ risk: risk(120.6), meta, zones: [zone, zone, zone], prev });
  assert.match(s, /About 120\.6 acres \(12% of the farm\)/); assert.match(s, /3 areas need a visit, starting with B2 \(Maize\)/); assert.match(s, /40\.6 acres more than at the scan of/);
});
t("farm sentence when nothing is at risk", () => { assert.match(farmSentence({ risk: risk(0), meta }), /No area is predicted to reach high risk in about 3 weeks.*0\.92/); });
t("stress index is never called a disease prediction", () => {
  assert.match(farmSentence({ risk: risk(30, { kind: "stress_index" }), meta }), /not a disease prediction/);
  assert.match(farmSentence({ risk: risk(0, { kind: "stress_index" }), meta }), /not a disease prediction/);
});
t("no risk loaded", () => assert.equal(farmSentence({ risk: null, meta }), ""));
console.log(`pass ${n}`);
