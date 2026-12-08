// node features_parity.mjs FEATURES_JS IN_JSON OUT_JSON
// Runs deploy/space/features.js, unmodified, on per-frame tables.
// IN: {cases: [{id, ear: [..|null], t: [..], base: {open, closed, span}|null, calib: [..|null]|null,
//               fps: number|null, tNext: number|null}]}
// A case with calib and no base builds its baseline with baselineFrom(calib), as the upload tab does.
import { readFileSync, writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const [featuresJs, inJson, outJson] = process.argv.slice(2);
const F = await import(pathToFileURL(featuresJs).href);
const num = a => a.map(v => (v === null ? NaN : v));
const { cases } = JSON.parse(readFileSync(inJson, "utf8"));
const out = cases.map(c => {
  const base = c.base ?? F.baselineFrom(num(c.calib));
  const frames = c.t.map((t, i) => ({ t, ear: c.ear[i] === null ? NaN : c.ear[i] }));
  const f = F.windowFeatures(frames, base, c.fps ?? undefined, c.tNext ?? undefined);
  const clean = f ? Object.fromEntries(Object.entries(f).filter(([k]) => !k.startsWith("_") || k === "_coverage" || k === "_duration")) : null;
  // NaN does not survive JSON; send it as null
  if (clean) for (const k of Object.keys(clean)) if (!Number.isFinite(clean[k])) clean[k] = null;
  return { id: c.id, base, features: clean };
});
writeFileSync(outJson, JSON.stringify(out));
