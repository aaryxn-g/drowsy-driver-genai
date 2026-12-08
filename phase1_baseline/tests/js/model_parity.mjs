// node model_parity.mjs MODEL_JS MODEL_JSON ROWS_JSON OUT_JSON
// Runs deploy/space/model.js, unmodified, on rows of {feature: value|null}; null -> NaN.
import { readFileSync, writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const [modelJs, modelJson, rowsJson, outJson] = process.argv.slice(2);
const text = readFileSync(modelJson, "utf8");
globalThis.fetch = async () => ({ ok: true, status: 200, json: async () => JSON.parse(text) });
const m = await import(pathToFileURL(modelJs).href);
await m.loadModel("model.json");
const rows = JSON.parse(readFileSync(rowsJson, "utf8"));
const out = rows.map(r => {
  const f = {};
  for (const [k, v] of Object.entries(r)) f[k] = v === null ? NaN : v;
  const p = m.predict(f);
  return { prob: p.prob, verdict: p.verdict };
});
writeFileSync(outJson, JSON.stringify({ threshold: m.modelMeta() && JSON.parse(text).threshold, out }));
