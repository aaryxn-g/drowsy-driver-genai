/* model.js
 * Evaluator for a HistGradientBoostingClassifier exported to JSON.
 *
 * model.json shape:
 * { feature_order: [...], baseline_prediction: float, threshold: float,
 *   meta: {...}, trees: [ { nodes: [ {leaf, value, feature_idx, threshold,
 *                                    missing_go_to_left, left, right} ] } ] }
 *
 * export_model.py writes it and asserts this evaluator matches
 * sklearn predict_proba to 1e-9 on the training table.
 */

let MODEL = null;

export async function loadModel(url = "./model.json") {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`model.json failed to load (${r.status})`);
  MODEL = await r.json();
  return MODEL;
}

export function modelMeta() { return MODEL ? MODEL.meta : null; }
export function featureOrder() { return MODEL ? MODEL.feature_order : []; }

function walk(nodes, x) {
  let i = 0;
  for (let guard = 0; guard < 1000; guard++) {
    const n = nodes[i];
    if (n.leaf) return n.value;
    const v = x[n.feature_idx];
    const goLeft = Number.isNaN(v) ? n.missing_go_to_left : v <= n.threshold;
    i = goLeft ? n.left : n.right;
  }
  throw new Error("tree walk did not terminate");
}

/** Returns {prob, raw, verdict}. */
export function predict(feats) {
  if (!MODEL) throw new Error("model not loaded");
  const x = MODEL.feature_order.map(k => {
    const v = feats[k];
    return Number.isFinite(v) ? v : NaN;
  });
  let raw = MODEL.baseline_prediction;
  for (const t of MODEL.trees) raw += walk(t.nodes, x);
  const prob = 1 / (1 + Math.exp(-raw));
  return { prob, raw, verdict: verdictFor(prob) };
}

export function verdictFor(p) {
  const t = MODEL ? MODEL.threshold : 0.5;
  if (p >= t) return "Drowsy";
  if (p >= t * 0.6) return "Borderline";
  return "Alert";
}
