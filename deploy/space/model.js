/* model.js
 * Evaluator for a HistGradientBoostingClassifier exported to JSON.
 *
 * model.json shape:
 * { feature_order: [...], threshold: float, meta: {...},
 *   members: [ { seed, baseline_prediction: float,
 *                trees: [ { nodes: [ {leaf, value, feature_idx, threshold,
 *                                     missing_go_to_left, left, right} ] } ] } ] }
 *
 * The deployed model is a five-seed HGB ensemble scored as the MEAN of the members'
 * probabilities, which is what the held-out AUC describes, so each member is a
 * baseline + tree sum passed through a sigmoid and the probabilities are averaged.
 * A file with top-level {baseline_prediction, trees} and no members is read as a
 * one-member ensemble.
 *
 * phase1_baseline/src/export_model_json.py writes it;
 * phase1_baseline/tests/test_space_model_parity.py asserts this evaluator matches
 * sklearn predict_proba to 1e-9 on every row of the window table.
 */

let MODEL = null;

export async function loadModel(url = "./model.json") {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`model.json failed to load (${r.status})`);
  MODEL = await r.json();
  if (!MODEL.members) MODEL.members = [{ baseline_prediction: MODEL.baseline_prediction, trees: MODEL.trees }];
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

/** Returns {prob, raw (one raw score per member), verdict}. */
export function predict(feats) {
  if (!MODEL) throw new Error("model not loaded");
  const x = MODEL.feature_order.map(k => {
    const v = feats[k];
    return Number.isFinite(v) ? v : NaN;
  });
  const raws = MODEL.members.map(m => {
    let raw = m.baseline_prediction;
    for (const t of m.trees) raw += walk(t.nodes, x);
    return raw;
  });
  // sklearn's expit; the ensemble probability is the mean over members.
  const prob = raws.reduce((s, r) => s + 1 / (1 + Math.exp(-r)), 0) / raws.length;
  return { prob, raw: raws, verdict: verdictFor(prob) };
}

export function verdictFor(p) {
  const t = MODEL ? MODEL.threshold : 0.5;
  if (p >= t) return "Drowsy";
  if (p >= t * 0.6) return "Borderline";
  return "Alert";
}
