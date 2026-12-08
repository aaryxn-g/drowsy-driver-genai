"""Static Space: deploy/space/model.json through deploy/space/model.js (node) == sklearn, to 1e-9.

A demo that silently disagrees with the paper is worse than no demo. The ensemble is refitted here
exactly as src/export_model_json.py fits it, its fingerprint must equal the one recorded in
model.json (so the JSON is this model), and then every row of the 60 s window table, all three
classes, is scored by sklearn predict_proba and by model.js under node.

Needs the window table (server only; not committed), node (NODE=..., PATH, or the `spacenode`
conda env) and the reproducibility pin PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1. Missing any, it skips
and says which.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SPACE = REPO.parent / "deploy" / "space"
HARNESS = Path(__file__).with_name("js") / "model_parity.mjs"
TOL = 1e-9


def node_bin():
    for c in (os.environ.get("NODE"), shutil.which("node"),
              str(Path.home() / "miniconda3" / "envs" / "spacenode" / "bin" / "node")):
        if c and Path(c).exists():
            return c
    return None


@pytest.fixture(scope="module")
def ctx():
    if os.environ.get("OMP_NUM_THREADS") != "1" or os.environ.get("PYTHONNOUSERSITE") != "1":
        pytest.skip("fits need PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 (CLAUDE.md, Environment)")
    node = node_bin()
    if node is None:
        pytest.skip("node not found (set NODE=/path/to/node)")
    from src import detector as det
    from src import export_model_json as ex
    if not ex.WIN.exists():
        pytest.skip(f"window table not present: {ex.WIN}")
    if not (SPACE / "model.json").exists():
        pytest.skip("deploy/space/model.json not exported yet")
    return node, det, ex, json.loads((SPACE / "model.json").read_text())


def test_json_matches_sklearn_under_node(ctx, tmp_path):
    node, det, ex, doc = ctx
    assert doc["feature_order"] == list(ex.FEATS)
    assert doc["meta"]["feature_set"] == "no_head" and doc["meta"]["n_subjects"] == 60

    data = ex.training_data()
    models = ex.fit_ensemble(data)
    from src.repro import _h
    assert _h(ex.ensemble_proba(models, det.build_features(data, ex.FEATS))) == doc["meta"]["fit_fingerprint"], \
        "refitted ensemble differs from the one model.json was exported from"

    W = det.load_windows(ex.WIN)
    X = det.build_features(W, ex.FEATS)
    expected = ex.ensemble_proba(models, X)
    assert np.isnan(X.to_numpy()).any(), "no NaN feature in the table: the missing-value branch is untested"

    rows = [{k: (None if np.isnan(v) else float(v)) for k, v in r.items()} for r in X.to_dict("records")]
    (tmp_path / "rows.json").write_text(json.dumps(rows))
    subprocess.run([node, str(HARNESS), str(SPACE / "model.js"), str(SPACE / "model.json"),
                    str(tmp_path / "rows.json"), str(tmp_path / "out.json")], check=True, timeout=600)
    got = np.array([o["prob"] for o in json.loads((tmp_path / "out.json").read_text())["out"]])

    assert len(got) == len(expected) == len(W)
    diff = np.abs(got - expected)
    print(f"\nmodel parity: {len(W)} windows, max |JS - sklearn| = {diff.max():.3e}, "
          f"{int(np.isnan(X.to_numpy()).any(axis=1).sum())} rows with a NaN feature")
    assert diff.max() <= TOL, f"max abs diff {diff.max():.3e} at row {int(diff.argmax())}"

    # The verdict threshold is the one in the file, applied to the same probability.
    t = doc["threshold"]
    verdicts = [o["verdict"] for o in json.loads((tmp_path / "out.json").read_text())["out"]]
    assert all((v == "Drowsy") == (p >= t) for v, p in zip(verdicts, got))
