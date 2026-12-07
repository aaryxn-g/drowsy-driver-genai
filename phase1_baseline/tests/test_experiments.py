"""Unit tests for the Experiment 2, 3 and 5 logic (no real data)."""
import numpy as np
import pandas as pd
import pytest

from src import fewshot, hmm_smooth, roc_far


def test_youden_picks_best_and_highest_on_ties():
    s = pd.Series([0.1, 0.2, 0.8, 0.9], index=list("abcd"))
    y = pd.Series([False, False, True, True], index=list("abcd"))
    assert roc_far.youden(s, y) == 0.8  # only t = 0.8 among the scores gives J = 1


def test_youden_tie_keeps_highest_threshold():
    s = pd.Series([0.1, 0.6, 0.5, 0.9], index=list("abcd"))
    y = pd.Series([False, False, True, True], index=list("abcd"))
    # t=0.9: TPR .5 FPR 0 -> .5 ; t=0.6: TPR .5 FPR .5 -> 0 ; t=0.5: TPR 1 FPR .5 -> .5
    assert roc_far.youden(s, y) == 0.9


def test_forward_backward_identity_transition_is_product_of_evidence():
    e = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]])
    pi = np.ones(3) / 3
    g = hmm_smooth.forward_backward(e, np.eye(3), pi)
    prod = e.prod(0) / e.prod(0).sum()
    assert np.allclose(g, np.tile(prod, (2, 1)))


def test_forward_backward_uniform_transition_is_independent():
    e = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]])
    g = hmm_smooth.forward_backward(e, np.ones((3, 3)) / 3, np.ones(3) / 3)
    assert np.allclose(g, e / e.sum(1, keepdims=True))


def test_transitions_counts_within_video_only():
    tr = pd.DataFrame({"video_id": ["a"] * 3 + ["b"] * 2, "window_start_s": [0, 30, 60, 0, 30],
                       "class": ["alert"] * 3 + ["drowsy"] * 2})
    A, prior = hmm_smooth.transitions(tr)
    # alert->alert 2 (+1), drowsy->drowsy 1 (+1); no alert->drowsy across videos
    assert A[0, 0] == pytest.approx(3 / 5) and A[0, 2] == pytest.approx(1 / 5)
    assert prior[0] == pytest.approx(0.6)


def test_fewshot_calibration_pool_excludes_drowsy():
    W = pd.DataFrame({"subject_id": ["01"] * 6 + ["02"] * 2,
                      "class": ["alert", "alert", "low_vigilant", "drowsy", "drowsy", "low_vigilant",
                                "alert", "drowsy"]})
    for seed in range(5):
        o = fewshot.calibration_order(W, "01", seed)
        assert set(W.loc[o, "class"]) <= {"alert", "low_vigilant"}
        assert set(W.loc[o, "subject_id"]) == {"01"} and len(o) == 4
        assert list(fewshot.calibration_order(W, "01", seed)) == list(o)  # seeded, nested prefixes
