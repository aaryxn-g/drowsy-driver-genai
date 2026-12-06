import numpy as np

from src.vfr_reextract import next_timestamp


def test_no_jitter_rounds_and_forces_increase():
    assert next_timestamp(33.4, -1) == (33, False)
    assert next_timestamp(33.6, 33) == (34, False)
    assert next_timestamp(33.2, 33) == (34, True)


def test_jitter_is_bounded_reproducible_and_monotonic():
    rel = np.arange(2000) * (1000 / 30)
    def run(seed):
        rng, last, out = np.random.default_rng([seed, 7]), -1, []
        for r in rel:
            ts, _ = next_timestamp(r, last, rng, 1.0)
            out.append(ts)
            last = ts
        return np.array(out)
    a, b = run(0), run(0)
    assert (a == b).all()
    assert (np.diff(a) > 0).all()
    d = a - np.round(rel)
    assert d.min() >= -1 and d.max() <= 1 and (d != 0).mean() > 0.3
    assert not (run(1) == a).all()
