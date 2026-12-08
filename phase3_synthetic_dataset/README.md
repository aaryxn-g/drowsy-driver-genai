# Phase 3: synthetic dataset construction

**Not run, by design.**

Phase 2.4 was a pre-registered quality gate placed immediately before this phase, for exactly the
purpose it ended up serving: to stop construction of a synthetic dataset if the generated clips
did not carry the drowsiness label they were built from.

It fired. The final generator configuration reproduces each driver's eye-closure statistic at a
PERCLOS rank correlation of 1.000, yet the baseline detector classifies the synthetic clips 22.4
points worse than the real clips that drove them, against a pre-registered allowance of 10 points.

Scaling that to a full dataset would have produced a large set of clips whose labels the detector
cannot read. The gate exists to prevent that, and it was honoured.

See `phase7_writeup/report.md`, Section 6, and the decision rows in `PROJECT_TRACKER.md`.
