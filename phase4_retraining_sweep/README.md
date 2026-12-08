# Phase 4: real-to-synthetic retraining sweep

**Not run, by design.** This was to be the project's centrepiece chart: detector accuracy and
subgroup gap against the ratio of synthetic to real training data.

Two independent findings removed its basis.

1. **The clips do not carry their labels.** Phase 2.4's gate failed by 22.4 points against an
   allowance of 10 (see `../phase3_synthetic_dataset/README.md`). A ratio sweep over such clips
   measures label noise, not augmentation.

2. **There is no established gap to close.** The Phase 1 subgroup audit found no demographic axis
   with a gap exceeding what shuffling the group labels produces, for the primary detector.
   Detecting a 10-point gap at 80% power would need about 110 subjects per group; this study had
   16 to 25% power. The quantity the sweep was meant to shrink was never measurable at this
   sample size.

A sweep run anyway would have produced a chart with no interpretable signal in either axis.

See `phase7_writeup/report.md`, Sections 3 and 6.
