/* features.js
 * The Phase 1 feature pipeline, in the browser.
 *
 * Every constant here is copied from phase1_baseline/src/config.py and must stay
 * identical to it. The arithmetic is a line-by-line port of the code that built the
 * training table: blinks.estimate_baseline / openness / perclos_series / summarise and
 * vfr_compare.detect_closures_t / summarise_t (timestamp durations).
 * phase1_baseline/tests/test_space_features_parity.py runs this file under node on the
 * example clips and asserts agreement with the Python pipeline.
 *
 * One deliberate difference: the training table used `ear_corrected`, EAR multiplied by
 * cos(yaw) with yaw from solvePnP, and NaN beyond |yaw| 45 degrees. solvePnP cannot be
 * reproduced in the browser, so this file uses UNCORRECTED EAR. The Space README states
 * this and its measured cost.
 */

export const CFG = {
  RIGHT_EYE: [33, 160, 158, 133, 153, 144],
  LEFT_EYE:  [362, 385, 387, 263, 373, 380],
  MOUTH_CORNERS: [61, 291],
  MOUTH_PAIRS: [[81, 178], [13, 14], [311, 402]],

  PERCLOS_P80: 0.20,
  PERCLOS_P70: 0.30,
  WINDOW_S: 60.0,
  PERCLOS_WINDOW_S: 60.0,
  PERCLOS_STEP_S: 1.0,

  EAR_OPEN_PCT: 90.0,
  EAR_CLOSED_PCT: 2.0,
  MIN_BASELINE_SPAN: 0.02,
  MIN_BASELINE_FRAMES: 30,
  OPENNESS_MAX: 1.5,

  EVENT_ENTER: 0.45,
  EVENT_EXIT: 0.60,
  MIN_EVENT_FRAMES: 2,
  EVENT_MIN_DEPTH: 0.30,

  BLINK_MAX_S: 0.40,
  LONG_CLOSURE_MAX_S: 1.00,

  MIN_WINDOW_COVERAGE: 0.70,
  CALIB_SECONDS: 60,
};

/* Pixel distance in the image plane. Landmarks are normalised to [0,1] per axis, so
 * they are scaled by the frame size first, as landmarks.py does (geometry.py: "coordinates
 * are expected in pixels"); on a non-square frame normalised EAR is distorted. */
const dist = (a, b, w = 1, h = 1) => Math.hypot((a.x - b.x) * w, (a.y - b.y) * h);

/** EAR, Soukupova & Cech: (|p2-p6| + |p3-p5|) / (2 |p1-p4|). geometry.eye_aspect_ratio */
export function earOf(lm, idx, w = 1, h = 1) {
  const p = idx.map(i => lm[i]);
  const horiz = dist(p[0], p[3], w, h);
  if (horiz < 1e-6) return NaN;   // pixels, as geometry.py; pass the frame size
  return (dist(p[1], p[5], w, h) + dist(p[2], p[4], w, h)) / (2 * horiz);
}

/** Mean of the two eyes, ignoring a NaN side. geometry.both_eyes_ear */
export function earBoth(lm, w = 1, h = 1) {
  const both = [earOf(lm, CFG.LEFT_EYE, w, h), earOf(lm, CFG.RIGHT_EYE, w, h)].filter(v => !Number.isNaN(v));
  return both.length ? both.reduce((s, v) => s + v, 0) / both.length : NaN;
}

/** MAR averaged over three vertical lip pairs, normalised by mouth width. Display only. */
export function marOf(lm, w = 1, h = 1) {
  const width = dist(lm[CFG.MOUTH_CORNERS[0]], lm[CFG.MOUTH_CORNERS[1]], w, h);
  if (!(width > 0)) return NaN;
  let s = 0;
  for (const [a, b] of CFG.MOUTH_PAIRS) s += dist(lm[a], lm[b], w, h);
  return s / 3 / width;
}

/** numpy.percentile, method "linear", including numpy's lerp form. */
export function percentile(values, q) {
  const v = values.filter(Number.isFinite).slice().sort((a, b) => a - b);
  if (!v.length) return NaN;
  const pos = (q / 100) * (v.length - 1);
  const lo = Math.floor(pos), hi = Math.min(lo + 1, v.length - 1);
  const g = pos - lo, a = v[lo], b = v[hi];
  const d = b - a;
  return g >= 0.5 ? b - d * (1 - g) : a + d * g;
}

/** Per-subject baseline from an ALERT recording. blinks.estimate_baseline.
 *  Null when there are too few tracked frames or the span is unusable. */
export function baselineFrom(ears) {
  const valid = ears.filter(Number.isFinite);
  if (valid.length < CFG.MIN_BASELINE_FRAMES) return null;
  const open = percentile(valid, CFG.EAR_OPEN_PCT);
  const closed = percentile(valid, CFG.EAR_CLOSED_PCT);
  const span = open - closed;
  if (!Number.isFinite(span) || span < CFG.MIN_BASELINE_SPAN) return null;
  return { open, closed, span, nFrames: valid.length };
}

/** EAR rescaled against the subject's own eye, clipped to [0, 1.5]. blinks.openness */
export function opennessOf(ear, base) {
  if (!Number.isFinite(ear) || !base) return NaN;
  return Math.min(CFG.OPENNESS_MAX, Math.max(0, (ear - base.closed) / base.span));
}

function median(a) {
  const v = a.slice().sort((x, y) => x - y), m = v.length >> 1;
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
}

/** The frame's own interval: to the next frame, else the median interval. vfr_compare._dt_after */
function dtAfter(t, i) {
  if (i + 1 < t.length) return t[i + 1] - t[i];
  if (t.length < 2) return NaN;
  const d = [];
  for (let k = 1; k < t.length; k++) d.push(t[k] - t[k - 1]);
  return median(d);
}

const round9 = x => Math.round(x * 1e9) / 1e9;   // Python round(x, 9) for |x| << 1e6

function kindOf(dur) {
  if (dur <= CFG.BLINK_MAX_S) return "blink";
  if (dur <= CFG.LONG_CLOSURE_MAX_S) return "long_closure";
  return "microsleep";
}

/**
 * Closure events with hysteresis and a depth gate. vfr_compare.detect_closures_t.
 * open: openness per frame (NaN = untracked), t: timestamps in seconds, same length.
 * An untracked frame ends an open event (truncated). Duration = the event's frame span
 * plus the final frame's own interval.
 */
export function closureEvents(open, t) {
  const out = [];
  let inEvent = false, start = 0, truncated = false;

  const closeEvent = end => {
    inEvent = false;
    const n = end - start + 1;
    if (n < CFG.MIN_EVENT_FRAMES) { truncated = false; return; }
    let rel = 0;
    for (let j = 1; j < n; j++) if (open[start + j] < open[start + rel]) rel = j;  // first argmin
    const minVal = open[start + rel];
    if (minVal >= CFG.EVENT_MIN_DEPTH) { truncated = false; return; }
    const dur = round9((t[end] - t[start]) + dtAfter(t, end));
    const iMin = start + rel;
    const closing = rel > 0 ? (open[start] - minVal) / (t[iMin] - t[start]) : NaN;
    const reopening = end > iMin ? (open[end] - minVal) / (t[end] - t[iMin]) : NaN;
    out.push({ start: t[start], end: t[end], dur, depth: minVal, kind: kindOf(dur),
               closing, reopening, truncated, i0: start, i1: end });
    truncated = false;
  };

  for (let i = 0; i < open.length; i++) {
    const v = open[i];
    if (!Number.isFinite(v)) {
      if (inEvent) { truncated = true; closeEvent(i - 1); }
      continue;
    }
    if (!inEvent && v < CFG.EVENT_ENTER) { inEvent = true; start = i; truncated = false; }
    else if (inEvent && v > CFG.EVENT_EXIT) closeEvent(i - 1);
  }
  if (inEvent) { truncated = true; closeEvent(open.length - 1); }
  return out;
}

/** Rolling PERCLOS over frame windows of round(60 fps), step round(1 fps). blinks.perclos_series.
 *  Untracked frames are excluded from numerator and denominator. */
export function perclosSeries(open, fps, thr) {
  const n = open.length;
  const win = Math.max(1, Math.round(CFG.PERCLOS_WINDOW_S * fps));
  const step = Math.max(1, Math.round(CFG.PERCLOS_STEP_S * fps));
  const vals = [];
  for (let s = 0; s < Math.max(1, n - win + 1); s += step) {
    let valid = 0, below = 0;
    for (let i = s; i < Math.min(n, s + win); i++) {
      if (Number.isFinite(open[i])) { valid++; if (open[i] < thr) below++; }
    }
    vals.push(valid ? below / valid : NaN);
  }
  return vals;
}

const finiteMean = a => {
  const f = a.filter(Number.isFinite);
  return f.length ? f.reduce((s, v) => s + v, 0) / f.length : NaN;
};
const finiteMax = a => {
  const f = a.filter(Number.isFinite);
  return f.length ? Math.max(...f) : NaN;
};

/**
 * Window features from a frame table. vfr_compare.summarise_t on one stretch of frames.
 * frames: [{t, ear}] in time order (t seconds); baseline applied here.
 * fps: frame rate for the PERCLOS frame windows; defaults to n / (t_last - t_first),
 *      which is aggregate.video_fps for a clip whose first frame is at t = 0.
 * tNext: optional timestamp of the frame after the window (the training table's window
 *      path borrows it so the last frame keeps its true interval); else the median interval.
 * Returns null when tracking coverage is below MIN_WINDOW_COVERAGE, as the training
 * table drops such windows. Means over no events are NaN (the model's missing branch),
 * never 0.
 */
export function windowFeatures(frames, base, fps, tNext) {
  const n = frames.length;
  if (n < 2 || !base) return null;
  const t = frames.map(f => f.t);
  const open = frames.map(f => opennessOf(f.ear, base));
  const nTracked = open.filter(Number.isFinite).length;
  const coverage = nTracked / n;
  if (coverage < CFG.MIN_WINDOW_COVERAGE) return null;
  if (fps === undefined) fps = n / (t[n - 1] - t[0]);

  const tt = Number.isFinite(tNext) ? t.concat([tNext]) : t;   // durations only, as t_seg
  const duration = (t[n - 1] - t[0]) + dtAfter(tt, n - 1);
  const minutes = duration > 0 ? duration / 60 : NaN;

  const ev = closureEvents(open, tt);
  const blinks = ev.filter(e => e.kind === "blink");
  const p80 = perclosSeries(open, fps, CFG.PERCLOS_P80);
  const p70 = perclosSeries(open, fps, CFG.PERCLOS_P70);

  return {
    perclos80_mean: finiteMean(p80),
    perclos80_max: finiteMax(p80),
    perclos70_mean: finiteMean(p70),
    mean_openness: finiteMean(open),
    blink_rate_per_min: blinks.length / minutes,
    mean_blink_duration_s: finiteMean(blinks.map(e => e.dur)),
    mean_reopening_speed: finiteMean(blinks.map(e => e.reopening)),
    mean_closing_speed: finiteMean(blinks.map(e => e.closing)),
    n_long_closures_per_min: ev.filter(e => e.kind === "long_closure").length / duration * 60,
    n_microsleeps_per_min: ev.filter(e => e.kind === "microsleep").length / duration * 60,
    total_closure_s_per_min: ev.reduce((s, e) => s + e.dur, 0) / duration * 60,
    _coverage: coverage,
    _duration: duration,
    _fps: fps,
    _openness: frames.map((f, i) => ({ t: f.t, openness: open[i] })),
    _events: ev,
  };
}
