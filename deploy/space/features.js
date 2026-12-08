/* features.js
 * The Phase 1 feature pipeline, in the browser.
 *
 * Every constant here is copied from phase1_baseline/src/config.py and must stay
 * identical to it. parity.test asserts this file reproduces the Python pipeline's
 * window features on the example clips.
 */

export const CFG = {
  RIGHT_EYE: [33, 160, 158, 133, 153, 144],
  LEFT_EYE:  [362, 385, 387, 263, 373, 380],
  MOUTH_CORNERS: [61, 291],
  MOUTH_PAIRS: [[81, 178], [13, 14], [311, 402]],

  PERCLOS_P80: 0.20,
  PERCLOS_P70: 0.30,
  WINDOW_S: 60.0,

  EAR_OPEN_PCT: 90.0,
  EAR_CLOSED_PCT: 2.0,
  MIN_BASELINE_SPAN: 0.02,

  EVENT_ENTER: 0.45,
  EVENT_EXIT: 0.60,
  MIN_EVENT_FRAMES: 2,
  EVENT_MIN_DEPTH: 0.30,

  BLINK_MAX_S: 0.40,
  LONG_CLOSURE_MAX_S: 1.00,

  MIN_WINDOW_COVERAGE: 0.70,
  CALIB_SECONDS: 60,
};

const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

/** EAR, Soukupova & Cech: (|p2-p6| + |p3-p5|) / (2 |p1-p4|). */
export function earOf(lm, idx) {
  const p = idx.map(i => lm[i]);
  const w = dist(p[0], p[3]);
  if (!(w > 1e-9)) return NaN;
  return (dist(p[1], p[5]) + dist(p[2], p[4])) / (2 * w);
}

/** MAR averaged over three vertical lip pairs, normalised by mouth width. */
export function marOf(lm) {
  const w = dist(lm[CFG.MOUTH_CORNERS[0]], lm[CFG.MOUTH_CORNERS[1]]);
  if (!(w > 1e-9)) return NaN;
  let s = 0;
  for (const [a, b] of CFG.MOUTH_PAIRS) s += dist(lm[a], lm[b]);
  return s / (3 * w);
}

/** Linear interpolation percentile, matching numpy's default. */
export function percentile(values, q) {
  const v = values.filter(Number.isFinite).slice().sort((a, b) => a - b);
  if (!v.length) return NaN;
  const pos = (q / 100) * (v.length - 1);
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  if (lo === hi) return v[lo];
  return v[lo] + (v[hi] - v[lo]) * (pos - lo);
}

/** Per-subject baseline from an ALERT recording. Null when the span is unusable. */
export function baselineFrom(ears) {
  const open = percentile(ears, CFG.EAR_OPEN_PCT);
  const closed = percentile(ears, CFG.EAR_CLOSED_PCT);
  const span = open - closed;
  if (!Number.isFinite(span) || span < CFG.MIN_BASELINE_SPAN) return null;
  return { open, closed, span };
}

/** EAR rescaled to 0..1 against the subject's own eye. */
export function opennessOf(ear, base) {
  if (!Number.isFinite(ear) || !base) return NaN;
  return Math.min(1, Math.max(0, (ear - base.closed) / base.span));
}

/**
 * Closure events with hysteresis and a depth gate.
 * frames: [{t, openness}] in time order. Returns [{start,end,dur,depth,nFrames}].
 */
export function closureEvents(frames) {
  const out = [];
  let open = null;
  for (let i = 0; i < frames.length; i++) {
    const o = frames[i].openness;
    if (!Number.isFinite(o)) continue;
    if (open === null) {
      if (o < CFG.EVENT_ENTER) open = { i0: i, minO: o };
      continue;
    }
    open.minO = Math.min(open.minO, o);
    if (o > CFG.EVENT_EXIT) {
      finish(open, i - 1);
      open = null;
    }
  }
  if (open !== null) finish(open, frames.length - 1);
  return out;

  function finish(ev, i1) {
    const n = i1 - ev.i0 + 1;
    if (n < CFG.MIN_EVENT_FRAMES) return;
    if (ev.minO > CFG.EVENT_MIN_DEPTH) return;      // never got near shut
    const t0 = frames[ev.i0].t, t1 = frames[i1].t;
    // duration spans the event's frames plus the final frame's own interval
    const step = i1 + 1 < frames.length ? frames[i1 + 1].t - t1
               : (frames.length > 1 ? (frames[frames.length - 1].t - frames[0].t) / (frames.length - 1) : 0);
    out.push({ start: t0, end: t1, dur: (t1 - t0) + step, depth: ev.minO, nFrames: n, i0: ev.i0, i1 });
  }
}

/**
 * Window features from a frame table.
 * frames: [{t, ear, mar}] already restricted to the window, baseline applied here.
 * Returns null when tracking coverage is below MIN_WINDOW_COVERAGE.
 */
export function windowFeatures(frames, base) {
  const n = frames.length;
  if (!n) return null;
  const rows = frames.map(f => ({ t: f.t, openness: opennessOf(f.ear, base), mar: f.mar }));
  const tracked = rows.filter(r => Number.isFinite(r.openness));
  if (tracked.length / n < CFG.MIN_WINDOW_COVERAGE) return null;

  const span = rows[n - 1].t - rows[0].t;
  const minutes = span > 0 ? span / 60 : 1 / 60;
  const o = tracked.map(r => r.openness);

  const frac = thr => o.filter(v => v < thr).length / o.length;
  const mean = a => a.reduce((s, v) => s + v, 0) / (a.length || 1);

  const ev = closureEvents(rows);
  const blinks = ev.filter(e => e.dur <= CFG.BLINK_MAX_S);
  const longs  = ev.filter(e => e.dur > CFG.BLINK_MAX_S && e.dur <= CFG.LONG_CLOSURE_MAX_S);
  const micro  = ev.filter(e => e.dur > CFG.LONG_CLOSURE_MAX_S);
  const totalClosure = ev.reduce((s, e) => s + e.dur, 0);

  // eyelid velocities, openness units per second, over each event's two phases
  const speeds = { close: [], reopen: [] };
  for (const e of ev) {
    const seg = rows.slice(e.i0, e.i1 + 1).filter(r => Number.isFinite(r.openness));
    if (seg.length < 3) continue;
    let k = 0;
    for (let j = 1; j < seg.length; j++) if (seg[j].openness < seg[k].openness) k = j;
    if (k > 0) {
      const dt = seg[k].t - seg[0].t;
      if (dt > 0) speeds.close.push((seg[0].openness - seg[k].openness) / dt);
    }
    if (k < seg.length - 1) {
      const dt = seg[seg.length - 1].t - seg[k].t;
      if (dt > 0) speeds.reopen.push((seg[seg.length - 1].openness - seg[k].openness) / dt);
    }
  }

  // PERCLOS80 "max" is the largest value over 60 s sub-windows stepped 1 s.
  const p80max = subWindowMax(rows, CFG.PERCLOS_P80);

  return {
    perclos80_mean: frac(CFG.PERCLOS_P80),
    perclos80_max: p80max,
    perclos70_mean: frac(CFG.PERCLOS_P70),
    mean_openness: mean(o),
    blink_rate_per_min: blinks.length / minutes,
    mean_blink_duration_s: blinks.length ? mean(blinks.map(e => e.dur)) : 0,
    mean_closing_speed: speeds.close.length ? mean(speeds.close) : 0,
    mean_reopening_speed: speeds.reopen.length ? mean(speeds.reopen) : 0,
    n_long_closures_per_min: longs.length / minutes,
    n_microsleeps_per_min: micro.length / minutes,
    total_closure_s_per_min: totalClosure / minutes,
    _coverage: tracked.length / n,
    _openness: rows,
    _events: ev,
  };
}

function subWindowMax(rows, thr) {
  const fin = rows.filter(r => Number.isFinite(r.openness));
  if (!fin.length) return NaN;
  const span = fin[fin.length - 1].t - fin[0].t;
  if (span <= CFG.WINDOW_S) return fin.filter(r => r.openness < thr).length / fin.length;
  let best = 0;
  for (let s = fin[0].t; s + CFG.WINDOW_S <= fin[fin.length - 1].t; s += 1.0) {
    const w = fin.filter(r => r.t >= s && r.t < s + CFG.WINDOW_S);
    if (w.length) best = Math.max(best, w.filter(r => r.openness < thr).length / w.length);
  }
  return best;
}
