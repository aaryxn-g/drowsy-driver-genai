/* app.js  ·  UI, MediaPipe wiring, live and offline scoring. */
import { FilesetResolver, FaceLandmarker }
  from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs";
import { CFG, earBoth, baselineFrom, windowFeatures } from "./features.js";
import { loadModel, predict, modelMeta, featureOrder } from "./model.js";

const $ = id => document.getElementById(id);
const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm";
const TASK = "./face_landmarker.task";

let landmarker = null;   // the live camera's
let fileset = null;

async function createLandmarker() {
  fileset = fileset || await FilesetResolver.forVisionTasks(WASM);
  const opts = delegate => ({
    baseOptions: { modelAssetPath: TASK, delegate },
    runningMode: "VIDEO", numFaces: 1,
    outputFaceBlendshapes: false, outputFacialTransformationMatrixes: false,
  });
  try {
    return await FaceLandmarker.createFromOptions(fileset, opts("GPU"));
  } catch (e) {   // no WebGL2 (some browsers, headless): the CPU path gives the same landmarks, slower
    console.info("GPU delegate unavailable, using CPU:", e && e.message);
    return FaceLandmarker.createFromOptions(fileset, opts("CPU"));
  }
}

async function getLandmarker() {
  if (!landmarker) landmarker = await createLandmarker();
  return landmarker;
}

const fmt = (v, d) => (Number.isFinite(v) ? v.toFixed(d) : "–");

/* ------------------------------------------------------------------- tabs */
const TABS = [["t-live", "s-live"], ["t-file", "s-file"], ["t-about", "s-about"]];
for (const [btn, sec] of TABS) {
  $(btn).addEventListener("click", () => {
    for (const [b, s] of TABS) {
      const on = b === btn;
      $(b).setAttribute("aria-selected", String(on));
      $(s).hidden = !on;
    }
  });
}

/* ------------------------------------------------------------- rendering */
function paint(prefix, feats, res, statusText) {
  $(`${prefix}-verdict`).textContent = res ? res.verdict : "No result yet";
  $(`${prefix}-verdict`).className = "verdict " + (res ? res.verdict : "");
  $(`${prefix}-meter`).style.width = res ? `${(res.prob * 100).toFixed(1)}%` : "0";
  $(`${prefix}-status`).textContent = statusText || "";
  const kv = $(`${prefix}-kv`);
  kv.innerHTML = "";
  if (!feats) return;
  const show = [
    ["drowsy probability", res ? (res.prob * 100).toFixed(1) + "%" : "–"],
    ["PERCLOS80", fmt(feats.perclos80_mean, 3)],
    ["PERCLOS70", fmt(feats.perclos70_mean, 3)],
    ["mean openness", fmt(feats.mean_openness, 3)],
    ["blinks / min", fmt(feats.blink_rate_per_min, 1)],
    ["mean blink (s)", fmt(feats.mean_blink_duration_s, 3)],
    ["closing speed", fmt(feats.mean_closing_speed, 2)],
    ["reopening speed", fmt(feats.mean_reopening_speed, 2)],
    ["long closures / min", fmt(feats.n_long_closures_per_min, 2)],
    ["microsleeps / min", fmt(feats.n_microsleeps_per_min, 2)],
    ["closure time / min", fmt(feats.total_closure_s_per_min, 2)],
    ["tracking coverage", fmt(feats._coverage * 100, 0) + "%"],
  ];
  for (const [k, v] of show) {
    const a = document.createElement("span"); a.textContent = k;
    const b = document.createElement("span"); b.textContent = v;
    kv.append(a, b);
  }
}

function spark(canvasId, rows) {
  const c = $(canvasId); if (!c) return;
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth, h = c.clientHeight;
  c.width = w * dpr; c.height = h * dpr;
  const g = c.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, w, h);
  const css = getComputedStyle(document.body);
  const line = css.getPropertyValue("--line"), accent = css.getPropertyValue("--accent");
  const bad = css.getPropertyValue("--bad"), muted = css.getPropertyValue("--muted");
  if (!rows || rows.length < 2) return;
  const t0 = rows[0].t, t1 = rows[rows.length - 1].t, span = Math.max(1e-6, t1 - t0);
  const X = t => ((t - t0) / span) * (w - 2) + 1;
  const Y = o => h - 4 - o * (h - 10);
  g.strokeStyle = bad; g.setLineDash([3, 3]); g.lineWidth = 1;
  g.beginPath(); g.moveTo(0, Y(CFG.PERCLOS_P80)); g.lineTo(w, Y(CFG.PERCLOS_P80)); g.stroke();
  g.setLineDash([]);
  g.strokeStyle = accent; g.lineWidth = 1.6; g.beginPath();
  let started = false;
  for (const r of rows) {
    if (!Number.isFinite(r.openness)) { started = false; continue; }
    const x = X(r.t), y = Y(r.openness);
    if (!started) { g.moveTo(x, y); started = true; } else g.lineTo(x, y);
  }
  g.stroke();
  g.fillStyle = muted; g.font = "10px ui-monospace,monospace";
  g.fillText("eye openness · dashed line = 80% closed", 2, 11);
  void line;
}

/* ------------------------------------------------------------------- live */
const live = { rows: [], calib: [], base: null, phase: "idle", t0: 0, frames: 0, fps: 0, lastDraw: 0 };

$("start").addEventListener("click", startLive);
$("recal").addEventListener("click", () => {
  Object.assign(live, { rows: [], calib: [], base: null, phase: "calibrate", t0: performance.now() });
});

async function startLive() {
  $("start").disabled = true;
  $("v-status").textContent = "Loading the landmark model.";
  let stream;
  try {
    await getLandmarker();
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false });
  } catch (e) {
    $("v-status").textContent = "Camera unavailable: " + e.message +
      "  ·  Use the Upload video tab instead.";
    $("start").disabled = false; return;
  }
  const v = $("cam");
  v.srcObject = stream; await v.play();
  $("recal").disabled = false;
  Object.assign(live, { rows: [], calib: [], base: null, phase: "calibrate", t0: performance.now() });
  requestAnimationFrame(tick);
}

function tick(now) {
  const v = $("cam");
  if (!v.srcObject) return;
  if (v.readyState >= 2) step(v, now);
  requestAnimationFrame(tick);
}

let lastVideoTime = -1;
function step(v, now) {
  if (v.currentTime === lastVideoTime) return;
  lastVideoTime = v.currentTime;

  const res = landmarker.detectForVideo(v, now);
  const lm = res.faceLandmarks && res.faceLandmarks[0];
  const t = now / 1000;
  live.frames++;
  if (live.frames % 15 === 0) live.fps = 15 / ((now - (live.fpsT0 || now)) / 1000 || 1), live.fpsT0 = now;

  const ear = lm ? earBoth(lm, v.videoWidth, v.videoHeight) : NaN;
  drawOverlay(v, lm);

  if (live.phase === "calibrate") {
    if (Number.isFinite(ear)) live.calib.push(ear);
    const left = CFG.CALIB_SECONDS - (now - live.t0) / 1000;
    if (left > 0) {
      paint("v", null, null,
        `Calibrating · ${left.toFixed(0)} s remaining · ${live.calib.length} frames tracked`);
      $("v-verdict").textContent = "Calibrating";
      $("v-verdict").className = "verdict";
      return;
    }
    const base = baselineFrom(live.calib);
    if (!base) {
      Object.assign(live, { calib: [], t0: now });
      paint("v", null, null,
        "Calibration failed: open and closed measurements were too close to tell apart. " +
        "Check your lighting and hold still. Retrying.");
      return;
    }
    live.base = base; live.phase = "run"; live.rows = [];
    return;
  }

  if (live.phase !== "run") return;
  live.rows.push({ t, ear });
  const cut = t - CFG.WINDOW_S;
  while (live.rows.length && live.rows[0].t < cut) live.rows.shift();

  if (now - live.lastDraw < 400) return;
  live.lastDraw = now;

  if (live.rows.length < 20) { paint("v", null, null, "Building the first window."); return; }
  const feats = windowFeatures(live.rows, live.base);
  if (!feats) { paint("v", null, null, "Face not tracked well enough in this window."); return; }
  const out = predict(feats);
  const secs = Math.min(CFG.WINDOW_S, live.rows[live.rows.length - 1].t - live.rows[0].t);
  paint("v", feats, out, `window ${secs.toFixed(0)} s · ${live.fps.toFixed(0)} fps · baseline span ${live.base.span.toFixed(3)}`);
  spark("v-spark", feats._openness);
}

function drawOverlay(v, lm) {
  const c = $("overlay");
  if (c.width !== v.videoWidth) { c.width = v.videoWidth; c.height = v.videoHeight; }
  const g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  if (!lm) return;
  g.fillStyle = "rgba(124,140,255,.95)";
  for (const idx of [CFG.RIGHT_EYE, CFG.LEFT_EYE]) {
    for (const i of idx) {
      g.beginPath(); g.arc(lm[i].x * c.width, lm[i].y * c.height, 2.4, 0, 7); g.fill();
    }
  }
}

/* ------------------------------------------------------------------- file */
const fileState = { alert: null, target: null };
$("f-alert").addEventListener("change", e => { fileState.alert = e.target.files[0] || null; syncRun(); });
$("f-target").addEventListener("change", e => { fileState.target = e.target.files[0] || null; syncRun(); });
function syncRun() { $("run").disabled = !(fileState.alert && fileState.target); }

$("run").addEventListener("click", scoreFiles);

async function scoreFiles() {
  $("run").disabled = true;
  try {
    paint("f", null, null, "Reading the calibration clip.");
    const a = await scanVideo(fileState.alert, p =>
      paint("f", null, null, `Calibration clip ${Math.round(p * 100)}%`));
    const base = baselineFrom(a.map(r => r.ear));
    if (!base) {
      paint("f", null, null,
        "Could not build a baseline. The face must be tracked for most of the clip, with a few blinks.");
      return;
    }
    paint("f", null, null, "Reading the clip to score.");
    const t = await scanVideo(fileState.target, p =>
      paint("f", null, null, `Clip to score ${Math.round(p * 100)}%`));
    const feats = windowFeatures(t, base);
    if (!feats) { paint("f", null, null, "That clip was not tracked well enough to score."); return; }
    const out = predict(feats);
    paint("f", feats, out,
      `${t.length} frames · ${fmt(feats._duration, 1)} s · baseline open ${base.open.toFixed(3)} · ` +
      `closed ${base.closed.toFixed(3)} · span ${base.span.toFixed(3)}`);
    spark("f-spark", feats._openness);
  } catch (e) {
    paint("f", null, null, "Failed: " + e.message);
  } finally { syncRun(); }
}

/**
 * Decode a video file frame by frame and return [{t, ear}], t in seconds from the first frame.
 * As the Python extractor: a fresh VIDEO-mode landmarker per clip, fed the frame's media time
 * (forced strictly increasing). Playback pauses while each frame is landmarked, so a slow
 * landmarker cannot make the decoder skip frames, which would shorten blinks and drop events.
 */
async function scanVideo(file, onProgress) {
  const lmk = await createLandmarker();
  try {
    return await new Promise((resolve, reject) => {
      const v = document.createElement("video");
      v.muted = true; v.playsInline = true; v.preload = "auto";
      v.src = URL.createObjectURL(file);
      const rows = [];
      let lastTs = -1, t0 = null, done = false;
      const finish = () => {
        if (done) return; done = true;
        URL.revokeObjectURL(v.src); resolve(rows);
      };
      v.addEventListener("error", () => reject(new Error("could not decode that video")));
      v.addEventListener("loadedmetadata", () => { v.currentTime = 0; v.play().catch(reject); });
      const grab = (_now, meta) => {
        v.pause();
        const mt = meta ? meta.mediaTime : v.currentTime;
        if (t0 === null) t0 = mt;
        const ts = Math.max(lastTs + 1, Math.round((mt - t0) * 1000));
        lastTs = ts;
        const lm = lmk.detectForVideo(v, ts)?.faceLandmarks?.[0];
        rows.push({ t: mt - t0, ear: lm ? earBoth(lm, v.videoWidth, v.videoHeight) : NaN });
        if (onProgress && v.duration) onProgress(Math.min(1, mt / v.duration));
        if (v.ended) return finish();
        v.requestVideoFrameCallback(grab);
        v.play().catch(reject);
      };
      v.addEventListener("playing", () => v.requestVideoFrameCallback(grab), { once: true });
      v.addEventListener("ended", finish);
    });
  } finally { lmk.close(); }
}

/* --------------------------------------------------------------- examples */
// Generated clips: SDXL identities (people who do not exist) animated by LivePortrait.
// No dataset frame. Same identity in all three, so one calibration clip serves both.
const EXAMPLES = [
  { label: "Example: alert driver", calib: "assets/examples/syn02_calibration_alert.mp4",
    target: "assets/examples/syn02_score_alert.mp4" },
  { label: "Example: drowsy driver", calib: "assets/examples/syn02_calibration_alert.mp4",
    target: "assets/examples/syn02_score_drowsy.mp4" },
];

async function asFile(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url} failed to load (${r.status})`);
  return new File([await r.blob()], url.split("/").pop(), { type: "video/mp4" });
}

{
  const box = $("examples");
  const p = document.createElement("p");
  p.className = "note";
  p.textContent = "No clips of your own? Each example pairs a calibration clip with a clip to " +
    "score. Every face is generated; no dataset participant appears.";
  const row = document.createElement("div");
  row.className = "row";
  for (const ex of EXAMPLES) {
    const b = document.createElement("button");
    b.className = "ghost"; b.textContent = ex.label;
    b.addEventListener("click", async () => {
      for (const x of row.querySelectorAll("button")) x.disabled = true;
      try {
        paint("f", null, null, "Loading the example clips.");
        [fileState.alert, fileState.target] = await Promise.all([asFile(ex.calib), asFile(ex.target)]);
        $("f-alert").value = ""; $("f-target").value = "";
        await scoreFiles();
      } catch (e) {
        paint("f", null, null, "Failed: " + e.message);
      } finally { for (const x of row.querySelectorAll("button")) x.disabled = false; }
    });
    row.append(b);
  }
  box.append(p, row);
}

/* ------------------------------------------------------------------- boot */
(async () => {
  try {
    await loadModel();
    const m = modelMeta() || {};
    if (m.auc) $("b-auc").textContent = m.auc.toFixed(3);
    if (m.far) $("b-far").textContent = (m.far * 100).toFixed(1) + "%";
    if (m.recall) $("b-rec").textContent = (m.recall * 100).toFixed(1) + "%";
    if (m.repo_url) $("foot-link").innerHTML =
      ` · <a href="${m.repo_url}">Code and full report</a>`;
    void featureOrder();
  } catch (e) {
    $("v-status").textContent = "Model failed to load: " + e.message;
  }
})();
