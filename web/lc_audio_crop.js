/**
 * LC Audio Crop: after a run, the whole incoming audio as a waveform with start / end handles, and a preview of the cut.
 *
 * The node sends ui lc_full (a temp WAV of its input), lc_full_dur (seconds) and lc_peaks (the waveform). Dragging a
 * handle writes start_time / end_time as M:SS.ss; the next run reruns only this node (the audio above is cached).
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_CLASS = "LCAudioCrop";
const H = 56; // waveform height, px

const widget = (node, name) => (node.widgets || []).find((w) => w.name === name);

function parseTime(text) {
  const s = String(text ?? "").trim();
  if (!s) return 0;
  const parts = s.split(":").map(Number);
  if (parts.some((x) => !Number.isFinite(x))) return 0;
  return parts.reduce((acc, x) => acc * 60 + x, 0);
}

function fmtTime(sec) {
  const t = Math.max(0, Math.round(sec * 100) / 100);
  const h = Math.floor(t / 3600);
  const m = Math.floor((t % 3600) / 60);
  const s = (t % 60).toFixed(2).padStart(5, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${s}` : `${m}:${s}`;
}

function range(node) {
  const total = node._lcCropDur || 0;
  let a = parseTime(widget(node, "start_time")?.value);
  let b = parseTime(widget(node, "end_time")?.value);
  if (b <= 0) b = total;
  if (total > 0) {
    a = Math.min(a, total);
    b = Math.min(b, total);
  }
  if (b < a) [a, b] = [b, a];
  return { a, b, total };
}

function setTime(node, name, sec) {
  const w = widget(node, name);
  if (!w) return;
  w.value = fmtTime(sec);
  try {
    w.callback?.(w.value);
  } catch (_) {}
  node.setDirtyCanvas?.(true, true);
}

function stop(node) {
  if (node._lcCropRaf) cancelAnimationFrame(node._lcCropRaf);
  node._lcCropRaf = 0;
  if (node._lcCropPlayer) {
    try {
      node._lcCropPlayer.pause();
    } catch (_) {}
  }
  draw(node);
}

function tick(node) {
  const p = node._lcCropPlayer;
  if (!p) return;
  const { a, b } = range(node);
  if (p.currentTime >= b - 0.02 || p.ended) {
    p.pause();
    p.currentTime = a;
    stop(node);
    return;
  }
  draw(node);
  if (!p.paused) node._lcCropRaf = requestAnimationFrame(() => tick(node));
}

function toggle(node) {
  const f = node._lcCropFile;
  if (!f) return;
  const url = api.apiURL(`/view?${new URLSearchParams({ filename: f.filename, type: f.type || "temp", subfolder: f.subfolder || "" })}`);
  let p = node._lcCropPlayer;
  if (p && !p.paused) {
    stop(node);
    return;
  }
  if (!p || p._lcUrl !== url) {
    if (p) p.pause();
    p = new Audio(url);
    p._lcUrl = url;
    node._lcCropPlayer = p;
  }
  const { a, b } = range(node);
  const go = () => {
    if (p.currentTime < a || p.currentTime >= b - 0.02) p.currentTime = a;
    p.play()?.catch((e) => console.warn("[LC Audio Crop] preview failed", e));
    node._lcCropRaf = requestAnimationFrame(() => tick(node));
  };
  if (p.readyState >= 1) go();
  else p.addEventListener("loadedmetadata", go, { once: true });
}

function draw(node) {
  const ui = node._lcCropUi;
  if (!ui) return;
  const { canvas, label } = ui;
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(10, canvas.clientWidth);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(H * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, H);
  ctx.fillStyle = "#123030";
  ctx.fillRect(0, 0, w, H);
  const peaks = node._lcCropPeaks || [];
  const { a, b, total } = range(node);
  if (!peaks.length || !(total > 0)) {
    label.textContent = "Run once to see the audio here";
    return;
  }
  const xa = (a / total) * w;
  const xb = (b / total) * w;
  ctx.fillStyle = "rgba(110,200,200,0.18)";
  ctx.fillRect(xa, 0, xb - xa, H);
  const col = w / peaks.length;
  for (let i = 0; i < peaks.length; i++) {
    const x = i * col;
    const amp = peaks[i] * (H / 2 - 3);
    ctx.fillStyle = x + col >= xa && x <= xb ? "#6ec8c8" : "#3c6a6a";
    ctx.fillRect(x, H / 2 - amp, Math.max(1, col - 0.5), amp * 2 || 1);
  }
  for (const x of [xa, xb]) {
    ctx.fillStyle = "#dff";
    ctx.fillRect(x - 2, 0, 4, H);
  }
  const p = node._lcCropPlayer;
  if (p && !p.paused) {
    ctx.fillStyle = "#fff";
    ctx.fillRect((p.currentTime / total) * w - 1, 0, 2, H);
  }
  label.textContent = `${fmtTime(a)} – ${fmtTime(b)}  (${fmtTime(b - a)} of ${fmtTime(total)})`;
}

function build(node) {
  const wrap = document.createElement("div");
  wrap.style.cssText = "width:100%;box-sizing:border-box;padding-top:4px;user-select:none;";
  const canvas = document.createElement("canvas");
  canvas.style.cssText = `width:100%;height:${H}px;display:block;border-radius:6px;cursor:pointer;touch-action:none;`;
  const label = document.createElement("div");
  // one line only (the widget's height counts one): trimmed with … when the node is narrow
  label.style.cssText =
    "font:10px sans-serif;line-height:14px;height:14px;color:#cfe;opacity:0.9;margin-top:3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;";
  wrap.append(canvas, label);
  const w = node.addDOMWidget("lc_crop_wave", "lc_crop_wave", wrap, { serialize: false, hideOnZoom: false, getValue: () => "", setValue() {} });
  w.computeSize = (width) => [Math.max(180, width || 300), H + 34]; // waveform + one label line + a gap above the button
  node._lcCropUi = { canvas, label };

  // drag the nearer handle; a click away from both moves the playhead
  canvas.addEventListener("pointerdown", (ev) => {
    const { a, b, total } = range(node);
    if (!(total > 0)) return;
    ev.preventDefault();
    ev.stopPropagation();
    const rect = canvas.getBoundingClientRect();
    const at = (e) => Math.min(1, Math.max(0, (e.clientX - rect.left) / Math.max(1, rect.width))) * total;
    const t0 = at(ev);
    const px = (s) => (s / total) * rect.width;
    const da = Math.abs(px(t0) - px(a));
    const db = Math.abs(px(t0) - px(b));
    const which = Math.min(da, db) <= 10 ? (da <= db ? "start_time" : "end_time") : null;
    if (!which) {
      const p = node._lcCropPlayer;
      if (p) p.currentTime = Math.min(b, Math.max(a, t0));
      draw(node);
      return;
    }
    canvas.setPointerCapture(ev.pointerId);
    const move = (e) => {
      const t = at(e);
      const r = range(node);
      if (which === "start_time") setTime(node, "start_time", Math.min(t, r.b));
      else setTime(node, "end_time", Math.max(t, r.a));
      draw(node);
    };
    const up = () => {
      canvas.removeEventListener("pointermove", move);
      canvas.removeEventListener("pointerup", up);
    };
    canvas.addEventListener("pointermove", move);
    canvas.addEventListener("pointerup", up);
  });
  new ResizeObserver(() => draw(node)).observe(canvas);
}

app.registerExtension({
  name: "LC.AV.AudioCrop",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE_CLASS) return;

    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = created?.apply(this, arguments);
      build(this);
      for (const name of ["start_time", "end_time"]) {
        const w = widget(this, name);
        if (!w) continue;
        const prev = w.callback;
        w.callback = (...args) => {
          draw(this);
          return prev?.apply(w, args);
        };
      }
      const btn = this.addWidget("button", "preview / pause", null, () => toggle(this), { serialize: false });
      if (btn) btn.serialize = false; // not in widgets_values: saved workflows keep their layout
      draw(this);
      return r;
    };

    const executed = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      const r = executed?.apply(this, arguments);
      if (Array.isArray(message?.lc_full) && message.lc_full[0]) {
        this._lcCropFile = message.lc_full[0];
        this._lcCropDur = Number(message.lc_full_dur?.[0]) || 0;
        this._lcCropPeaks = message.lc_peaks?.[0] || [];
        if (this._lcCropPlayer) {
          this._lcCropPlayer.pause();
          this._lcCropPlayer = null;
        }
        draw(this);
      }
      return r;
    };

    const removed = nodeType.prototype.onRemoved;
    nodeType.prototype.onRemoved = function () {
      stop(this);
      return removed?.apply(this, arguments);
    };
  },
});
