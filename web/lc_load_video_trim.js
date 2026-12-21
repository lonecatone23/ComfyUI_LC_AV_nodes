/**
 * LC Load Video: a bar with a start and a finish handle, and the two frames they land on under it.
 *  - No run needed: the length comes from /lc_av/video_size, the pictures from /lc_av/video_frame.
 *  - Dragging writes start_time / end_time (seconds). The finish handle at the far right writes 0 (= the end of the video).
 *  - The bar lives in the browser only, so the node's saved values stay path, audio_only, start_time, end_time, fit_to_model,
 *    selection. selection "mark" paints the range amber: the whole video goes out, the range only travels on.
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const BAR = 30; // bar height, px
const PIC = 120; // picture height, px
const TOTAL = BAR + PIC + 48; // bar, pictures, their labels, the summary line and the gaps
const W = (node, name) => (node.widgets || []).find((w) => w.name === name);
// the same table as MODELS in lc_load_video.py: frame rate, length step, length offset
const MODELS = { "MiniMax H3 (24 fps)": [24, 17, 5], "Wan 2.2 (16 fps)": [16, 4, 1], "Wan 2.2 5B (24 fps)": [24, 4, 1], "LTX (24 fps)": [24, 8, 1] };
const num = (v) => (Number.isFinite(Number(v)) ? Number(v) : 0);

function fmt(sec) {
  const t = Math.max(0, Math.round(sec * 100) / 100);
  return `${Math.floor(t / 60)}:${(t % 60).toFixed(2).padStart(5, "0")}`;
}

/** Seconds on the bar. The last frame starts one frame before the end, so the finish picture is taken there. */
function range(node) {
  const { duration: total = 0, fps = 24 } = node._lcTrim?.info || {};
  let a = Math.min(num(W(node, "start_time")?.value), total);
  let b = num(W(node, "end_time")?.value);
  if (b <= 0 || b > total) b = total;
  if (a > b) [a, b] = [b, a];
  return { a, b, total, fps, last: Math.max(a, b - 1 / fps) };
}

function setTime(node, name, sec) {
  const w = W(node, name);
  if (!w) return;
  w.value = Math.round(sec * 100) / 100;
  w.callback?.(w.value);
  node.setDirtyCanvas?.(true, true);
}

/** One picture at a time per side: while one loads, only the newest position waits. */
function picture(node, side, sec) {
  const t = node._lcTrim;
  const s = t.pics[side];
  const url = api.apiURL(`/lc_av/video_frame?${new URLSearchParams({ path: t.path, t: sec.toFixed(3) })}`);
  if (s.url === url) return;
  s.url = url;
  if (s.busy) return;
  s.busy = true;
  const img = new Image();
  const next = () => {
    s.busy = false;
    if (s.url === url) return;
    s.url = "";
    draw(node);
  };
  img.onload = () => {
    if (t.path && url.includes(new URLSearchParams({ path: t.path }).toString())) s.img.src = url;
    next();
  };
  img.onerror = next;
  img.src = url;
}

function draw(node) {
  const t = node._lcTrim;
  if (!t) return;
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(10, t.canvas.clientWidth);
  if (t.canvas.width !== Math.round(w * dpr) || t.canvas.height !== Math.round(BAR * dpr)) {
    t.canvas.width = Math.round(w * dpr);
    t.canvas.height = Math.round(BAR * dpr);
  }
  const ctx = t.canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#0d2f40";
  ctx.fillRect(0, 0, w, BAR);
  const { a, b, total, last } = range(node);
  const ready = total > 0;
  for (const s of Object.values(t.pics)) s.img.style.visibility = ready ? "visible" : "hidden";
  if (!ready) {
    t.sum.textContent = t.note || "Pick a video to see it here";
    t.pics.a.label.textContent = "Start";
    t.pics.b.label.textContent = "Finish";
    return;
  }
  const xa = (a / total) * w;
  const xb = (b / total) * w;
  const mark = W(node, "selection")?.value === "mark";
  ctx.fillStyle = mark ? "#b3862b" : "#2b86b3";
  ctx.fillRect(xa, 0, xb - xa, BAR);
  // a tick per second, or per 5 / 10 / 30 / 60 s on a longer video
  const step = [1, 5, 10, 30, 60, 300, 600].find((s) => (s / total) * w >= 8) || 1800;
  ctx.fillStyle = "rgba(255,255,255,0.25)";
  for (let s = step; s < total; s += step) ctx.fillRect((s / total) * w, BAR - 7, 1, 7);
  ctx.fillStyle = "#fff";
  ctx.fillRect(Math.min(w - 6, Math.max(0, xa - 3)), 0, 6, BAR);
  ctx.fillRect(Math.min(w - 6, Math.max(0, xb - 3)), 0, 6, BAR);
  t.pics.a.label.textContent = `Start ${fmt(a)}`;
  t.pics.b.label.textContent = `Finish ${fmt(b)}`;
  const m = MODELS[W(node, "fit_to_model")?.value];
  const span = mark ? total : b - a; // mark: the whole video goes out
  const n = m && m[1] * Math.max(0, Math.round((span * m[0] - m[2]) / m[1])) + m[2];
  t.sum.textContent = mark
    ? `Marked ${(b - a).toFixed(2)} s · whole ${total.toFixed(2)} s goes out` + (m ? ` (${n} frames at ${m[0]} fps)` : "")
    : `${(b - a).toFixed(2)} s of ${total.toFixed(2)} s` + (m ? ` → ${n} frames at ${m[0]} fps` : "");
  picture(node, "a", a);
  picture(node, "b", last);
}

/** The project name: its own widget, or the box wired into it (a primitive or a text node). */
function projectOf(node) {
  const inp = (node.inputs || []).find((i) => i.name === "project");
  if (inp?.link != null) {
    const link = node.graph?.links?.[inp.link] ?? node.graph?.links?.get?.(inp.link);
    const src = link && node.graph.getNodeById(link.origin_id);
    if (src?.type === "LCH3Project") {
      // the project picker: a picked project, or with ➕ new project the name typed under it
      const pick = String(src.widgets?.find((x) => x.name === "project")?.value || "");
      if (pick.startsWith("📂")) return ""; // 📂 No project: the path box alone
      const name = pick.startsWith("➕") ? src.widgets?.find((x) => x.name === "new_name")?.value : pick;
      return String(name || "").trim();
    }
    const w = src?.widgets?.find((x) => typeof x.value === "string");
    return String(w?.value || "").trim();
  }
  return String(W(node, "project")?.value || "").trim();
}

/** The path widget, or with it blank the project's newest movie. */
async function showPath(node) {
  const typed = String(W(node, "path")?.value || "").trim();
  const project = typed ? "" : projectOf(node);
  if (!project) return setVideo(node, typed);
  try {
    const j = await api.fetchApi(`/lc_av/project_movie?${new URLSearchParams({ project })}`).then((r) => r.json());
    return setVideo(node, j.path || "");
  } catch {
    return setVideo(node, "");
  }
}

async function setVideo(node, path) {
  const t = node._lcTrim;
  const p = String(path || "").trim();
  if (!t || t.path === p) return;
  t.path = p;
  t.info = null;
  t.note = p ? "Reading the video..." : "";
  for (const s of Object.values(t.pics)) s.url = "";
  draw(node);
  if (!p) return;
  let info = null;
  try {
    const r = await api.fetchApi(`/lc_av/video_size?${new URLSearchParams({ path: p })}`);
    if (r.ok) info = await r.json();
  } catch {
    /* shown as the note below */
  }
  if (t.path !== p) return; // another video was picked while this one loaded
  t.info = info?.duration > 0 ? info : null;
  t.note = t.info ? "" : "Can't read this video (it must be in ComfyUI's input or output folder)";
  draw(node);
}

function build(node) {
  const wrap = document.createElement("div");
  wrap.style.cssText = "width:100%;box-sizing:border-box;padding-top:4px;user-select:none;font:11px/14px sans-serif;color:#dff;";
  const canvas = document.createElement("canvas");
  canvas.style.cssText = `width:100%;height:${BAR}px;display:block;border-radius:6px;cursor:ew-resize;touch-action:none;`;
  const row = document.createElement("div");
  row.style.cssText = "display:flex;gap:6px;margin-top:6px;";
  const pics = {};
  for (const [side, name] of [["a", "Start"], ["b", "Finish"]]) {
    const box = document.createElement("div");
    box.style.cssText = "flex:1 1 0;min-width:0;text-align:center;";
    const img = document.createElement("img");
    img.draggable = false;
    img.alt = `${name} frame`;
    img.style.cssText = `width:100%;height:${PIC}px;object-fit:contain;background:#0008;border-radius:4px;display:block;`;
    const label = document.createElement("div");
    label.style.cssText = "height:14px;white-space:nowrap;overflow:hidden;";
    box.append(img, label);
    row.append(box);
    pics[side] = { img, label, url: "", busy: false };
  }
  const sum = document.createElement("div");
  sum.style.cssText = "height:14px;text-align:center;opacity:.8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;";
  wrap.append(canvas, row, sum);
  const w = node.addDOMWidget("lc_trim", "lc_trim", wrap, { serialize: false, hideOnZoom: false, getValue: () => "", setValue() {}, getMinHeight: () => TOTAL, getMaxHeight: () => TOTAL });
  w.serialize = false;
  w.computeSize = (width) => [Math.max(220, width || 300), TOTAL];
  node._lcTrim = { canvas, pics, sum, path: "", info: null, note: "" };

  canvas.addEventListener("pointerdown", (ev) => {
    const { a, b, total, fps } = range(node);
    if (!(total > 0) || ev.button) return;
    ev.preventDefault();
    ev.stopPropagation();
    const rect = canvas.getBoundingClientRect();
    const at = (e) => Math.min(1, Math.max(0, (e.clientX - rect.left) / Math.max(1, rect.width))) * total;
    const t0 = at(ev);
    const left = Math.abs(t0 - a) === Math.abs(t0 - b) ? t0 < a : Math.abs(t0 - a) < Math.abs(t0 - b); // the nearer handle
    canvas.setPointerCapture(ev.pointerId);
    const move = (e) => {
      const r = range(node);
      const t = at(e);
      if (left) setTime(node, "start_time", Math.min(t, r.b - 1 / fps));
      else setTime(node, "end_time", t >= total - 0.5 / fps ? 0 : Math.max(t, r.a + 1 / fps));
    };
    const up = () => {
      canvas.removeEventListener("pointermove", move);
      canvas.removeEventListener("pointerup", up);
      canvas.removeEventListener("pointercancel", up);
    };
    canvas.addEventListener("pointermove", move);
    canvas.addEventListener("pointerup", up);
    canvas.addEventListener("pointercancel", up);
    move(ev);
  });
  new ResizeObserver(() => draw(node)).observe(canvas);
}

app.registerExtension({
  name: "LC.LoadVideo.Trim",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "LCLoadVideo" || !nodeData.input?.optional?.start_time) return; // the server still runs the older node
    const proto = nodeType.prototype;
    const created = proto.onNodeCreated;
    proto.onNodeCreated = function () {
      const r = created?.apply(this, arguments);
      build(this);
      // a project box wired into project: follow it when its text changes (the path box blank). A timer, not a draw
      // hook: Nodes 2.0 doesn't draw through LiteGraph
      this._lcProjTimer = setInterval(() => {
        if (!this.graph) return clearInterval(this._lcProjTimer);
        const pr = String(W(this, "path")?.value || "").trim() ? "" : projectOf(this);
        if (pr !== (this._lcProj ?? pr)) showPath(this);
        this._lcProj = pr;
      }, 800);
      const removed = this.onRemoved;
      this.onRemoved = function () {
        clearInterval(this._lcProjTimer);
        return removed?.apply(this, arguments);
      };
      for (const name of ["path", "start_time", "end_time", "fit_to_model", "selection", "project"]) {
        const w = W(this, name);
        if (!w) continue;
        const prev = w.callback;
        w.callback = (...args) => {
          const out = prev?.apply(w, args);
          if (name === "path" && String(w.value || "").trim() !== this._lcTrim.path) {
            if (this._lcTrim.info && String(w.value || "").trim()) {
              // another video: the old cut means nothing on it
              for (const n of ["start_time", "end_time"]) if (W(this, n)) W(this, n).value = 0;
            }
            showPath(this);
          } else if (name === "project") showPath(this);
          else draw(this);
          return out;
        };
      }
      return r;
    };
    const configured = proto.onConfigure;
    proto.onConfigure = function () {
      const r = configured?.apply(this, arguments);
      setTimeout(() => showPath(this), 0); // after the whole graph is in: a wired project box has to exist
      return r;
    };
    const executed = proto.onExecuted;
    proto.onExecuted = function (message) {
      const r = executed?.apply(this, arguments);
      const p = message?.lc_video?.[0]?.path;
      if (p && ((this.inputs || []).some((i) => i.name === "path" && i.link != null) || !String(W(this, "path")?.value || "").trim()))
        setVideo(this, p); // the path came in through a wire, or from the project
      return r;
    };
  },
});
