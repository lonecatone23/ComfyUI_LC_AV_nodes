/**
 * LC H3 Story: the whole movie on one node. Project row, look, cast cards, place cards and shot cards, all real HTML
 * in one addDOMWidget (works on the classic canvas and in Nodes 2.0). The data lives in the hidden `story` STRING
 * widget as JSON. Pictures load like Load Image: click the slot to pick from input/ or output/ (or upload), or drop a
 * file or a picture from the canvas onto it. "H3 gets" on each shot shows the exact text the Segment sends, built by
 * the server from the card (POST /lc_h3/story/preview).
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { withQueueLock, submitChecked, makesShots, waitForJob, runningIds, everyNode, queuedRedos } from "./lc_h3_queue.js";
import { makingNow, setMaking } from "./lc_h3_making.js";

const NODE = "LCH3Story";
const MIN_W = 620;
const MAX_AUTO = 900;
const MIN_PANEL = 200;
const FRAMINGS = ["wide shot", "side view", "two-shot", "medium shot", "close-up", "extreme close-up", "over the shoulder", "from behind", "custom"];
const MOVES = ["still", "slow push-in", "slow pull back", "pan", "tracking", "orbit", "handheld"];
const WHO = ["woman", "man", "girl", "boy", "person", "cat", "dog"];

const CSS = `
.lcst{font:12px Arial,sans-serif;color:#ddd;box-sizing:border-box;padding:8px;display:flex;flex-direction:column;gap:10px;background:#0a0a0a;min-height:100%}
.lcst-part{border:1px solid #1a5a7a;border-radius:8px;background:#0f0f0f;overflow:hidden}
.lcst-pb{padding:8px;display:flex;flex-direction:column;gap:6px}
.lcst-part.min .lcst-pb{display:none}
.lcst-part:not(.lcst-top) .lcst-h{cursor:pointer;user-select:none}
.lcst-fold{width:10px;color:#9fd3ff}
.lcst-menu{position:fixed;z-index:10001;min-width:200px;max-height:320px;overflow:auto;background:#1b1f24;border:1px solid #3a4250;border-radius:6px;box-shadow:0 10px 30px #0009;padding:4px;font:12px Arial,sans-serif;color:#ddd;display:flex;flex-direction:column;gap:4px}
.lcst-menu .it{padding:5px 8px;border-radius:4px;cursor:pointer}
.lcst-menu .it:hover{background:#2b3542}
.lcst-menu .it.on{color:#eb4}
.lcst-top{padding:8px;display:flex;flex-direction:column;gap:6px;background:linear-gradient(180deg,#10232c,#0f0f0f);position:sticky;top:0;z-index:5;box-shadow:0 6px 12px #000c}
.lcst-min .lcst-sum{flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:#bbb}
.lcst *{box-sizing:border-box}
.lcst-h{font-weight:700;font-size:13px;color:#fff;display:flex;align-items:center;gap:6px;padding:6px 10px;background:linear-gradient(90deg,#1a5a7a,#123f56 70%,#0f0f0f);letter-spacing:.3px}
.lcst-h .lcst-tip{color:#bfe3f2}
.lcst-h .lcst-b{background:#0d2f3f;border-color:#2a7aa0}
.lcst-h span{flex:1}
.lcst input,.lcst select,.lcst textarea{background:#060606;color:#e6e6e6;border:1px solid #2a2a2a;border-radius:5px;padding:4px 6px;font:12px Arial,sans-serif;min-width:0}
.lcst input:focus,.lcst select:focus,.lcst textarea:focus{outline:none;border-color:#2a8ab5;box-shadow:0 0 0 1px #1a5a7a}
.lcst textarea{resize:vertical;width:100%}
.lcst-row{display:flex;gap:4px;align-items:center}
.lcst-whos{flex-wrap:wrap}
.lcst-who{display:inline-flex;align-items:center;gap:4px;border:1px solid #2a2a2a;border-radius:5px;padding:2px 6px;background:#0c0c0c;color:#888}
.lcst-who.on{border-color:#2a7aa0;background:#0d2230;color:#fff}
.lcst-who label{display:inline-flex;align-items:center;gap:4px;cursor:pointer;white-space:nowrap}
.lcst-who input{margin:0;accent-color:#2a8ab5}
.lcst-who select{max-width:150px;padding:2px 4px}
.lcst-col{display:flex;flex-direction:column;gap:4px;flex:1;min-width:0}
.lcst-card{border:1px solid #232323;border-left:3px solid #1a5a7a;border-radius:6px;padding:7px;display:flex;flex-direction:column;gap:5px;background:#151515}
.lcst-card.lcst-ear{border-color:#6b5316;border-left-color:#eb4;margin-left:16px}
.lcst-card.lcst-ear>.lcst-row>.lcst-n:first-child,.lcst-tile.ear .th b{background:#eb4;color:#111}
.lcst-earband{background:#3a2d0a;color:#fd8;border-radius:4px;padding:3px 7px;font-weight:700}
.lcst-card.lcst-new{animation:lcst-pulse 1s ease-in-out 5}
@keyframes lcst-pulse{50%{border-color:#eb4;box-shadow:0 0 0 3px #eb4}}
.lcst-pc{flex-direction:row;align-items:flex-start;gap:6px}
.lcst-n{font-weight:700;color:#6cc4e6;white-space:nowrap}
.lcst-card>.lcst-row>.lcst-n:first-child{background:#1a5a7a;color:#fff;border-radius:10px;min-width:22px;text-align:center;padding:1px 6px}
.lcst-b{background:#1a1a1a;color:#d6d6d6;border:1px solid #333;border-radius:5px;cursor:pointer;padding:3px 8px;font:12px Arial,sans-serif;white-space:nowrap}
.lcst-b:hover{background:#12384a;border-color:#2a7aa0;color:#fff}
.lcst-b.pri{background:#1a5a7a;border-color:#2a7aa0;color:#fff}
.lcst-b.pri:hover{background:#23759c}
.lcst-b[data-del],.lcst-b[data-bx]{color:#ff5c5c}
.lcst-b[data-del] svg,.lcst-b[data-bx] svg{width:12px;height:12px;vertical-align:middle}
.lcst-b:disabled{opacity:.3;cursor:default}
.lcst-add{width:100%;padding:5px;background:transparent;border:1px dashed #1a5a7a;color:#6cc4e6}
.lcst-add:hover{background:#0d2f3f}
.lcst-slot{width:84px;height:84px;flex:0 0 84px;border:1px dashed #2f4f5c;border-radius:6px;background:#080808 center/cover no-repeat;cursor:pointer;display:flex;align-items:center;justify-content:center;color:#777;font-size:11px;text-align:center;position:relative}
.lcst-slot.drop{border-color:#eb4;background-color:#3a3220}
.lcst-slot .x{position:absolute;top:1px;right:1px;background:#000a;border:none;color:#ddd;border-radius:3px;cursor:pointer;font-size:11px;padding:0 4px;display:none}
.lcst-slot:hover .x{display:block}
.lcst-slot .x.cr{right:auto;left:1px}
.lcst-slot .mk,.lcst-slot .un{position:absolute;bottom:1px;background:#000a;border:none;color:#ddd;border-radius:3px;cursor:pointer;font-size:11px;padding:0 4px;display:none}
.lcst-slot .mk{right:1px}
.lcst-slot .un{left:1px}
.lcst-slot:hover .mk,.lcst-slot:hover .un{display:block}
.lcst-crop{position:fixed;inset:5% 8%;background:#202020;border:1px solid #555;border-radius:8px;z-index:10000;display:flex;flex-direction:column;gap:8px;padding:8px;font:12px Arial,sans-serif;color:#ddd;box-shadow:0 10px 40px #000}
.lcst-crop .on{background:#3a3220;border-color:#eb4;color:#eb4}
.lcst-crop-stage{position:relative;flex:1;min-height:0;display:flex;align-items:center;justify-content:center}
.lcst-crop-wrap{position:relative;display:inline-block;line-height:0}
.lcst-crop-wrap img{max-width:80vw;max-height:76vh;display:block;user-select:none}
.lcst-crop-box{position:absolute;box-shadow:0 0 0 9999px #000a;border:1px solid #eb4;cursor:move;touch-action:none}
.lcst-crop-box i{position:absolute;width:12px;height:12px;background:#eb4;border-radius:2px;margin:-6px 0 0 -6px}
.lcst-crop-box i[data-h=nw]{left:0;top:0;cursor:nwse-resize}.lcst-crop-box i[data-h=n]{left:50%;top:0;cursor:ns-resize}
.lcst-crop-box i[data-h=ne]{left:100%;top:0;cursor:nesw-resize}.lcst-crop-box i[data-h=e]{left:100%;top:50%;cursor:ew-resize}
.lcst-crop-box i[data-h=se]{left:100%;top:100%;cursor:nwse-resize}.lcst-crop-box i[data-h=s]{left:50%;top:100%;cursor:ns-resize}
.lcst-crop-box i[data-h=sw]{left:0;top:100%;cursor:nesw-resize}.lcst-crop-box i[data-h=w]{left:0;top:50%;cursor:ew-resize}
.lcst-anch{display:flex;gap:4px;flex-wrap:wrap;align-items:center}
.lcst-anch .lcst-slot{width:52px;height:52px;flex-basis:52px}
.lcst-tip{font-size:11px;color:#8a9aa2}
.lcst-warn{font-size:11px;color:#ffd860}
.lcst-stop{font-size:11px;color:#ff8c8c}
.lcst-sec{width:62px}
.lcst-pv summary{cursor:pointer;color:#6cc4e6;font-size:11px}
.lcst-pv summary .lcst-b{margin-left:6px;padding:0 6px}
.lcst-pvh{color:#6cc4e6;font-size:11px;margin:5px 0 2px}
.lcst-pvh b{color:#ffd860}
.lcst-pv textarea{width:100%;box-sizing:border-box;min-height:150px;resize:vertical;background:#050505;color:#e8e8e8;border:1px solid #ffd860;border-radius:4px;padding:5px;font:11px Consolas,monospace}
.lcst-pv pre{white-space:pre-wrap;background:#050505;border:1px solid #1d3a47;border-radius:4px;padding:5px;margin:3px 0 0;font:11px Consolas,monospace;color:#cfcfcf}
.lcst-status{font-size:11px;color:#9fd3ff;flex:1;text-align:right;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.lcst-pick{position:fixed;inset:6% 10%;background:#202020;border:1px solid #555;border-radius:8px;z-index:10000;display:flex;flex-direction:column;font:12px Arial,sans-serif;color:#ddd;box-shadow:0 10px 40px #000}
.lcst-pick-top{display:flex;gap:6px;padding:8px;border-bottom:1px solid #333;align-items:center}
.lcst-pick-grid{flex:1;overflow:auto;display:grid;grid-template-columns:repeat(auto-fill,minmax(120px,1fr));gap:6px;padding:8px}
.lcst-pick-grid div{aspect-ratio:1;background:#111 center/cover no-repeat;border-radius:4px;cursor:pointer;border:2px solid transparent;position:relative}
.lcst-pick-grid div:hover{border-color:#eb4}
.lcst-pick-grid span{position:absolute;bottom:0;left:0;right:0;background:#000a;font-size:10px;padding:1px 3px;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
.lcst-pick .on{background:#3a3220;border-color:#eb4;color:#eb4}
.lcst-slot.pano{width:84px;height:42px;flex-basis:auto}
.lcst-board{display:flex;gap:6px;overflow-x:auto;padding-bottom:4px}
.lcst-tile{flex:0 0 132px;border:1px solid #262626;border-radius:6px;background:#111;padding:3px;display:flex;flex-direction:column;gap:3px}
.lcst-tile .th{height:70px;border-radius:3px;background:#111 center/cover no-repeat;position:relative;cursor:pointer;display:flex;align-items:center;justify-content:center;color:#666;font-size:11px}
.lcst-tile .th b{position:absolute;top:2px;left:3px;background:#1a5a7a;color:#fff;border-radius:3px;padding:0 4px;font-size:11px}
.lcst-tile .st{position:absolute;bottom:2px;left:3px;right:3px;background:#000b;border-radius:3px;padding:0 3px;font-size:10px;color:#ddd;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;text-align:left}
.lcst-tile .lcst-row{gap:2px;justify-content:space-between}
.lcst-tile .us{font-size:10px;line-height:13px;color:#9a9a9a;max-height:39px;overflow:hidden;cursor:help}
.lcst-tile .us span{white-space:nowrap}
.lcst-tile .us b{white-space:nowrap;color:#ff8a65}
.lcst-tile .lcst-b{padding:1px 5px;font-size:11px}
.lcst-tile.chg{border-color:#c9a227}
.lcst-tile.lck{border-color:#5a8fd8}
.lcst-play{position:fixed;inset:8% 12%;background:#181818;border:1px solid #555;border-radius:8px;z-index:10000;display:flex;flex-direction:column;gap:6px;padding:8px;font:12px Arial,sans-serif;color:#ddd;box-shadow:0 10px 40px #000}
.lcst-play video{flex:1;min-height:0;width:100%;background:#000;border-radius:4px}
.lcst-play .tks{display:flex;gap:6px;overflow-x:auto;flex:0 0 auto;padding-bottom:4px}
.lcst-play .tk{flex:0 0 190px;background:#222;border:1px solid #444;border-radius:5px;padding:4px;display:flex;flex-direction:column;gap:3px;cursor:pointer}
.lcst-play .tk.sel{border-color:#eb4}
.lcst-play .tk .th{height:100px;background:#111 center/cover;border-radius:3px}
.lcst-play .tk .in{font-size:11px;line-height:15px;color:#bbb}
.lcst-play .tk .in b{color:#fff}
.lcst-play .tk .live{color:#5fd38a}
.lcst-slot.sm{width:54px;height:30px;flex:0 0 54px;font-size:10px}
.lcst-lock{opacity:.35;pointer-events:none}
select.lcst-lock,select:disabled{opacity:.4;cursor:default}
.lcst-b.on{background:#3a3220;border-color:#eb4;color:#eb4}
.lcst-vw{display:flex;gap:6px;align-items:flex-start}
.lcst-bk{display:flex;flex-direction:column;gap:4px;margin:4px 0}
.lcst-bk canvas{border-radius:4px;cursor:crosshair;touch-action:none;max-width:100%}
.lcst-vw canvas{display:block;border-radius:4px;background:#111;touch-action:none}
.lcst-vw [data-vv]{flex:3;min-width:0;aspect-ratio:16/9;cursor:grab}
.lcst-vw [data-vs]{flex:2;min-width:0;aspect-ratio:2/1;cursor:crosshair}
.lcst-vn{width:54px}
`;

function ensureStyle() {
  if (document.getElementById("lcst-style")) return;
  const s = document.createElement("style");
  s.id = "lcst-style";
  s.textContent = CSS;
  document.head.appendChild(s);
}

const widget = (node, name) => node.widgets?.find((w) => w.name === name);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const uid = (p) => p + Math.random().toString(36).slice(2, 8);
const opts = (list, value, labels = {}) => list.map((v) => `<option value="${esc(v)}"${v === value ? " selected" : ""}>${esc(labels[v] ?? v)}</option>`).join("");
const words = (t) => (String(t || "").match(/[A-Za-z0-9']+/g) || []).length;
const TRASH = `<svg viewBox="0 0 24 24" fill="currentColor"><path d="M9 3h6l1 2h4v2H4V5h4zM6 9h12l-1 12H7z"/></svg>`;
const viewURL = (pic) => (pic?.filename ? api.apiURL(`/view?${new URLSearchParams({ filename: pic.filename, subfolder: pic.subfolder || "", type: pic.type || "input" })}`) : "");

function blank() {
  return { version: 1, project: "my_movie", look: "", cast: [], outfits: [], places: [], props: [], shots: [], pitch: "", model: "", saved: 0 };
}

function getData(node) {
  try {
    const d = JSON.parse(widget(node, "story")?.value || "{}");
    const b = blank();
    for (const k of Object.keys(b)) if (d[k] !== undefined) b[k] = d[k];
    for (const k of ["cast", "outfits", "places", "props", "shots"]) if (!Array.isArray(b[k])) b[k] = [];
    return b;
  } catch (_) {
    return blank();
  }
}

function setData(node, data, rerender) {
  const w = widget(node, "story");
  if (w) w.value = JSON.stringify(data);
  if (rerender) render(node);
  schedulePreview(node);
  fit(node);
  try {
    app.extensionManager?.workflow?.activeWorkflow?.changeTracker?.checkState?.();
  } catch (_) {}
}

function hideJson(node) {
  const w = widget(node, "story");
  if (!w || w._lcHidden) return;
  w._lcHidden = true;
  w.type = "hidden";
  w.computeSize = () => [0, -4];
  try {
    w.hidden = true;
  } catch (_) {}
  if (w.options) w.options.hidden = true;
}

function height(node) {
  const h = node.__lcst?.inner.offsetHeight || 0;
  if (h > 0) node.__lcstH = Math.ceil(h) + 8;
  return node.__lcstH || 500;
}

function fit(node) {
  if (!node.__lcst) return;
  requestAnimationFrame(() => {
    if (!node.__lcst.inner.offsetHeight) return;
    const contentH = height(node);
    const grew = contentH > (node.__lcstPrev || 0) + 1;
    node.__lcstPrev = contentH;
    const want = node.computeSize()[1] - Math.min(contentH, MIN_PANEL) + Math.min(contentH, MAX_AUTO);
    if (grew && node.size[1] < want - 0.5) node.setSize([Math.max(node.size[0], MIN_W), want]);
    node.setDirtyCanvas?.(true, true);
  });
}

/** A section folded or opened: the node keeps the size the user gave it, the panel scrolls. */
function refold(node) {
  node.__lcstPrev = height(node); // opening a section isn't new content: fit() leaves the node alone
  node.setDirtyCanvas?.(true, true);
}

function status(node, text, err, quiet) {
  const el = node.__lcst?.wrap.querySelector("[data-status]");
  // the shot count (quiet) never covers a message from the last 10 s
  if (quiet && Date.now() - (node.__lcstMsgT || 0) < 10000) return;
  if (!quiet) node.__lcstMsgT = Date.now();
  if (el) {
    el.textContent = text;
    el.style.color = err ? "#ff8c8c" : "#9fd3ff";
    el.title = text;
  }
}

// Nodes 2.0 only hands the wheel to a box with keyboard focus: over the Story panel it scrolls the panel straight away.
// Ctrl+wheel, and a panel that all fits, still zoom the canvas; a text box you are typing in scrolls itself.
window.addEventListener("wheel", (e) => {
  if (!window.LiteGraph?.vueNodesMode || e.ctrlKey) return;
  const box = e.target?.closest?.(".lcst")?.parentElement;
  if (!box || box.scrollHeight <= box.clientHeight + 1) return;
  const ta = e.target.closest("textarea");
  if (ta && ta === document.activeElement && ta.scrollHeight > ta.clientHeight + 1) return;
  box.scrollTop += e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
  e.preventDefault();
  e.stopPropagation();
}, { capture: true, passive: false });

function ensureFace(node) {
  if (node.__lcst) return node.__lcst;
  ensureStyle();
  const wrap = document.createElement("div");
  // contain:size: in Nodes 2.0 a panel taller than its node was cut off (no scrollbar, the shots out of reach)
  wrap.style.cssText = "contain:size;overflow-y:auto;overflow-x:hidden;height:100%;box-sizing:border-box;background:#0a0a0a;border-radius:6px";
  const inner = document.createElement("div");
  inner.className = "lcst";
  wrap.appendChild(inner);
  wrap.addEventListener("keydown", (e) => e.stopPropagation()); // typing must not trigger canvas shortcuts
  const dom = node.addDOMWidget("lc_story_face", "LC_STORY_FACE", wrap, { getMinHeight: () => Math.min(height(node), MIN_PANEL), serialize: false });
  dom.serializeValue = () => undefined;
  // the frontend sizes the panel from widget.width when it is set, and LiteGraph can leave a stale width there (the
  // panel then stays narrow inside a wide node, even after a resize): the panel is always the node's width
  try {
    Object.defineProperty(dom, "width", { get: () => node.size?.[0], set: () => {}, configurable: true });
  } catch (_) {}
  node.__lcst = { wrap, inner, preview: null };
  try {
    new ResizeObserver(() => fit(node)).observe(inner);
  } catch (_) {}
  return node.__lcst;
}

// ------------------------------------------------------------------ pictures
async function upload(file, project) {
  const body = new FormData();
  body.append("image", file);
  const safe = String(project || "story").replace(/[^A-Za-z0-9 _.-]/g, "_");
  body.append("subfolder", `lc_h3_refs/${safe.replace(/[ .]/g, "") ? safe : "story"}`); // "." / ".." would leave lc_h3_refs/
  body.append("type", "input");
  const r = await api.fetchApi("/upload/image", { method: "POST", body });
  if (r.status !== 200) throw new Error(`upload failed (${r.status})`);
  const j = await r.json();
  return { type: "input", subfolder: j.subfolder || "", filename: j.name };
}

/** A story that uses library pictures (the sample story, a shared one): fetch the ones not on disk yet, then redraw. */
async function fetchLibraryPics(node) {
  const w = widget(node, "story");
  const v = String(w?.value || "");
  if (!v.includes('"lc_h3_library') && !v.includes("/LC Pack")) return; // old cache paths move to the LC Showrunner Library
  try {
    const j = await api.fetchApi("/lc_h3/library/ensure", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ story: getData(node) }) }).then((r) => r.json());
    if (j.error) throw new Error(j.error);
    if (j.moved && j.story) setData(node, j.story, true);
    else if (j.fetched) render(node);
  } catch (err) {
    status(node, `📚 Library pictures: ${err.message}`, true);
  }
}

/** A cast or prop picture onto plain grey (BiRefNet on the server): a card's own background leaks into every shot. */
async function onGrey(node, pic) {
  if (/(^lc_h3_library|^LC Showrunner Library\/[^/]+\/LC Pack)(\/|$)/.test(String(pic?.subfolder || ""))) return pic; // library pictures are on grey already
  status(node, "✂️ Taking the background out…");
  try {
    const j = await api.fetchApi("/lc_h3/story/cutout", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ project: getData(node).project, pic }) }).then((r) => r.json());
    if (j.error) throw new Error(j.error);
    status(node, "✂️ Background taken out: the card is on plain grey.");
    return j.pic || pic;
  } catch (err) {
    status(node, `The background is still in: ${err.message}`, true);
    return pic;
  }
}

/** A picture dragged from the canvas (a preview) or a web page: its /view URL -> slot. */
function picFromDrop(dt) {
  const raw = dt.getData("text/uri-list") || dt.getData("text/plain") || (dt.getData("text/html").match(/src="([^"]+)"/) || [])[1] || "";
  try {
    const u = new URL(raw, location.href);
    if (!u.pathname.endsWith("/view")) return null;
    const p = u.searchParams;
    return p.get("filename") ? { type: p.get("type") || "output", subfolder: p.get("subfolder") || "", filename: p.get("filename") } : null;
  } catch (_) {
    return null;
  }
}

/** 🎙 Pick a recorded line for shot i: clips saved under output/audio (LC Save Audio), or an upload. The clip is
 * copied into the project's folder with its silence trimmed; its transcript fills an empty line box. */
/** The workflow's Finish switches: nodes marked properties.lc_finish (SR Showrunner: the Post Processing group's switch). */
function finishSwitches() {
  return everyNode().filter((n) => n?.properties?.lc_finish && (n.widgets || []).some((w) => typeof w.value === "boolean"));
}

/** 🎬 Finish: the switch on, one run, the switch back as it was. With every shot made, Make only hands the draft on. */
async function finishMovie(node, btn) {
  const sw = finishSwitches();
  if (!sw.length) return status(node, "🎬 This workflow has no Finish switch (SR Showrunner V5.0 has one).", true);
  btn.disabled = true;
  const set = (on) => sw.forEach((n) => {
    const w = n.widgets.find((x) => typeof x.value === "boolean");
    w.value = on;
    w.callback?.(on);
    n.apply?.(true);
  });
  const before = sw.map((n) => n.widgets.find((x) => typeof x.value === "boolean").value);
  try {
    await withQueueLock(async () => {
      set(true);
      try {
        await submitChecked(null);
      } finally {
        sw.forEach((n, k) => {
          const w = n.widgets.find((x) => typeof x.value === "boolean");
          w.value = before[k];
          w.callback?.(before[k]);
          n.apply?.(true);
        });
      }
    });
    status(node, "🎬 Finishing: post processing runs on the draft. The Finish switch is back off.");
  } catch (e) {
    status(node, `🎬 ${e.message}`, true);
  } finally {
    btn.disabled = false;
  }
}

function openLinePicker(node, d, i, save) {
  document.querySelector(".lcst-pick")?.remove();
  const box = document.createElement("div");
  box.className = "lcst-pick";
  box.innerHTML = `<div class="lcst-pick-top"><b style="color:#eb4">🎙 Pick the recorded line</b>
      <span class="lcst-tip">📁 This project's own clips first, then output/audio. The transcript next to a clip fills the line box.</span>
      <button class="lcst-b" data-up>⬆ Upload…</button>
      <input data-find placeholder="filter by name or words" style="background:#1e1e1e;color:#ddd;border:1px solid #444;border-radius:4px;padding:3px 5px;width:200px">
      <span style="flex:1"></span><button class="lcst-b" data-close>✕</button></div>
    <div data-list style="flex:1;overflow:auto;padding:8px;display:flex;flex-direction:column;gap:4px"></div>`;
  document.body.appendChild(box);
  const list = box.querySelector("[data-list]");
  const close = () => box.remove();
  let player = null;
  const pick = async (where, path) => {
    list.innerHTML = `<span class="lcst-tip">Copying the clip into the project…</span>`;
    try {
      const r = await api.fetchApi("/lc_h3/story/line_pick", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ project: d.project, where, path }) }).then((x) => x.json());
      if (r.error) throw new Error(r.error);
      const shot = d.shots[i];
      shot.line_audio = r.slot;
      if (!String(shot.line || "").trim() && r.text) shot.line = r.text;
      const names = (d.cast || []).map((c) => String(c.name || "").trim()).filter(Boolean);
      if (!shot.speaker && r.speaker && names.includes(r.speaker)) shot.speaker = r.speaker;
      player?.pause();
      close();
      save(true);
      status(node, `🎙 Shot ${shotNo(d, i)}: ${r.slot.seconds} s recorded line.` + (r.text && String(shot.line).trim() !== r.text.trim()
        ? " The line box differs from the clip's transcript: keep the words the clip says." : ""));
    } catch (e) {
      list.innerHTML = `<span class="lcst-stop">${esc(e.message)}</span>`;
    }
  };
  const load = async () => {
    list.innerHTML = `<span class="lcst-tip">loading…</span>`;
    try {
      const j = await api.fetchApi(`/lc_h3/story/line_files?project=${encodeURIComponent(d.project || "")}&t=${Date.now()}`).then((r) => r.json());
      if (j.error) throw new Error(j.error);
      const want = (box.querySelector("[data-find]").value || "").toLowerCase();
      list.innerHTML = "";
      for (const f of j.files || []) {
        if (want && !`${f.path} ${f.speaker} ${f.text}`.toLowerCase().includes(want)) continue;
        const on = d.shots.map((s, k) => ([f.name, ...(f.copies || [])].includes(s.line_audio?.filename) && !s.listen ? shotNo(d, k) : 0)).filter(Boolean); // the shots that say it
        const row = document.createElement("div");
        row.style.cssText = "display:flex;gap:8px;align-items:center;padding:4px 6px;border:1px solid #333;border-radius:4px;cursor:pointer";
        row.title = `${f.path}\nClick to use it`;
        row.innerHTML = `<button class="lcst-b" data-play title="Listen">▶</button>
          <span style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${f.speaker ? `<b style="color:#eb4">${esc(f.speaker)}:</b> ` : ""}${esc(f.text || "(no transcript)")}</span>
          ${f.seconds ? `<span class="lcst-tip">${Number(f.seconds).toFixed(1)} s</span>` : ""}
          ${on.length ? `<span style="color:#6cc4e6;white-space:nowrap">🎬 ${on.join(", ")}</span>` : ""}
          <span class="lcst-tip" style="max-width:${f.text ? 170 : 260}px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${f.mine ? "📁 " : ""}${esc(f.name)}</span>`;
        row.onmouseenter = () => (row.style.borderColor = "#eb4");
        row.onmouseleave = () => (row.style.borderColor = "#333");
        row.querySelector("[data-play]").onclick = (e) => {
          e.stopPropagation();
          player?.pause();
          const parts = f.path.split("/");
          player = new Audio(viewURL({ type: "output", filename: parts.pop(), subfolder: parts.join("/") }));
          player.play().catch(() => {});
        };
        row.onclick = () => pick("output", f.path);
        list.appendChild(row);
      }
      if (!list.children.length) list.innerHTML = `<span class="lcst-tip">No clips in output/audio yet. Save one with LC Save Audio (with a transcript), or upload.</span>`;
    } catch (e) {
      list.innerHTML = `<span class="lcst-stop">${esc(e.message)}</span>`;
    }
  };
  let findT = 0;
  box.querySelector("[data-find]").oninput = () => {
    clearTimeout(findT);
    findT = setTimeout(load, 250);
  };
  box.addEventListener("keydown", (e) => e.stopPropagation(), true);
  box.querySelector("[data-close]").onclick = () => (player?.pause(), close());
  box.querySelector("[data-up]").onclick = () => {
    const inp = document.createElement("input");
    inp.type = "file";
    inp.accept = "audio/*";
    inp.onchange = async () => {
      if (!inp.files?.[0]) return;
      try {
        const up = await upload(inp.files[0], d.project);
        await pick("input", `${up.subfolder ? up.subfolder + "/" : ""}${up.filename}`);
      } catch (e) {
        list.innerHTML = `<span class="lcst-stop">${esc(e.message)}</span>`;
      }
    };
    inp.click();
  };
  load();
}

function openPicker(node, onPick, accept = "image/*", libCat = "") {
  document.querySelector(".lcst-pick")?.remove();
  const box = document.createElement("div");
  box.className = "lcst-pick";
  box.innerHTML = `<div class="lcst-pick-top"><b style="color:#eb4">Pick a picture</b>
      <button class="lcst-b on" data-w="input">input</button><button class="lcst-b" data-w="output">output</button>
      ${libCat ? `<button class="lcst-b" data-w="library" title="Ready-made ${libCat} pictures. A ⬇ one downloads on the click.">📚 Library</button>` : ""}
      <button class="lcst-b" data-up>⬆ Upload…</button>
      <input data-find placeholder="filter by name" style="background:#1e1e1e;color:#ddd;border:1px solid #444;border-radius:4px;padding:3px 5px;width:180px">
      <span style="flex:1"></span><button class="lcst-b" data-close>✕</button></div>
    <div class="lcst-pick-grid"></div>`;
  document.body.appendChild(box);
  const grid = box.querySelector(".lcst-pick-grid");
  const close = () => box.remove();
  const load = async (where) => {
    box.querySelectorAll("[data-w]").forEach((b) => b.classList.toggle("on", b.dataset.w === where));
    grid.innerHTML = `<span class="lcst-tip">loading…</span>`;
    if (where === "library") return loadLibrary();
    try {
      const j = await api.fetchApi(`/lc_h3/story/images?where=${where}&t=${Date.now()}`).then((r) => r.json());
      grid.innerHTML = "";
      const want = (box.querySelector("[data-find]").value || "").toLowerCase();
      for (const pic of j.images || []) {
        const path = `${pic.subfolder ? pic.subfolder + "/" : ""}${pic.filename}`;
        if (want && !path.toLowerCase().includes(want)) continue;
        const d = document.createElement("div");
        d.title = path;
        // an <img loading=lazy> per tile: a folder of hundreds only loads what is on screen
        d.innerHTML = `<img loading="lazy" src="${viewURL(pic)}&preview=webp;60" style="width:100%;height:100%;object-fit:cover;border-radius:3px"><span>${esc(pic.filename)}</span>`;
        d.onclick = () => {
          close();
          onPick(pic);
        };
        grid.appendChild(d);
      }
      if (!grid.children.length) grid.innerHTML = `<span class="lcst-tip">No pictures here yet.</span>`;
    } catch (e) {
      grid.innerHTML = `<span class="lcst-stop">${esc(e.message)}</span>`;
    }
  };
  // the library: thumbnails ship with the pack, the full picture downloads on the click (once) and lands in input/lc_h3_library/
  const loadLibrary = async () => {
    try {
      const j = await api.fetchApi(`/lc_h3/library?category=${encodeURIComponent(libCat)}&t=${Date.now()}`).then((r) => r.json());
      grid.innerHTML = "";
      const want = (box.querySelector("[data-find]").value || "").toLowerCase();
      for (const it of j.items || []) {
        const words = [it.name, it.text, it.file, it.season, it.gender, it.theme].join(" ").toLowerCase();
        if (want && !words.includes(want)) continue;
        const d = document.createElement("div");
        d.title = `${it.name}: ${it.text}${it.have ? "" : "\n⬇ downloads on the click"}`;
        d.innerHTML = `<img loading="lazy" src="${api.apiURL(it.thumb)}" style="width:100%;height:100%;object-fit:cover;border-radius:3px"><span>${it.have ? "" : "⬇ "}${esc(it.name)}</span>`;
        d.onclick = async () => {
          grid.innerHTML = `<span class="lcst-tip">${it.have ? "Loading" : "Downloading"} ${esc(it.name)}…</span>`;
          try {
            const r = await api.fetchApi("/lc_h3/library/get", { method: "POST", headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ stem: it.stem }) }).then((x) => x.json());
            if (r.error) throw new Error(r.error);
            close();
            onPick(r.pic, r.item);
          } catch (e) {
            grid.innerHTML = `<span class="lcst-stop">${esc(e.message)}</span>`;
          }
        };
        grid.appendChild(d);
      }
      if (!grid.children.length) grid.innerHTML = `<span class="lcst-tip">Nothing in the library matches.</span>`;
    } catch (e) {
      grid.innerHTML = `<span class="lcst-stop">${esc(e.message)}</span>`;
    }
  };
  box.querySelectorAll("[data-w]").forEach((b) => (b.onclick = () => load(b.dataset.w)));
  let findT = 0;
  box.querySelector("[data-find]").oninput = () => {
    clearTimeout(findT);
    findT = setTimeout(() => load(box.querySelector("[data-w].on")?.dataset.w || "input"), 250);
  };
  box.addEventListener("keydown", (e) => e.stopPropagation(), true); // typing in the filter must not hit canvas shortcuts
  box.querySelector("[data-close]").onclick = close;
  box.querySelector("[data-up]").onclick = () => {
    const inp = document.createElement("input");
    inp.type = "file";
    inp.accept = accept;
    inp.onchange = async () => {
      if (!inp.files?.[0]) return;
      try {
        const pic = await upload(inp.files[0], getData(node).project);
        close();
        onPick(pic);
      } catch (e) {
        status(node, e.message, true);
      }
    };
    inp.click();
  };
  box.addEventListener("keydown", (e) => e.key === "Escape" && close());
  load("input");
}

/** Click = picker, drop = file upload or a canvas picture. */
function wireSlot(node, el, onPick, libCat = "") {
  el.onclick = (e) => {
    if (e.target.classList.contains("x")) return;
    openPicker(node, onPick, "image/*", libCat);
  };
  el.ondragover = (e) => {
    e.preventDefault();
    e.stopPropagation();
    el.classList.add("drop");
  };
  el.ondragleave = () => el.classList.remove("drop");
  el.ondrop = async (e) => {
    e.preventDefault();
    e.stopPropagation(); // the canvas would load a dropped picture as a new node
    el.classList.remove("drop");
    const f = e.dataTransfer?.files?.[0];
    try {
      if (f) onPick(await upload(f, getData(node).project));
      else {
        const pic = picFromDrop(e.dataTransfer);
        if (pic) onPick(pic);
        else status(node, "That isn't a picture I can use. Drop a file, or a picture from a preview.", true);
      }
    } catch (err) {
      status(node, err.message, true);
    }
  };
}

// a storyboard slot (shot start / end): ↻ empties it and the next LC H3 Shot Card run (shot blank) makes it again
const REDO = `<button class="x" data-clr title="Redo: empties this slot. The next LC H3 Shot Card run (shot left blank) makes it again; or drop in your own picture.">↻</button>`;
// a card picture's crop (fractions x, y, w, h) shown in the slot: the cropped part fills it
const cropCSS = (c) => {
  if (!Array.isArray(c) || c.length !== 4) return "";
  const [x, y, w, h] = c.map(Number);
  if (![x, y, w, h].every(Number.isFinite) || w <= 0 || h <= 0) return "";
  const pos = (o, s) => (s >= 1 ? 0 : (o / (1 - s)) * 100);
  return `background-size:${100 / w}% ${100 / h}%;background-position:${pos(x, w)}% ${pos(y, h)}%;`;
};
// ------------------------------------------------------------------ 🎴 RefMods (models/refmods) for the cast cards
// The list is asked again when it is over 5 s old or a 🎴 picker is opened, so a RefMod made (or remade) since
// shows up without reloading the page. The cards redraw only when the list really changed.
const OUT_RM_TIP = "🎴 Outfit RefMod: one made with LC H3 RefMod Maker from the outfit picture. H3 takes the clothes from its angles and the face stays the person's own. 💾 Save copies it into the project.";
let RM_LIST = null;
let RM_FOR = null; // the project the list was asked for: its own copies are on it
let RM_ASK = null;
let RM_TIME = 0;
const refmodFetch = (node) => {
  if (RM_ASK) return;
  const project = getData(node).project || "";
  RM_ASK = api.fetchApi(`/lc_h3/story/refmods?project=${encodeURIComponent(project)}&t=${Date.now()}`).then((r) => r.json())
    .then((j) => {
      const next = j.refmods || [];
      const changed = JSON.stringify(next) !== JSON.stringify(RM_LIST) || RM_FOR !== project;
      RM_LIST = next;
      RM_FOR = project;
      if (changed) render(node);
    })
    .catch(() => { RM_LIST = RM_LIST || []; })
    .finally(() => { RM_ASK = null; RM_TIME = Date.now(); });
};
const refmodList = (node) => {
  if (!RM_LIST || RM_FOR !== (getData(node).project || "") || Date.now() - RM_TIME > 5000) refmodFetch(node);
  return RM_LIST || [];
};
const rmName = (file) => String(file || "").replace(/\\/g, "/").split("/").pop().replace(/\.safetensors$/i, "");
// a card saved before its RefMod moved (into a character's library folder) still finds it by file name, like the server
const refmodInfo = (node, file) => {
  const list = refmodList(node);
  const f = String(file || "").replace(/\\/g, "/");
  return list.find((r) => r.file === f) || (f && !f.startsWith("LC_H3/") ? list.find((r) => rmName(r.file).toLowerCase() === rmName(f).toLowerCase()) : undefined);
};
// "Characters/Parka Girl/x.safetensors" -> group "Characters ▸ Parka Girl"; a file at the top -> "models/refmods"
const rmGroup = (file) => {
  if (String(file || "").startsWith("LC_H3/_No project/")) return "No project";
  if (String(file || "").startsWith("LC_H3/")) return "In this project";
  const parts = String(file || "").split("/").slice(0, -1);
  return parts.length ? parts.join(" ▸ ") : "refmods";
};
const rmOptions = (names, pick, missing, empty = "🎴 RefMod…") => {
  const opt = (f, label) => `<option value="${esc(f)}"${f === pick ? " selected" : ""}>${label}</option>`;
  let html = opt("", empty);
  if (missing && pick) html += opt(pick, `⚠️ ${esc(rmName(pick))} (not found)`);
  const groups = {};
  for (const f of names) (groups[rmGroup(f)] ||= []).push(f);
  for (const g of Object.keys(groups).sort((a, b) => (b === "In this project") - (a === "In this project") || (a === "refmods") - (b === "refmods") || a.localeCompare(b)))
    html += `<optgroup label="${esc(g)}">${groups[g].map((f) => opt(f, "🎴 " + esc(rmName(f)))).join("")}</optgroup>`;
  return html;
};
// kind "face": a person's 🎴 RefMod (data-rm). kind "outfit": an outfit RefMod (data-rmw on the cast card, data-rmo on
// an outfit card): its angles are outfit pictures, the face comes from the person
const refmodHTML = (node, cur, attr, kind = "face") => {
  const list = refmodList(node);
  cur = cur || "";
  const info = refmodInfo(node, cur);
  const names = list.map((r) => r.file);
  const missing = !!(cur && RM_LIST && RM_FOR === (getData(node).project || "") && !info);
  const pick = info ? info.file : cur;
  const thumb = info?.thumb ? api.apiURL(`/view?${new URLSearchParams({ filename: info.thumb.split("/").pop(), subfolder: info.thumb.split("/").slice(0, -1).join("/"), type: "input" })}`) : "";
  const what = info ? `${info.pictures} angles (${info.angles.join(", ")})${info.voice && kind === "face" ? " + a voice" : ""}` : "not found";
  const tip = kind === "outfit"
    ? (cur ? `🎴 ${rmName(cur)}: ${what}. H3 takes this outfit from these angles; the face comes from the headshot or the person's 🎴 RefMod.` : OUT_RM_TIP)
    : cur
      ? `🎴 ${rmName(cur)}: ${what}. H3 uses these angles for this person instead of the headshot. When a 👗 outfit RefMod or outfit card is worn, only the face angles go in; close-ups get only the face angles too. The look words still go in.`
      : "🎴 RefMod: pick one made with LC H3 RefMod Maker. It holds this person in every shot. 💾 Save copies it into the project. Empty = the headshot and outfit pictures, as before.";
  return `<div class="lcst-rm" title="${esc(tip)}" style="width:84px;margin-top:4px">
      ${missing ? `<div style="width:84px;height:40px;border-radius:6px;background:#5a1616;color:#fff;font-size:11px;display:flex;align-items:center;justify-content:center;text-align:center;outline:2px solid #e04040">🛑 RefMod not found</div>` : thumb ? `<div style="width:84px;height:84px;border-radius:6px;background:#222 url('${thumb}') center/cover;outline:2px solid #c9a227"></div>` : cur ? `<div style="width:84px;height:40px;border-radius:6px;background:#2a2a33;color:#c9a227;font-size:11px;display:flex;align-items:center;justify-content:center;text-align:center">🎴 ${esc(rmName(cur).slice(0, 12))}</div>` : ""}
      <select ${attr} style="width:84px;font-size:11px">${rmOptions(names, pick, missing, kind === "outfit" ? "👗 RefMod…" : "🎴 RefMod…")}</select>
    </div>`;
};

const slotHTML = (pic, attrs, label, crop = false) =>
  `<div class="lcst-slot" ${attrs} style="${pic?.filename ? `background-image:url('${viewURL(pic)}&preview=webp;70');${cropCSS(pic.crop)}` : ""}" title="${esc(pic?.filename ? `${pic.filename}\nClick to change, or drop a picture here` : "Click to pick a picture, or drop one here")}">${pic?.filename ? `<button class="x" data-clr>×</button>${crop ? `<button class="x cr" data-crop title="Crop: what of this picture the card uses (a head-and-shoulders face out of a full-length photo, just the coat of an outfit)">✂</button>` : ""}` : esc(label)}</div>`;

// ------------------------------------------------------------------ the wardrobe
// {person: [{id, label, card, pic}]}, the same as the server: the cast card's own 👗 outfit is outfit 1, then the person's
// outfit cards in order. An outfit card's label is its own name ("the red dress"): a name that agrees with the picture
// held it 8 of 8, "outfit 2" 4 of 8 (the headshot's clothes won).
function robeOf(d) {
  const out = {};
  for (const c of d.cast || []) {
    const nm = String(c.name || "").trim();
    if (!nm) continue;
    // the cast card's own clothes, by the name in its 👗 box; a 🎴 RefMod that has clothes typed there wears those
    const said = String(c.outfit_notes || "").split(/[,;.]/)[0].trim().replace(/^(wearing |dressed in |in )?(a |an |the )?/i, "");
    const own = c.outfit_picture?.filename || c.outfit_refmod;
    out[nm] = own || (c.refmod && said) ? [{ id: `${c.id}_${own ? "dress" : "rmdress"}`, label: said || "outfit 1", card: null, pic: c.outfit_picture?.filename ? c.outfit_picture : null }] : [];
  }
  for (const o of d.outfits || []) {
    const who = String(o.who || "").trim();
    if (!String(o.name || "").trim()) continue;
    // 👥 anyone ("*"): every person gets it, each with their own id (same as the server's _wearers)
    const wearers = who === "*" ? (d.cast || []).filter((c) => String(c.name || "").trim()).map((c) => [String(c.name).trim(), `${o.id}_${c.id}_outfit`])
      : [[who, `${o.id}_outfit`]];
    const name = String(o.name).trim().replace(/^(the|a|an)\s+/i, "").replace(/\.$/, "");
    for (const [w, id] of wearers) {
      if (!out[w]) continue;
      out[w].push({ id, label: name ? `the ${name}` : `outfit ${out[w].length + 1}`, card: o, pic: o.picture?.filename ? o.picture : null });
    }
  }
  return out;
}

// ------------------------------------------------------------------ ✂ crop a card picture
// The box, its 8 handles, the minimum size and the aspect lock work like LC Image Crop (LC123). The crop is saved on
// the picture as fractions [x, y, w, h]; the server crops every picture it sends (H3 references, the Shot Card).
const CROP_ASPECTS = { free: 0, "1:1": 1, "4:5": 4 / 5, "3:4": 3 / 4, "16:9": 16 / 9 };
const CROP_MIN = 0.04;

function openCrop(pic, onDone) {
  document.querySelector(".lcst-crop")?.remove();
  const box = document.createElement("div");
  box.className = "lcst-crop";
  box.innerHTML = `<div class="lcst-row"><b style="color:#eb4">✂ Crop</b><span class="lcst-tip" style="flex:1">Drag the box or its corners. The card uses only what is inside.</span>
      ${Object.keys(CROP_ASPECTS).map((k) => `<button class="lcst-b" data-ar="${k}">${k}</button>`).join("")}
      <button class="lcst-b" data-cr-reset title="The whole picture">Reset</button><button class="lcst-b pri" data-cr-ok>Save</button><button class="lcst-b" data-cr-x>✕</button></div>
    <div class="lcst-crop-stage"><div class="lcst-crop-wrap"><img draggable="false"><div class="lcst-crop-box">${["nw", "n", "ne", "e", "se", "s", "sw", "w"].map((h) => `<i data-h="${h}"></i>`).join("")}</div></div></div>`;
  document.body.appendChild(box);
  const img = box.querySelector("img");
  const frame = box.querySelector(".lcst-crop-box");
  const ok = (v) => Array.isArray(v) && v.length === 4 && v.every((x) => Number.isFinite(Number(x))) && Number(v[2]) > 0 && Number(v[3]) > 0;
  let c = ok(pic.crop) ? pic.crop.map(Number) : [0, 0, 1, 1];
  let ar = 0; // width / height of the crop in pixels, 0 = free
  const draw = () => {
    const [x, y, w, h] = c;
    Object.assign(frame.style, { left: `${x * 100}%`, top: `${y * 100}%`, width: `${w * 100}%`, height: `${h * 100}%` });
    box.querySelectorAll("[data-ar]").forEach((b) => b.classList.toggle("on", CROP_ASPECTS[b.dataset.ar] === ar));
  };
  const clamp = () => {
    let [x, y, w, h] = c;
    w = Math.min(1, Math.max(CROP_MIN, w));
    h = Math.min(1, Math.max(CROP_MIN, h));
    x = Math.min(1 - w, Math.max(0, x));
    y = Math.min(1 - h, Math.max(0, y));
    c = [x, y, w, h];
  };
  // the picture's own shape turns a pixel aspect into fractions
  const fitAspect = (anchorBottom, anchorRight) => {
    if (!ar || !img.naturalWidth) return;
    const pa = img.naturalWidth / img.naturalHeight;
    let [x, y, w, h] = c;
    const want = (w * pa) / ar; // the height that gives the aspect at this width
    if (want <= 1) {
      if (anchorBottom) y += h - want;
      h = want;
    } else {
      const nw = (h * ar) / pa;
      if (anchorRight) x += w - nw;
      w = nw;
    }
    c = [x, y, w, h];
    clamp();
  };
  const close = () => box.remove();
  img.onload = draw;
  img.src = viewURL(pic);
  let drag = null;
  frame.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    frame.setPointerCapture(e.pointerId);
    drag = { h: e.target.dataset.h || "move", sx: e.clientX, sy: e.clientY, c0: [...c] };
  });
  frame.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const r = img.getBoundingClientRect();
    if (!r.width || !r.height) return; // not laid out yet: no size to measure the drag against
    const dx = (e.clientX - drag.sx) / r.width, dy = (e.clientY - drag.sy) / r.height;
    let [x, y, w, h] = drag.c0;
    const hd = drag.h;
    if (hd === "move") {
      x += dx;
      y += dy;
    } else {
      if (hd.includes("w")) { x += dx; w -= dx; }
      if (hd.includes("e")) w += dx;
      if (hd.includes("n")) { y += dy; h -= dy; }
      if (hd.includes("s")) h += dy;
    }
    if (w < CROP_MIN) { if (hd.includes("w")) x -= CROP_MIN - w; w = CROP_MIN; }
    if (h < CROP_MIN) { if (hd.includes("n")) y -= CROP_MIN - h; h = CROP_MIN; }
    c = [x, y, w, h];
    clamp();
    if (hd !== "move") fitAspect(hd.includes("n"), hd.includes("w"));
    draw();
  });
  frame.addEventListener("pointerup", () => (drag = null));
  box.querySelectorAll("[data-ar]").forEach((b) => (b.onclick = () => {
    ar = CROP_ASPECTS[b.dataset.ar];
    fitAspect(false, false);
    draw();
  }));
  box.querySelector("[data-cr-reset]").onclick = () => {
    c = [0, 0, 1, 1];
    ar = 0;
    draw();
  };
  box.querySelector("[data-cr-ok]").onclick = () => {
    if (!ok(c)) return close(); // never save a broken crop
    const whole = c.every((v, k) => Math.abs(v - [0, 0, 1, 1][k]) < 1e-3);
    onDone(whole ? null : c.map((v) => Math.round(v * 10000) / 10000));
    close();
  };
  box.querySelector("[data-cr-x]").onclick = close;
  box.addEventListener("keydown", (e) => (e.stopPropagation(), e.key === "Escape" && close()), true);
}

// ------------------------------------------------------------------ 360 angle per shot
// Same projection as LC 360 View (MaskMaker) and the server's cut_view, so what you aim is what H3 gets.
const PANO_MAX = 2048;
const panos = new Map(); // url -> {img, data} | "loading"
const VIEW_DEFAULT = { yaw: 0, pitch: -5, fov: 60 };

function panoFor(url, done) {
  const p = panos.get(url);
  if (p && p !== "loading") return p;
  if (!p) {
    panos.set(url, "loading");
    const img = new Image();
    img.onload = () => {
      const s = Math.min(1, PANO_MAX / img.width);
      const c = document.createElement("canvas");
      c.width = Math.round(img.width * s);
      c.height = Math.round(img.height * s);
      const g = c.getContext("2d", { willReadFrequently: true });
      g.drawImage(img, 0, 0, c.width, c.height);
      panos.set(url, { img, data: g.getImageData(0, 0, c.width, c.height) });
      done();
    };
    img.onerror = () => panos.delete(url);
    img.src = url;
  }
  return null;
}

const TIGHT_FRAMINGS = ["medium shot", "close-up", "extreme close-up", "over the shoulder"];
/** The angle the server gives a close cut with no 🌐 angle of its own (reverse angle across from a person who has one). */
function autoView(d, i, place) {
  const s = d.shots[i];
  if (!TIGHT_FRAMINGS.includes(s.framing || "wide shot")) return null;
  const same = (k) => shotPlace(d, k) === place;
  const other = d.shots.find((o, k) => same(k) && (o.subject || "everyone") !== (s.subject || "everyone") && o.view?.on);
  if (other) return { yaw: ((((Number(other.view.yaw) || 0) + 360) % 360) - 180), pitch: other.view.pitch ?? -1, fov: other.view.fov ?? 55 };
  return { yaw: 0, pitch: -1, fov: 55 };
}

/**
 * Blocking on a shot card: boxes for people and props, x/y/w/h as 0..1 of the frame, saved as shot.boxes
 * [{name, x, y, w, h}]. The background is the shot's start frame, else its place's room picture.
 */
function blockingEditor(node, d, i, box, onChange) {
  const s = d.shots[i];
  s.boxes = Array.isArray(s.boxes) ? s.boxes : [];
  const cv = box.querySelector("[data-bkc]");
  const rows = box.querySelector("[data-bkr]");
  const names = d.cast.map((c) => String(c.name || "").trim()).filter(Boolean);
  const place = shotPlace(d, i);
  const angle = !s.start?.filename && place?.panorama?.filename ? s.view?.on ? s.view : autoView(d, i, place) : null;
  const panoURL = angle ? viewURL(place.panorama) : "";
  const bgPic = angle ? place.panorama : s.start?.filename ? s.start : place?.picture;
  let bgCache = null;
  const img = new Image();
  let sel = s.boxes.length ? 0 : -1;
  let drag = null;
  const colors = ["#e5b23a", "#4fc3f7", "#ef6f6c", "#8bc34a", "#ba68c8", "#ff9800"];
  const paint = () => {
    const W = Math.max(160, box.clientWidth || 320), H = Math.round(W * 9 / 16);
    cv.width = W;
    cv.height = H;
    cv.style.width = W + "px";
    cv.style.height = H + "px";
    const g = cv.getContext("2d");
    g.fillStyle = "#111";
    g.fillRect(0, 0, W, H);
    const pano = angle ? panoFor(panoURL, paint) : null;
    if (angle && pano) {
      const key = `${W}x${H}|${angle.yaw}|${angle.pitch}|${angle.fov}|${place.front?.yaw}`;
      if (bgCache?.key === key) g.putImageData(bgCache.data, 0, 0);
      else {
        renderView(g, W, H, pano, { ...angle, yaw: (Number(angle.yaw) || 0) + (Number(place.front?.yaw) || 0) });
        bgCache = { key, data: g.getImageData(0, 0, W, H) };
      }
      g.fillStyle = "rgba(0,0,0,.55)";
      g.fillRect(0, H - 16, W, 16);
      g.fillStyle = "#ddd";
      g.font = "11px sans-serif";
      g.fillText(s.view?.on ? "background: this shot's 🌐 angle" : "background: the angle this shot gets by itself", 6, H - 4);
    } else if (!angle && img.complete && img.naturalWidth) g.drawImage(img, 0, 0, W, H);
    else {
      g.fillStyle = "#555";
      g.font = "12px sans-serif";
      g.fillText(bgPic ? "loading…" : "no picture yet: boxes still work", 10, 20);
    }
    s.boxes.forEach((b, k) => {
      const c = colors[k % colors.length];
      g.strokeStyle = c;
      g.lineWidth = k === sel ? 3 : 2;
      g.strokeRect(b.x * W, b.y * H, b.w * W, b.h * H);
      g.fillStyle = c;
      g.font = "bold 12px sans-serif";
      g.fillText(`${k + 1} ${b.name || "?"}`, b.x * W + 4, b.y * H + 14);
      g.fillRect((b.x + b.w) * W - 6, (b.y + b.h) * H - 6, 6, 6);
    });
  };
  const list = () => {
    rows.innerHTML = s.boxes.map((b, k) => `<div class="lcst-row" style="gap:4px">
        <span class="lcst-tip" style="color:${colors[k % colors.length]}">${k + 1}</span>
        <select data-bn="${k}" style="width:120px">${["", ...names].map((n) => `<option value="${esc(n)}"${n === b.name ? " selected" : ""}>${n ? esc(n) : "prop / other…"}</option>`).join("")}</select>
        <input data-bt="${k}" value="${esc(names.includes(b.name) ? "" : b.name || "")}" placeholder="a prop: the red umbrella" style="flex:1"${names.includes(b.name) ? " disabled" : ""}>
        <button class="lcst-b" data-bx="${k}" title="Remove this box">${TRASH}</button>
      </div>`).join("") || `<span class="lcst-tip">Drag on the picture to draw a box for a person or a prop.</span>`;
    rows.querySelectorAll("[data-bn]").forEach((el) => (el.onchange = () => {
      s.boxes[Number(el.dataset.bn)].name = el.value;
      onChange();
      list();
      paint();
    }));
    rows.querySelectorAll("[data-bt]").forEach((el) => (el.oninput = () => {
      s.boxes[Number(el.dataset.bt)].name = el.value;
      onChange();
      paint();
    }));
    rows.querySelectorAll("[data-bx]").forEach((el) => (el.onclick = () => {
      s.boxes.splice(Number(el.dataset.bx), 1);
      sel = Math.min(sel, s.boxes.length - 1);
      onChange();
      list();
      paint();
    }));
  };
  const at = (e) => {
    const r = cv.getBoundingClientRect();
    return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
  };
  cv.onpointerdown = (e) => {
    e.stopPropagation();
    const [x, y] = at(e);
    const k = s.boxes.findIndex((b) => x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h);
    if (k >= 0) {
      const b = s.boxes[k];
      const corner = Math.abs(x - (b.x + b.w)) < 0.03 && Math.abs(y - (b.y + b.h)) < 0.05;
      drag = { k, mode: corner ? "size" : "move", x, y, b0: { ...b } };
      sel = k;
    } else {
      s.boxes.push({ name: names.find((n) => !s.boxes.some((b) => b.name === n)) || "", x, y, w: 0.01, h: 0.01 });
      sel = s.boxes.length - 1;
      drag = { k: sel, mode: "size", x, y, b0: { ...s.boxes[sel] } };
    }
    cv.setPointerCapture(e.pointerId);
    paint();
  };
  cv.onpointermove = (e) => {
    if (!drag) return;
    const [x, y] = at(e);
    const b = s.boxes[drag.k];
    const cl = (v) => Math.min(1, Math.max(0, v));
    if (drag.mode === "move") {
      b.x = Math.min(cl(drag.b0.x + x - drag.x), 1 - b.w);
      b.y = Math.min(cl(drag.b0.y + y - drag.y), 1 - b.h);
    } else {
      b.w = Math.max(0.02, cl(x) - b.x);
      b.h = Math.max(0.02, cl(y) - b.y);
    }
    paint();
  };
  cv.onpointerup = () => {
    if (!drag) return;
    drag = null;
    s.boxes = s.boxes.filter((b) => b.w > 0.02 || b.h > 0.02).map((b) => ({ ...b, x: +b.x.toFixed(4), y: +b.y.toFixed(4), w: +b.w.toFixed(4), h: +b.h.toFixed(4) }));
    onChange();
    list();
    paint();
  };
  if (bgPic && !angle) {
    img.onload = paint;
    img.src = viewURL(bgPic);
  }
  list();
  requestAnimationFrame(paint);
}

/** A keep-rolling shot's source: [the cut that started the run, its number], or null for a cut. Keep rolling carries
 * the framing, subject, place, 🌐 angle and clothes straight on from it, with no start frame or blocking of its own
 * (the server's inherit_rolls does the same), so those controls are greyed out on the card. */
function rollSrc(d, i) {  // the number is the one on screen
  if (!i || d.shots[i]?.join !== "roll") return null;
  let k = i;
  while (k > 0 && d.shots[k]?.join === "roll") k--;
  return [d.shots[k], shotNo(d, k)];
}

/** The number a shot goes by on screen: a 👂 listener's shot is 13a, so the shots after it keep their numbers. Inside
 * (queue, takes, server) a shot stays its place in the list. The server's shot_label does the same. */
function shotNo(d, i) {
  let n = 0;
  for (let k = 0; k <= i; k++) if (!d.shots[k]?.listen || !k) n++;
  return i && d.shots[i]?.listen ? `${n}a` : `${n}`;
}

const inText = (word, text) => new RegExp(`(^|[^\\p{L}\\p{N}_])${String(word).replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}(?![\\p{L}\\p{N}_])`, "iu").test(text);

/** Who is in shot i: the names checked on its card. A card from before the checks shows who it sends today, and keeps
 * working that way until a check changes (the server's checked_people reads the same field). */
function peopleOf(d, i, names) {
  const s = d.shots[i];
  if (Array.isArray(s.people) && !s.listen) {
    const here = names.filter((n) => s.people.includes(n));
    if (here.length || !s.people.length) return here;
  }
  if (s.subject === "nobody") return [];
  const framing = (rollSrc(d, i)?.[0] || s).framing || "wide shot";
  const talks = s.listen ? String(heardFrom(d, i)?.speaker || "") : s.speaker || "";
  if (names.includes(s.subject)) {
    if (s.listen) return names.filter((n) => n === s.subject || (framing === "over the shoulder" && n === talks));
    if (TIGHT_FRAMINGS.includes(framing) && framing !== "over the shoulder") return [s.subject];
  }
  const text = `${s.action || ""} ${talks.endsWith(" (V.O.)") ? "" : talks} ${s.after || ""}`;
  const here = names.filter((n) => n === s.subject || inText(n, text));
  if (framing === "over the shoulder" && here.length === 1) {
    const other = names.find((n) => n !== here[0]);
    if (other) here.push(other);
  }
  return here.length ? here : names;
}

/** A cast card got a new name: the shots follow it. */
function renamePerson(d, was, now) {
  if (!was || !now || was === now || d.cast.some((c) => String(c.name || "").trim() === was)) return;
  for (const s of d.shots) {
    if (Array.isArray(s.people)) s.people = s.people.map((n) => (n === was ? now : n));
    if (s.subject === was) s.subject = now;
    if (s.speaker === was || s.speaker === `${was} (V.O.)`) s.speaker = now + s.speaker.slice(was.length);
    if (s.outfit?.[was]) {
      s.outfit = { ...s.outfit, [now]: s.outfit[was] };
      delete s.outfit[was];
    }
  }
  for (const o of d.outfits) if (String(o.who || "").trim() === was) o.who = now;
}

/** The subject the checks add up to (the server's with_people does the same). */
function syncSubject(s, names) {
  if (!Array.isArray(s.people) || s.listen) return;
  const here = names.filter((n) => s.people.includes(n));
  if (!here.length) {
    if (!s.people.length) s.subject = "nobody";
  } else if (here.length === 1) s.subject = here[0];
  else if (s.framing === "over the shoulder") {
    const text = `${s.action || ""} ${s.after || ""}`;
    if (!here.includes(s.subject)) s.subject = here.includes(s.speaker) ? s.speaker : here.find((n) => inText(n, text)) || here[0];
  } else s.subject = "everyone";
}

/** What someone wears in shot i when its card picks nothing: the cast card's outfit, then what the shots picked or named. */
function wornBefore(d, i, nm, items) {
  let now = items[0] && !items[0].card ? items[0] : null;
  for (let k = 0; k <= i; k++) {
    const s = d.shots[k], text = `${s.action || ""} ${s.after || ""}`;
    for (const x of items) {
      const own = x.card && String(x.card.name || "").trim();
      if ((own && inText(own, text)) || (inText(x.label, text) && inText(nm, text))) now = x;
    }
    if (!rollSrc(d, k) && k < i) now = items.find((x) => x.id === s.outfit?.[nm]) || now;
  }
  return now;
}

/** Who is in the shot: a check by the name, and what they wear right next to it. */
function peopleRow(d, i, names, rs) {
  if (!names.length) return "";
  const s = d.shots[i], here = peopleOf(d, i, names), robe = robeOf(d), lk = rs ? " disabled" : "";
  const chips = names.map((nm) => {
    const on = here.includes(nm), items = robe[nm] || [], now = wornBefore(d, i, nm, items);
    const pick = on || (!rs && s.outfit?.[nm]);
    return `<span class="lcst-who${on ? " on" : ""}">
      <label title="${s.listen ? "A listener's shot: pick who listens in the list above" : `Check who is in the shot. Only the people checked are sent to H3: their face, outfit and voice.`}"><input type="checkbox" data-who="${i}|${esc(nm)}"${on ? " checked" : ""}${s.listen ? " disabled" : ""}> <span>${esc(nm)}</span></label>
      ${pick ? (items.length ? `<select data-so="${i}|${esc(nm)}"${lk} title="What ${esc(nm)} wears from this shot on. Add more under 👗 Outfits.">
        ${now ? "" : `<option value="">👗 no outfit yet</option>`}${items.map((x) => `<option value="${esc(x.id)}"${x.id === ((!rs && s.outfit?.[nm]) || now?.id) ? " selected" : ""}>👗 ${esc(x.label)}${x.card ? "" : " · cast card"}${x.pic || !x.card || x.card.refmod ? "" : " (no picture)"}</option>`).join("")}</select>`
        : `<span class="lcst-tip" title="Add a 👗 outfit picture on the cast card, or a card under 👗 Outfits.">👗 none</span>`) : ""}</span>`;
  }).join("");
  const front = !rs && !s.listen && s.framing === "over the shoulder" && here.length > 1
    ? `<span class="lcst-tip">faces the camera</span><select data-s="${i}" data-f="subject" title="Over the shoulder: whose face we see. The other one is seen from behind.">${opts(here, here.includes(s.subject) ? s.subject : here[0])}</select>` : "";
  return `<div class="lcst-row lcst-whos">${chips}${front}${here.length ? "" : `<span class="lcst-tip" title="No people in it, the place alone. Only a voiceover can speak.">nobody checked = an empty shot</span>`}</div>`;
}

/** 👂 The shot whose recorded line this listener's card hears (the one right before it), or null. */
function heardFrom(d, i) {
  const li = d.shots[i]?.listen;
  return li && i && d.shots[i - 1].id === li.of ? d.shots[i - 1] : null;
}

/** Can the movie cut to a listener during this shot? A recorded line, said on camera, with someone else in the cast. */
function canListen(d, i, names) {
  const s = d.shots[i];
  return !!(s.line_audio?.filename && names.includes(s.speaker) && names.length > 1 && !s.listen);
}

/** Listeners stay right behind their speaker's shot, whatever was moved. */
function followListeners(d) {
  for (const l of d.shots.filter((s) => s.listen)) {
    const at = d.shots.findIndex((s) => s.id === l.listen.of);
    if (at < 0) continue;
    d.shots.splice(d.shots.indexOf(l), 1);
    d.shots.splice(d.shots.findIndex((s) => s.id === l.listen.of) + 1, 0, l);
  }
}

/** The place a shot is in: its own pick, else the shot before's, else the first place (as the server works it out). */
function shotPlace(d, i) {
  let where = "";
  for (let k = 0; k <= i; k++) where = String(d.shots[k]?.where || "").trim() || where || String(d.places[0]?.name || "");
  const key = where.toLowerCase();
  return d.places.find((p) => String(p.name || "").trim().toLowerCase() === key) || null;
}

/** A flat view out of the panorama (pano = panoFor's result) drawn onto g, W x H. */
function renderView(g, W, H, pano, v) {
  const src = pano.data, PW = src.width, PH = src.height, sd = src.data;
  const out = g.createImageData(W, H), od = out.data;
  const f = W / 2 / Math.tan((v.fov * Math.PI) / 360);
  const p = (v.pitch * Math.PI) / 180, t = (v.yaw * Math.PI) / 180;
  const cp = Math.cos(p), sp = Math.sin(p), ct = Math.cos(t), st = Math.sin(t);
  for (let j = 0; j < H; j++) {
    const y = -(j - H / 2 + 0.5);
    for (let i = 0; i < W; i++) {
      const x = i - W / 2 + 0.5;
      const n = Math.hypot(x, y, f);
      const dx = x / n, dy = y / n, dz = f / n;
      const dy2 = dy * cp + dz * sp, dz2 = -dy * sp + dz * cp;
      const dx3 = dx * ct + dz2 * st, dz3 = -dx * st + dz2 * ct;
      let u = Math.floor((Math.atan2(dx3, dz3) / (2 * Math.PI) + 0.5) * PW);
      const vv2 = Math.min(PH - 1, Math.max(0, Math.floor((0.5 - Math.asin(Math.max(-1, Math.min(1, dy2))) / Math.PI) * PH)));
      u = ((u % PW) + PW) % PW;
      const si = (vv2 * PW + u) * 4, oi = (j * W + i) * 4;
      od[oi] = sd[si];
      od[oi + 1] = sd[si + 1];
      od[oi + 2] = sd[si + 2];
      od[oi + 3] = 255;
    }
  }
  g.putImageData(out, 0, 0);
}
function paintView(vv, vs, pano, v) {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const W = Math.max(16, Math.round(vv.clientWidth * dpr)), H = Math.max(9, Math.round(vv.clientHeight * dpr));
  vv.width = W;
  vv.height = H;
  const g = vv.getContext("2d");
  if (!pano) {
    g.fillStyle = "#888";
    g.font = `${12 * dpr}px Arial`;
    g.textAlign = "center";
    g.fillText("loading the panorama…", W / 2, H / 2);
    return;
  }
  renderView(g, W, H, pano, v);
  // the strip: the whole panorama with the view's spot marked
  const SW = Math.max(16, Math.round(vs.clientWidth * dpr)), SH = Math.max(8, Math.round(vs.clientHeight * dpr));
  vs.width = SW;
  vs.height = SH;
  const s = vs.getContext("2d");
  s.drawImage(pano.img, 0, 0, SW, SH);
  const vfov = (2 * Math.atan(Math.tan((v.fov * Math.PI) / 360) * (H / W)) * 180) / Math.PI;
  const cx = (v.yaw / 360 + 0.5) * SW, cy = (0.5 - v.pitch / 180) * SH, bw = (v.fov / 360) * SW, bh = (vfov / 180) * SH;
  s.strokeStyle = "#eb4";
  s.lineWidth = 1.5 * dpr;
  for (const off of [-SW, 0, SW]) s.strokeRect(cx - bw / 2 + off, cy - bh / 2, bw, bh);
}

/** Drag the view to look around, the wheel (or Shift + drag) zooms, click the strip to jump. v.yaw counts from
 * `front` (the place's wide-shot direction in the panorama), so 90 is always the right side of the room. */
function wireView(box, v, url, front, save) {
  const off = typeof front === "function" ? front : () => front;
  const vv = box.querySelector("[data-vv]"), vs = box.querySelector("[data-vs]");
  const row = box.previousElementSibling; // the row with the numbers
  const nums = { yaw: row?.querySelector('[data-vn="yaw"]'), pitch: row?.querySelector('[data-vn="pitch"]'), fov: row?.querySelector('[data-vn="fov"]') };
  const clamp = () => {
    v.yaw = Math.round((((((Number(v.yaw) || 0) + 180) % 360) + 360) % 360 - 180) * 2) / 2;
    v.pitch = Math.round(Math.max(-85, Math.min(85, Number(v.pitch) || 0)) * 2) / 2;
    v.fov = Math.round(Math.max(10, Math.min(150, Number(v.fov) || 60)) * 2) / 2;
  };
  const draw = () => {
    clamp();
    for (const k of Object.keys(nums)) if (nums[k] && document.activeElement !== nums[k]) nums[k].value = v[k];
    paintView(vv, vs, panoFor(url, draw), { ...v, yaw: v.yaw + off() });
    box._lcDraw = draw;
  };
  let drag = null, saveT = 0;
  const later = () => {
    clearTimeout(saveT);
    saveT = setTimeout(() => save(false), 250);
  };
  vv.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    vv.setPointerCapture(e.pointerId);
    vv.style.cursor = "grabbing";
    drag = { x: e.clientX, y: e.clientY, yaw: v.yaw, pitch: v.pitch, fov: v.fov, w: vv.getBoundingClientRect().width };
  });
  vv.addEventListener("pointermove", (e) => {
    if (!drag) return;
    e.stopPropagation();
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (e.shiftKey) v.fov = drag.fov * Math.exp(dy * 0.01);
    else {
      v.yaw = drag.yaw - (dx * drag.fov) / drag.w; // grab and pull: the picture follows the pointer
      v.pitch = drag.pitch + (dy * drag.fov) / drag.w;
    }
    draw();
  });
  const end = (e) => {
    if (!drag) return;
    drag = null;
    vv.style.cursor = "grab";
    try {
      vv.releasePointerCapture(e.pointerId);
    } catch (_) {}
    save(false);
  };
  vv.addEventListener("pointerup", end);
  vv.addEventListener("pointercancel", end);
  vv.addEventListener("wheel", (e) => {
    e.preventDefault();
    e.stopPropagation();
    v.fov = v.fov * Math.exp(e.deltaY * 0.001);
    draw();
    later();
  }, { passive: false });
  vs.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    e.stopPropagation();
    const r = vs.getBoundingClientRect();
    v.yaw = ((e.clientX - r.left) / r.width - 0.5) * 360 - off();
    v.pitch = (0.5 - (e.clientY - r.top) / r.height) * 180;
    draw();
    save(false);
  });
  for (const k of Object.keys(nums)) {
    if (!nums[k]) continue;
    nums[k].oninput = () => {
      if (nums[k].value === "" || isNaN(Number(nums[k].value))) return;
      v[k] = Number(nums[k].value);
      draw();
      later();
    };
  }
  try {
    new ResizeObserver(() => draw()).observe(vv);
  } catch (_) {}
  draw();
}

// ------------------------------------------------------------------ preview (what H3 gets)
function schedulePreview(node) {
  clearTimeout(node.__lcstT);
  node.__lcstT = setTimeout(() => preview(node), 500);
}

async function preview(node) {
  const d = getData(node);
  try {
    const j = await api.fetchApi("/lc_h3/story/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ story: d, max_shot_seconds: widget(node, "max_shot_seconds")?.value || 20 }),
    }).then((r) => r.json());
    if (j.error) throw new Error(j.error);
    node.__lcst.preview = j;
    paintPreview(node);
    refreshBoard(node); // an edited shot shows ✏️ changed since made
  } catch (e) {
    status(node, `Preview: ${e.message}`, true);
  }
}

function paintPreview(node) {
  const j = node.__lcst?.preview;
  if (!j) return;
  const total = (j.shots || []).reduce((a, s) => a + (s.seconds || 0), 0);
  status(node, `${(j.shots || []).length} shots · about ${Math.round(total)} s`, false, true);
  for (const s of j.shots || []) {
    const i = s.shot - 1;
    const sec = node.__lcst.wrap.querySelector(`[data-s="${i}"][data-f="seconds"]`);
    if (sec) sec.placeholder = `auto ${s.seconds.toFixed(1)} s`;
    const w = node.__lcst.wrap.querySelector(`[data-warn="${i}"]`);
    if (w) w.innerHTML = (s.pictures ? `<div class="lcst-tip" title="Reference pictures this shot sends to H3: people, outfits, the place, props. H3 is built for 9 at most, and fewer hold better." style="cursor:help">🖼 ${s.pictures} / ${s.pictures_max}${s.pictures_left_out ? ` <span title="RefMod angles left out so the shot fits H3's limit of 9. Faces, outfits, props and the place always stay.">✂ ${s.pictures_left_out}</span>` : ""}</div>` : "") + (s.warnings || []).map((x) => `<div class="${x.startsWith("🛑") ? "lcst-stop" : "lcst-warn"}">${esc(x)}</div>`).join("");
    const pv = node.__lcst.wrap.querySelector(`[data-pv="${i}"]`);
    if (pv && !node.__lcstEditing?.has(getData(node).shots[i]?.id)) paintPrompt(node, pv, s, i);
  }
}

/**
 * The H3 prompt of one shot: the built text per part, or a text box when ✎ Edit is on. A saved hand edit is
 * shot.prompt_edit {"1": text}; the server sends it as that part's text and gives back the automatic one (`auto`).
 */
function paintPrompt(node, pv, s, i) {
  const d = getData(node);
  const shot = d.shots[i];
  if (!shot) return;
  const editing = node.__lcstEditing?.has(shot.id);
  const segs = s.segments || [];
  const head = (g) => `${segs.length > 1 ? `part ${g.index} · ` : ""}${g.mode} · ${g.seconds} s${g.edited ? " · <b>✎ your text: the cards no longer change it</b>" : ""}`;
  if (!editing) {
    pv.innerHTML = segs.map((g) => `<div class="lcst-pvh">${head(g)}</div><pre>${esc(g.text)}</pre>`).join("");
    return;
  }
  pv.innerHTML = segs.map((g, k) => `<div class="lcst-pvh">${head(g)}</div><textarea data-pvt="${k + 1}" spellcheck="false">${esc(g.text)}</textarea>`).join("")
    + `<div class="lcst-row"><button class="lcst-b" data-pvsave>Use this text</button><button class="lcst-b" data-pvcancel>Cancel</button>`
    + `<button class="lcst-b" data-pvauto title="Throw your text away and build it from the cards again">↶ Back to automatic</button></div>`;
  const done = () => {
    node.__lcstEditing.delete(shot.id);
    paintPrompt(node, pv, s, i);
    fit(node);
  };
  pv.querySelector("[data-pvcancel]").onclick = done;
  pv.querySelector("[data-pvauto]").onclick = () => {
    const d2 = getData(node);
    delete d2.shots[i].prompt_edit;
    node.__lcstEditing.delete(shot.id);
    setData(node, d2, true);
  };
  pv.querySelector("[data-pvsave]").onclick = () => {
    const d2 = getData(node);
    const hand = {};
    pv.querySelectorAll("[data-pvt]").forEach((ta) => {
      const g = segs[Number(ta.dataset.pvt) - 1];
      const built = g.edited ? g.auto : g.text;
      if (ta.value.trim() && ta.value.trim() !== built.trim()) hand[ta.dataset.pvt] = ta.value.trim();
    });
    if (Object.keys(hand).length) d2.shots[i].prompt_edit = hand;
    else delete d2.shots[i].prompt_edit;
    node.__lcstEditing.delete(shot.id);
    setData(node, d2, true);
  };
}

// ------------------------------------------------------------------ the board (what is made)
const fileURL = (f) => (f ? `${viewURL(f)}&t=${f.t || 0}` : "");

async function refreshBoard(node) {
  const d = getData(node);
  try {
    const j = await api.fetchApi("/lc_h3/story/board", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ story: d, max_shot_seconds: widget(node, "max_shot_seconds")?.value || 20 }),
    }).then((r) => r.json());
    if (j.error) throw new Error(j.error);
    node.__lcst.board = j;
    if (j.making && !makingNow()) setMaking(j.making); // the page was reloaded while a shot is being made
    paintBoard(node);
  } catch (e) {
    console.warn("[LC H3 Story] board:", e.message);
  }
}

// what a take was made with, on its tile: "RefMod ✓ voice ✓ LoRA ✗"
const USED = { refmod: "RefMod", face: "face", outfit: "outfit", place: "place", prop: "prop", look: "look", voice: "voice", line: "🎙 line",
  lora: "LoRA", start: "start frame", end: "end frame", memory: "face memory", carry: "rolls on" };
function usedLine(segs) {
  const used = segs.flatMap((g) => g.used || []);
  const lost = segs.flatMap((g) => g.left_out || []);
  if (!segs.some((g) => g.made)) return "";
  const kinds = Object.keys(USED);
  const bad = kinds.filter((k) => lost.some((x) => x.k === k));
  const good = kinds.filter((k) => used.some((x) => x.k === k) && !bad.includes(k));
  const names = kinds.filter((k) => used.some((x) => x.k === k)).map((k) => {
    const who = [...new Set(used.filter((x) => x.k === k).map((x) => (k === "lora" ? `${loraBase(x.n)}${x.s ? ` at ${x.s}` : ""}` : x.n)).filter(Boolean))];
    return USED[k] + (who.length ? ` (${who.join(", ")})` : "");
  });
  const why = [...new Set(segs.map((g) => g.left_out_text).filter(Boolean))].join(", ");
  const tip = (names.length ? `In this take: ${names.join(", ")}.` : "In this take: your words only.") + (why ? ` Left out: ${why}.` : "");
  return `<div class="us" title="${esc(tip)}">${bad.map((k) => `<b>${USED[k]} ✗</b>`).concat(good.map((k) => `<span>${USED[k]} ✓</span>`)).join(" ") || "<span>words only</span>"}</div>`;
}

function paintBoard(node) {
  const el = node.__lcst?.wrap.querySelector("[data-board]");
  const j = node.__lcst?.board;
  if (!el || !j) return;
  const d = getData(node);
  const by = Object.fromEntries((j.shots || []).map((s) => [s.shot_id, s]));
  el.innerHTML = d.shots.map((s, i) => {
    const b = by[s.id];
    const segs = b?.segments || [];
    const made = segs.length && segs.every((g) => g.made);
    const some = segs.some((g) => g.made);
    const changed = segs.some((g) => g.changed);
    const broken = segs.some((g) => g.broken);
    const locked = segs.some((g) => g.locked);
    const thumb = segs.find((g) => g.thumb)?.thumb;
    // ↻ queued it: queued until its first segment has a take newer than the click
    const qd = node.__lcst.queued?.[s.id];
    if (qd && (segs[0]?.video?.t || 0) >= qd) delete node.__lcst.queued[s.id];
    const queued = !!node.__lcst.queued?.[s.id];
    const now = makingNow();
    const st = now && now.project === d.project && now.shot_id === s.id ? "🎬 making now" : queued ? "⏳ queued" : locked ? "🔒 locked" : broken ? "⚠ join broken: ↻ it" : changed ? "✏️ changed since made" : made ? `✅ made${segs.length > 1 ? ` · ${segs.length} parts` : ""}` : some ? "◐ part made" : "⬜ not made";
    return `<div class="lcst-tile${s.listen ? " ear" : ""}${changed || broken ? " chg" : ""}${locked ? " lck" : ""}"${broken ? ` title="This shot rolls on from shot ${shotNo(d, i - 1)}, which was remade after this take: the join jumps. ↻ this shot to make it carry on from the new ending."` : ""}>
      <div class="th" data-bplay="${i}" style="${thumb ? `background-image:url('${fileURL(thumb)}')` : ""}" title="${some ? "▶ Play" : "Not made yet"}">
        <b>${shotNo(d, i)}</b>${thumb ? "" : "not made"}<span class="st">${st}${segs.some((g) => g.trim) ? " · ✂" : ""}</span></div>${usedLine(segs)}
      <div class="lcst-row">
        <button class="lcst-b" data-bplay="${i}" ${some ? "" : "disabled"} title="Play this shot. In the player: 📌 keeps a frame as the room anchor, ✂ sets where the scene starts and ends">▶</button>
        <button class="lcst-b" data-btakes="${i}" ${segs.some((g) => g.takes) ? "" : "disabled"} title="Takes: see every take of this shot, play them and put an older one back">🎞${Math.max(0, ...segs.map((g) => g.takes || 0)) > 1 ? Math.max(...segs.map((g) => g.takes || 0)) : ""}</button>
        <button class="lcst-b" data-brepair="${i}" ${locked || !made || segs.length > 1 ? "disabled" : ""} title="${segs.length > 1 ? "Repair works on one-part shots: this one is made in parts" : "Repair: a new take of this shot that keeps its last moment, so a keep-rolling shot after it still joins (the old take is kept: 🎞)"}">🩹</button>
        <button class="lcst-b" data-bredo="${i}" ${locked ? "disabled" : ""} title="${made ? "Redo: a whole new take, new ending too. A keep-rolling shot after it then needs ↻ as well (the old take is kept: 🎞)" : "Make this shot"}">↻</button>
        <button class="lcst-b" data-block="${i}" ${some ? "" : "disabled"} title="${locked ? "Unlock" : "Lock: ↻ and redo leave it alone"}">${locked ? "🔒" : "🔓"}</button>
      </div></div>`;
  }).join("") || `<span class="lcst-tip">Add a shot to start.</span>`;
  const mv = node.__lcst.wrap.querySelector("[data-bmovie]");
  if (mv) mv.disabled = !j.movie;
  el.querySelectorAll("[data-bplay]").forEach((b) => (b.onclick = () => {
    const s = d.shots[Number(b.dataset.bplay)];
    const segs = (by[s.id]?.segments || []).filter((g) => g.made);
    if (segs.length) openPlayer(node, segs, s, Number(b.dataset.bplay));
  }));
  el.querySelectorAll("[data-btakes]").forEach((b) => (b.onclick = () => openTakes(node, Number(b.dataset.btakes))));
  el.querySelectorAll("[data-bredo]").forEach((b) => (b.onclick = () => makeShot(node, Number(b.dataset.bredo), "redo")));
  el.querySelectorAll("[data-brepair]").forEach((b) => (b.onclick = () => makeShot(node, Number(b.dataset.brepair), "repair")));
  el.querySelectorAll("[data-block]").forEach((b) => (b.onclick = async () => {
    const s = d.shots[Number(b.dataset.block)];
    const locked = (by[s.id]?.segments || []).some((g) => g.locked);
    try {
      const r = await api.fetchApi("/lc_h3/story/lock", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ project: d.project, shot_id: s.id, locked: !locked }) }).then((x) => x.json());
      if (r.error) throw new Error(r.error);
    } catch (e) {
      status(node, `Lock: ${e.message}`, true);
    }
    refreshBoard(node);
  }));
}

/** 🎞: every take of a shot. Click one to play it, ✅ puts it back on the shot and joins the movie again (no GPU). */
async function openTakes(node, i) {
  const open = document.querySelector(".lcst-play");
  open?.__lcClose ? open.__lcClose() : open?.remove();
  const project = getData(node).project;
  const shot = getData(node).shots[i];
  const box = document.createElement("div");
  box.className = "lcst-play";
  box.innerHTML = `<div class="lcst-row"><b style="color:#eb4">🎞 Shot ${shotNo(getData(node), i)}: takes</b><span data-tinfo class="lcst-tip" style="flex:1"></span>
      <button class="lcst-b" data-close>✕</button></div><video controls></video><div data-tlist></div>`;
  document.body.appendChild(box);
  const v = box.querySelector("video");
  const info = (t, bad) => {
    const e = box.querySelector("[data-tinfo]");
    e.textContent = t;
    e.style.color = bad ? "#ff8a65" : "";
  };
  const close = () => (v.pause(), box.remove());
  box.querySelector("[data-close]").onclick = close;
  box.addEventListener("keydown", (e) => (e.stopPropagation(), e.key === "Escape" && close()), true);
  let busy = false;
  const show = (t, card) => {
    v.src = fileURL(t.video);
    box.querySelectorAll(".tk").forEach((c) => c.classList.toggle("sel", c === card));
  };
  const load = async (text = "") => {
    const j = await api.fetchApi(`/lc_h3/story/takes?project=${encodeURIComponent(project)}&shot_id=${encodeURIComponent(shot.id)}`).then((r) => r.json());
    if (j.error) throw new Error(j.error);
    const parts = j.parts || [];
    const list = box.querySelector("[data-tlist]");
    list.innerHTML = parts.map((p, a) => `${parts.length > 1 ? `<div class="lcst-tip">Part ${p.part} of ${parts.length}</div>` : ""}<div class="tks">${p.takes.map((t, b) => `
      <div class="tk" data-tk="${a}:${b}" title="${esc([t.action, t.left_out_text ? `Left out: ${t.left_out_text}` : ""].filter(Boolean).join("\n"))}">
        <div class="th" style="${t.thumb ? `background-image:url('${fileURL(t.thumb)}')` : ""}"></div>
        <div class="in"><b>Take ${t.take}</b> ${t.live ? `<span class="live">● in the movie</span>` : ""}<br>${esc(t.when)} · ${t.seconds} s${t.upscaled ? " · upscaled" : ""}<br>Seed ${esc(t.seed)}</div>
        ${t.live ? "" : `<button class="lcst-b" data-tuse="${a}:${b}" ${p.locked ? "disabled" : ""} title="${p.locked ? "This shot is locked 🔒. Unlock it on its tile first." : "This take goes back on the shot, with its own sound and latent. The one in the movie now stays in this list."}">✅ Use this take</button>`}
      </div>`).join("")}</div>`).join("") || `<div class="lcst-tip">No takes yet.</div>`;
    const at = (k) => k.split(":").map(Number);
    list.querySelectorAll("[data-tk]").forEach((c) => (c.onclick = () => {
      const [a, b] = at(c.dataset.tk);
      show(parts[a].takes[b], c);
      v.play().catch(() => {});
    }));
    list.querySelectorAll("[data-tuse]").forEach((btn) => (btn.onclick = async (e) => {
      e.stopPropagation();
      if (busy) return;
      busy = true;
      const [a, b] = at(btn.dataset.tuse);
      const t = parts[a].takes[b];
      btn.disabled = true;
      btn.textContent = "⏳ putting it back…";
      v.pause();
      v.removeAttribute("src"); // an open file can't be moved on Windows
      v.load();
      try {
        const r = await api.fetchApi("/lc_h3/story/take_use", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ project, shot_id: shot.id, part: parts[a].part, take: t.take, workflow: app.graph.serialize() }) }).then((x) => x.json());
        if (r.error) throw new Error(r.error);
        const msg = `Take ${t.take} is back on shot ${shotNo(getData(node), i)}.` + (r.joining ? " ⏳ Joining the movie again." : "");
        status(node, msg);
        await load(msg);
      } catch (err) {
        await load().catch(() => {});
        info(err.message, true);
      } finally {
        busy = false;
        refreshBoard(node);
      }
    }));
    const first = list.querySelector("[data-tk]");
    if (first) show(parts[Number(first.dataset.tk.split(":")[0])].takes[0], first);
    info(text || "Click a take to play it.");
  };
  try {
    await load();
  } catch (e) {
    info(e.message, true);
  }
}

/** The movie again with the cuts made in the player, in the background: "lc_h3_joined" says when it's done. */
async function joinAgain(node, project) {
  try {
    const r = await api.fetchApi("/lc_h3/story/join", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ project, workflow: app.graph.serialize() }) }).then((x) => x.json());
    if (r.error) throw new Error(r.error);
    status(node, r.joining ? "⏳ Joining the movie with your cuts. 🎬 shows it when it's done." : r.later ? "✂ Cuts saved. The movie gets them when the shot being made is done." : "✂ Cuts saved. The movie gets them with the next shot you make.");
  } catch (e) {
    status(node, `✂ Cuts saved, but the movie was not joined: ${e.message}`, true);
  }
}

api.addEventListener("lc_h3_joined", ({ detail }) => {
  for (const n of everyNode()) {
    if (!isStory(n) || !n.__lcst || getData(n).project !== detail?.project) continue;
    status(n, detail.problem ? `⚠️ The movie was not joined again: ${detail.problem}` : "🎬 The movie is joined again.", !!detail.problem);
    refreshBoard(n);
  }
});

/** ▶: the shot's parts one after the other (the parts the movie uses); 📌 grabs the frame on screen as an anchor of
 * the shot's place, ✂ sets where the movie cuts into and out of the shot. */
function openPlayer(node, segs, shot, i, movie) {
  const open = document.querySelector(".lcst-play");
  open?.__lcClose ? open.__lcClose() : open?.remove();
  const box = document.createElement("div");
  box.className = "lcst-play";
  box.innerHTML = `<div class="lcst-row"><b style="color:#eb4">${movie ? "🎬 The movie" : `Shot ${shotNo(getData(node), i)}`}</b><span data-pinfo class="lcst-tip" style="flex:1"></span>
      ${movie ? "" : `<button class="lcst-b" data-pin title="Room anchor: this frame is shown to H3 as a reference for the shot's place (who sits where, the furniture), so later shots there keep the room. It does not start any shot.">📌 Room anchor</button>`}
      ${movie ? "" : `<button class="lcst-b" data-cutin title="Start scene here: the movie cuts into this shot at this frame. Nothing is made again, and the take keeps every frame.">✂ Start scene here</button>
      <button class="lcst-b" data-cutout title="End scene here: the movie cuts away from this shot after this frame. Nothing is made again, and the take keeps every frame.">✂ End scene here</button>
      <button class="lcst-b" data-cutoff title="Use the whole shot again">↺ Whole shot</button>`}
      <button class="lcst-b" data-close>✕</button></div><video controls autoplay></video>`;
  document.body.appendChild(box);
  const v = box.querySelector("video");
  let k = 0;
  const showCut = () => {
    const [a, z] = segs[k].trim || [];
    box.querySelector("[data-pinfo]").textContent = [segs.length > 1 ? `part ${k + 1} of ${segs.length}` : "", segs[k].trim ? `✂ the movie uses ${(a / 24).toFixed(2)} to ${(z / 24).toFixed(2)} s` : ""].filter(Boolean).join(" · ");
    if (movie) return;
    const [noIn, noOut] = segs[k].cant_cut || ["", ""];
    for (const [sel, why] of [["[data-cutin]", noIn], ["[data-cutout]", noOut]]) {
      const btn = box.querySelector(sel);
      const tip = btn.dataset.tip || (btn.dataset.tip = btn.title);
      btn.disabled = !!why;
      btn.title = why || tip;
    }
    box.querySelector("[data-cutoff]").style.display = segs[k].trim ? "" : "none";
  };
  const play = () => {
    v.src = fileURL(segs[k].video);
    v.onloadedmetadata = () => segs[k].trim && (v.currentTime = segs[k].trim[0] / 24 + 0.001); // it plays what the movie uses
    was = 0;
    showCut();
  };
  const next = () => {
    if (k < segs.length - 1) {
      k += 1;
      play();
    }
  };
  // it stops where the cut is; drag past it to see the rest and move the cut
  let was = 0;
  v.onseeking = () => (was = v.currentTime); // a jump is not a crossing
  v.ontimeupdate = () => {
    const end = segs[k].trim ? segs[k].trim[1] / 24 : 0;
    const crossed = end && !v.paused && was < end && v.currentTime >= end && v.currentTime - was < 0.6;
    was = v.currentTime;
    if (!crossed) return;
    v.pause();
    v.currentTime = end - 0.02;
    next();
  };
  v.onended = next;
  play();
  let cutsMade = false;
  const close = () => {
    box.remove();
    if (cutsMade) joinAgain(node, getData(node).project);
  };
  box.__lcClose = close;
  box.querySelector("[data-close]").onclick = close;
  box.addEventListener("keydown", (e) => (e.stopPropagation(), e.key === "Escape" && close()), true);
  const grab = async () => {
    v.pause();
    const d = getData(node);
    const j = await api.fetchApi("/lc_h3/anchor", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ project: d.project, index: segs[k].index, time: v.currentTime }) }).then((r) => r.json());
    if (j.error) throw new Error(j.error);
    const [sub, name] = [j.file.slice(0, j.file.lastIndexOf("/")), j.file.slice(j.file.lastIndexOf("/") + 1)];
    return { d, pic: { type: "input", subfolder: sub, filename: name } };
  };
  // the buttons answer on themselves (the Story node's status line is often off screen behind the player): working,
  // then green with what happened, or red with why; plus a toast. The player stays open for the room anchor (add a few)
  const feedback = (btn, state, text, busy, toastText) => {
    const label = btn.dataset.label || (btn.dataset.label = btn.textContent);
    btn.disabled = state === "busy";
    btn.textContent = state === "busy" ? busy || "⏳ grabbing the frame…" : text;
    btn.style.background = state === "ok" ? "#1e6b3a" : state === "err" ? "#7a2222" : "";
    btn.style.borderColor = state === "ok" ? "#3fbf6f" : state === "err" ? "#e05555" : "";
    if (state !== "busy") {
      clearTimeout(btn.__lcReset);
      btn.__lcReset = setTimeout(() => ((btn.textContent = label), (btn.style.background = ""), (btn.style.borderColor = ""), (btn.disabled = false), showCut()), 2500);
      try {
        app.extensionManager?.toast?.add({ severity: state === "ok" ? "success" : "error", summary: "LC H3 Story", detail: toastText || text, life: toastText ? 7000 : 4000 });
      } catch (_e) {}
    }
  };
  box.querySelector("[data-pin]")?.addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    feedback(btn, "busy");
    try {
      const { d, pic } = await grab();
      const place = shotPlace(d, i);
      if (!place) throw new Error("This shot has no place to add the anchor to.");
      place.anchors = [...(place.anchors || []), pic];
      setData(node, d, true);
      const msg = `📌 Room anchor ${place.anchors.length} added to ${place.name} (${v.currentTime.toFixed(2)} s of shot ${shotNo(getData(node), i)})`;
      status(node, msg + ".");
      feedback(btn, "ok", `✅ ${msg}`);
    } catch (err) {
      status(node, err.message, true);
      feedback(btn, "err", `⚠ ${err.message}`);
    }
  });
  // ✂ where the movie cuts into and out of this take: saved with the take, the movie is joined again
  const sendCut = async (btn, what, done) => {
    v.pause();
    feedback(btn, "busy", "", "⏳ saving the cut…");
    try {
      const d = getData(node);
      const r = await api.fetchApi("/lc_h3/story/trim", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ project: d.project, index: segs[k].index, ...what }) }).then((x) => x.json());
      if (r.error) throw new Error(r.error);
      segs[k].trim = r.first || r.end < r.frames ? [r.first, r.end] : null;
      showCut();
      const msg = `${done} Shot ${shotNo(d, i)} is ${((r.end - r.first) / 24).toFixed(2)} s in the movie. Close the player and the movie is joined with your cuts.` + (r.note ? ` ⚠️ ${r.note}` : "");
      cutsMade = true;
      status(node, msg);
      feedback(btn, "ok", "✅ cut saved", undefined, msg);
      refreshBoard(node);
    } catch (err) {
      status(node, err.message, true);
      feedback(btn, "err", `⚠ ${err.message}`);
    }
  };
  const frameNow = () => Math.floor(v.currentTime * 24 + 0.01);
  if (!movie) {
    box.querySelector("[data-cutin]").onclick = (e) => sendCut(e.currentTarget, { first: frameNow() }, "✂ Starts here.");
    box.querySelector("[data-cutout]").onclick = (e) => sendCut(e.currentTarget, { end: frameNow() + 1 }, "✂ Ends here.");
    box.querySelector("[data-cutoff]").onclick = (e) => sendCut(e.currentTarget, { whole: true }, "↺ The whole shot again.");
  }
}

function findSegment() {
  return everyNode(true).filter((n) => (n.type === "LCH3Segment" || n.type === "LCH3Make") && n.mode !== 2 && n.mode !== 4);
}

/** One run of the Segment / Make node on segment `index` as a redo of that segment only (redo_after = just this
 * segment); every widget goes back right after the run is queued. */
async function redoSegment(index, redoAfter = "just this segment") {
  const segNodes = findSegment();
  if (segNodes.length !== 1) throw new Error(segNodes.length ? "More than one LC H3 Segment is on: set its index by hand." : "No LC H3 Segment in this workflow.");
  const seg = segNodes[0];
  const get = (name) => seg.widgets?.find((x) => x.name === name)?.value;
  const set = (name, val) => {
    const w = seg.widgets?.find((x) => x.name === name);
    if (w && val !== undefined) (w.value = val), w.callback?.(val);
  };
  // under the LC queue lock: a card picture or the chain's next shot can't be read off the graph while it's switched
  return withQueueLock(async () => {
    const before = { index: get("index"), make: get("make"), redo_after: get("redo_after") };
    set("index", index);
    set("make", "redo");
    set("redo_after", redoAfter);
    try {
      return await submitChecked((out) => (makesShots(out) ? null : "The shot wasn't queued: Make is switched off in the workflow."));
    } finally {
      // the queued run keeps redo; the node goes back, so the next Run makes all remaining / your changes again
      set("make", before.make === "redo" ? "all remaining" : before.make);
      set("index", before.index);
      set("redo_after", before.redo_after);
    }
  });
}
window.__lcH3RedoSegment = redoSegment; // the segment chain makes a long shot's later parts with it

/** ↻: remakes this shot and nothing after it (its own parts, when it is longer than max_shot_seconds). The shots after
 * it are kept as they are and the movie is joined again with the new take; a keep-rolling shot after it no longer
 * joins smoothly until it is remade too (user rule 2026-11-07: "If I hit redo on one segment, it does not keep going"). */
async function makeShot(node, i, how = "redo") {
  const n = findSegment().length;
  if (n !== 1) return status(node, n ? "More than one LC H3 Segment is on: set its index by hand." : "No LC H3 Segment in this workflow.", true);
  await saveProject(node);
  await refreshBoard(node);
  const d = getData(node);
  const shotsB = node.__lcst.board?.shots || [];
  const b = shotsB.find((s) => s.shot_id === d.shots[i].id);
  const segs = (b?.segments || []).map((x) => x.index).filter(Boolean);
  if (!segs.length) return status(node, "Could not find that shot in the saved plan. 💾 Save and try again.", true);
  // a cut back to an earlier setup copies that shot's first frame: ↻ on it first would copy the old one
  const from = shotsB.find((s) => b.segments[0].opens_on && s.segments.some((g) => g.index === b.segments[0].opens_on));
  const old = from && from !== b && !from.segments.some((g) => g.locked) // 🔒 = keep it as it is
    && (!from.segments[0].made || from.segments[0].changed)
    && !node.__lcst.queued?.[from.shot_id] && makingNow()?.shot_id !== from.shot_id;
  if (old && node.__lcst.warnedFrom !== `${b.shot_id}|${from.shot_id}`) {
    node.__lcst.warnedFrom = `${b.shot_id}|${from.shot_id}`;
    const a = shotNo(d, d.shots.findIndex((s) => s.id === from.shot_id));
    return status(node, `⚠️ Shot ${shotNo(d, i)} opens on shot ${a}'s first frame, and shot ${a} needs to be made again. ↻ shot ${a} first. (↻ here again makes it anyway.)`, true);
  }
  node.__lcst.warnedFrom = "";
  const nb = d.shots[i + 1] && shotsB.find((s) => s.shot_id === d.shots[i + 1].id);
  const rollsOn = !!(nb?.segments?.[0]?.made && nb.segments[0].mode === "CONTINUE");
  const repair = how === "repair" && segs.length === 1 && (b?.segments || []).every((g) => g.made);
  status(node, repair ? `🩹 Repairing shot ${shotNo(d, i)}: new take, same ending${rollsOn ? `, so shot ${shotNo(d, i + 1)} still joins` : ""}.`
    : `↻ Making shot ${shotNo(d, i)} (segment ${segs[0]}${segs.length > 1 ? `-${segs[segs.length - 1]}` : ""}).${rollsOn ? ` ⚠ Shot ${shotNo(d, i + 1)} will need ↻ too.` : " Nothing after it is touched."}`);
  try {
    const at = Math.floor(Date.now() / 1000);
    window.__lcH3Only = { project: d.project, rest: segs.slice(1) }; // the chain stops once these are made
    await redoSegment(segs[0], repair ? "repair (keep its ending)" : "just this segment");
    node.__lcst.queued = { ...(node.__lcst.queued || {}), [d.shots[i].id]: at };
    paintBoard(node);
  } catch (e) {
    window.__lcH3Only = null;
    status(node, e.message, true);
  }
}

// ------------------------------------------------------------------ 🎛 shot LoRAs
let loraList = null; // every file under models/loras, asked once
function loadLoras(node) {
  if (loraList) return;
  loraList = [];
  api.fetchApi("/models/loras").then((r) => r.json()).then((l) => { loraList = Array.isArray(l) ? l : []; render(node); }).catch(() => {});
}

const loraBase = (n) => String(n || "").split(/[\\/]/).pop().replace(/\.safetensors$/, "");

// ⚠️ wrong base model on a shot LoRA: LC123's check (window.LC123LoraFit, when LC123 is installed) against the model
// LC H3 Make gets. Asked again only when that model or the set of shot LoRAs changes.
let loraFits = {}; // lora name -> {warn, tip}
let loraFitSig = "";
function pollLoraFits() {
  const fit = window.LC123LoraFit;
  if (!fit) return;
  const stories = everyNode().filter((n) => n.type === NODE && n.__lcst);
  const loras = [...new Set(stories.flatMap((n) => (getData(n).shots || []).flatMap((s) => (s.loras || []).map((x) => x.lora))).filter(Boolean))];
  const make = findSegment().find((n) => n.type === "LCH3Make") || findSegment()[0];
  let model = null;
  try {
    model = make ? fit.modelFor(make) : null;
  } catch (_) {}
  const sig = model && loras.length ? JSON.stringify(model) + "|" + loras.join("|") : "";
  if (sig === loraFitSig) return;
  loraFitSig = sig;
  const done = (f) => {
    if (loraFitSig !== sig) return; // something changed while it was asked
    const before = JSON.stringify(loraFits);
    loraFits = f || {};
    if (JSON.stringify(loraFits) !== before) stories.forEach((n) => render(n));
  };
  if (!sig) return done({});
  fit.fits(model, loras).then(done).catch(() => {});
}
const loraWarn = (name) => {
  const f = name ? loraFits[name] : null;
  return f?.warn ? `<span title="${esc(f.tip)}" style="cursor:help">⚠️</span>` : "";
};

/** The shot's own LoRAs: on top of the base LoRAs in the pipe, for this shot only. A keep-rolling shot uses its cut's.
 * Picked the same way as in the LC LoRA Loader (LC123's folder picker, ◀ strength ▶ and ℹ Info, via window.LC123LoraUI);
 * the controls are mounted after the card is drawn (mountLoraControls). */
function loraRows(s, i, rs) {
  const src = rs ? rs[0] : s;
  const list = src.loras || [];
  if (rs) return list.length ? `<div class="lcst-row"><span class="lcst-tip" title="Keep rolling uses the LoRAs of shot ${rs[1]}: a new LoRA mid-roll jumps at the join. Change them on shot ${rs[1]}, or make this a cut.">🎛 ${list.map((x) => `${loraWarn(x.lora)}${esc(loraBase(x.lora))} ${x.strength}`).join(" · ")} 🔒</span></div>` : "";
  const ui = window.LC123LoraUI;
  return `<div class="lcst-row" style="flex-wrap:wrap;gap:4px">
    ${list.map((x, k) => `<span class="lcst-lora" style="display:inline-flex;align-items:center;gap:4px">
      ${loraWarn(x.lora)}<button class="lcst-b" data-slp="${i}|${k}" style="max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(x.lora ? x.lora.replace(/\\/g, "/") : "Pick a LoRA")}">🎛 ${x.lora ? esc(loraBase(x.lora)) : "pick a LoRA…"}</button>
      ${ui ? `<span data-slstr="${i}|${k}"></span>` : `<input class="lcst-sec" data-sls="${i}|${k}" value="${esc(x.strength)}" title="Strength">`}
      ${ui ? `<button class="lcst-b" data-sli="${i}|${k}" title="${x.lora ? "Trigger words (from the file's own metadata)" : "Pick a LoRA first, then ℹ shows its trigger words"}" style="color:#9cf;${x.lora ? "" : "opacity:.5"}">ℹ</button>` : ""}
      <button class="lcst-b" data-sld="${i}|${k}" title="Take this LoRA off the shot" style="color:#e88">✕</button></span>`).join("")}
    <button class="lcst-b" data-sla="${i}" title="Add a LoRA to this shot only (character, outfit, backdrop, style, action...). It goes on top of the base LoRAs and comes off for the next cut.">🎛 ${list.length ? "+" : "LoRA for this shot"}</button>
  </div>`;
}

/** After render: LC123's folder picker on each 🎛 button, its ◀ strength ▶ control and ℹ Info popover. */
function mountLoraControls(wrap, d, save) {
  const ui = window.LC123LoraUI;
  const at = (v) => v.split("|").map(Number);
  wrap.querySelectorAll("[data-slp]").forEach((b) => (b.onclick = (e) => {
    e.stopPropagation();
    const [i, k] = at(b.dataset.slp);
    const row = d.shots[i].loras[k];
    if (ui) ui.pickLora(b, () => row.lora, (full) => { row.lora = full; save(true); });
  }));
  if (!ui) return;
  wrap.querySelectorAll("[data-slstr]").forEach((sp) => {
    const [i, k] = at(sp.dataset.slstr);
    const row = d.shots[i].loras[k];
    const ctl = ui.makeStrength(() => row.strength ?? 1, (v) => { row.strength = v; save(false); });
    sp.replaceWith(ctl.wrap);
  });
  wrap.querySelectorAll("[data-sli]").forEach((b) => (b.onclick = (e) => {
    e.stopPropagation();
    const [i, k] = at(b.dataset.sli);
    const name = d.shots[i].loras[k].lora;
    if (name) ui.showInfoPopover(b, name); // always shown: the trigger words are what a character LoRA needs
    else b.parentElement.querySelector("[data-slp]")?.click(); // no LoRA yet: open the picker
  }));
}

// ------------------------------------------------------------------ ✨ Write the story
let modelList = null; // {models, default}, asked once

async function fillModels(sel, d) {
  try {
    modelList = modelList || (await api.fetchApi("/lc_h3/story/models").then((r) => r.json()));
  } catch (_) {
    modelList = { models: [], default: "" };
  }
  const list = modelList.models || [];
  const cur = d.model && list.includes(d.model) ? d.model : modelList.default;
  sel.innerHTML = list.length ? opts(list, cur, Object.fromEntries(list.map((m) => [m, m.split("/").pop()]))) : `<option value="">no models in models/LLM</option>`;
  sel.title = `${cur || ""}\nThe model ✨ writes with (any text model under models/LLM). It loads for the one answer and unloads after.`;
}

function openWriter(node) {
  document.querySelector(".lcst-pick")?.remove();
  const d = getData(node);
  const has = d.shots.some((s) => String(s.action || s.line || "").trim());
  const box = document.createElement("div");
  box.className = "lcst-pick";
  box.style.inset = "12% 20%";
  box.innerHTML = `<div class="lcst-pick-top"><b style="color:#eb4">✨ Write the story</b><span style="flex:1"></span><button class="lcst-b" data-close>✕</button></div>
    <div style="padding:10px;display:flex;flex-direction:column;gap:8px;flex:1;min-height:0">
      <span class="lcst-tip">Who, where, what happens, how it ends. Add a length if you want one ("6 shots", "about 40 seconds").</span>
      <textarea data-pitch style="flex:1;min-height:120px;background:#1e1e1e;color:#ddd;border:1px solid #444;border-radius:4px;padding:6px;font:13px Arial,sans-serif;resize:none"
        placeholder="Nova and Anika meet for coffee in a small French cafe. Anika tells a story that goes too far, Nova laughs it off, then gets up and leaves her sitting there.">${esc(d.pitch || "")}</textarea>
      ${has ? `<span class="lcst-warn">⚠️ This replaces the cast, places and shots. Pictures, voices and 360 panoramas on cards with the same name stay.</span>` : ""}
      <div class="lcst-row"><label class="lcst-tip" title="Off: the writer as always. On: adult scenes are allowed, the same rule as LC Vision's NSFW style tag. Saved with the project."><input type="checkbox" data-nsfw${d.nsfw ? " checked" : ""}> 🔞 NSFW</label>
        <span class="lcst-tip" data-wstatus style="flex:1"></span><button class="lcst-b" data-go style="color:#eb4;padding:4px 14px">✨ Write</button></div>
    </div>`;
  document.body.appendChild(box);
  const ta = box.querySelector("[data-pitch]");
  ta.focus();
  const close = () => box.remove();
  box.querySelector("[data-close]").onclick = close;
  box.addEventListener("keydown", (e) => (e.stopPropagation(), e.key === "Escape" && close()), true);
  box.querySelector("[data-go]").onclick = async () => {
    const go = box.querySelector("[data-go]");
    const st = box.querySelector("[data-wstatus]");
    const model = node.__lcst.wrap.querySelector("[data-model]")?.value || d.model || modelList?.default || "";
    if (!ta.value.trim()) return (st.textContent = "Write a pitch first.");
    go.disabled = true;
    const t0 = Date.now();
    const tick = setInterval(() => (st.textContent = `✨ Writing with ${model.split("/").pop()}… ${Math.round((Date.now() - t0) / 1000)} s`), 500);
    try {
      const start = await api.fetchApi("/lc_h3/story/write", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pitch: ta.value, model, story: getData(node), max_shot_seconds: widget(node, "max_shot_seconds")?.value || 20,
                               nsfw: !!box.querySelector("[data-nsfw]")?.checked }),
      }).then((r) => r.json());
      if (start.error) throw new Error(start.error);
      // the model writes in the background: ask every 2 s (short requests, so no proxy or wrapper can time them out)
      let j = { done: false }, misses = 0;
      while (!j.done) {
        await sleep(2000);
        try {
          j = await api.fetchApi(`/lc_h3/story/write/${start.job}`).then((r) => r.json());
          misses = 0;
        } catch (err) {
          if (++misses > 15) throw new Error("Lost touch with ComfyUI while the story was being written. Is it still running?");
        }
      }
      if (j.error) throw new Error(j.error);
      setData(node, { ...blank(), outfits: getData(node).outfits, props: getData(node).props, ...j.story, pitch: ta.value, model, nsfw: !!box.querySelector("[data-nsfw]")?.checked }, true); // the writer doesn't make props: keep yours
      status(node, `✨ Wrote ${j.story.shots.length} shots in ${Math.round((Date.now() - t0) / 1000)} s. Everything is yours to edit now.`);
      close();
    } catch (e) {
      st.textContent = e.message;
      st.className = "lcst-stop";
      go.disabled = false;
    } finally {
      clearInterval(tick);
    }
  };
}

// ------------------------------------------------------------------ project row
/** A small dropdown under a button: closes on a click outside or Escape. */
function openMenu(anchor, html, onClose) {
  document.querySelector(".lcst-menu")?.remove();
  const menu = document.createElement("div");
  menu.className = "lcst-menu";
  menu.innerHTML = html;
  document.body.appendChild(menu);
  const r = anchor.getBoundingClientRect();
  menu.style.left = Math.min(r.left, innerWidth - menu.offsetWidth - 8) + "px";
  menu.style.top = Math.min(r.bottom + 4, innerHeight - menu.offsetHeight - 8) + "px";
  const close = () => {
    menu.remove();
    onClose?.();
    document.removeEventListener("pointerdown", outside, true);
  };
  const outside = (e) => !menu.contains(e.target) && close();
  setTimeout(() => document.addEventListener("pointerdown", outside, true), 0);
  menu.addEventListener("keydown", (e) => (e.stopPropagation(), e.key === "Escape" && close()), true);
  return { menu, close };
}

/** 🎤 on a cast card: your own clip, or a voice that comes with the pack (▶ to listen). */
async function openVoiceMenu(node, d, anchor, save, uploadOwn) {
  let list = [];
  try {
    list = (await api.fetchApi("/lc_h3/story/pack_voices").then((r) => r.json())).voices || [];
  } catch (_) {}
  if (!list.length) return uploadOwn();
  let player = null;
  const { menu, close } = openMenu(anchor, `<div class="it" data-own>⬆ My own clip…</div>` + list.map((v, k) =>
    `<div class="it" data-v="${k}" title="${esc(v.about)}" style="display:flex;gap:6px;align-items:center"><button class="lcst-b" data-hear="${k}" title="Listen">▶</button><span style="flex:1">${esc(v.name)}</span></div>`).join(""),
    () => player?.pause());
  menu.querySelector("[data-own]").onclick = () => (close(), uploadOwn());
  menu.querySelectorAll("[data-hear]").forEach((b) => (b.onclick = (e) => {
    e.stopPropagation();
    const was = b.textContent === "⏸";
    player?.pause();
    menu.querySelectorAll("[data-hear]").forEach((x) => (x.textContent = "▶"));
    if (was) return;
    player = new Audio(api.apiURL(`/lc_av/voice_file?name=${encodeURIComponent(list[Number(b.dataset.hear)].file)}`));
    player.onended = () => (b.textContent = "▶");
    b.textContent = "⏸";
    player.play().catch(() => (b.textContent = "▶"));
  }));
  menu.querySelectorAll("[data-v]").forEach((it) => (it.onclick = async () => {
    const v = list[Number(it.dataset.v)];
    close();
    try {
      const r = await api.fetchApi("/lc_h3/story/pack_voice", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ project: d.project, name: v.file }) }).then((x) => x.json());
      if (r.error) throw new Error(r.error);
      d.cast[Number(anchor.dataset.voice)].voice = r.slot;
      save(true);
      status(node, `🎤 ${v.name} is the voice now.`);
    } catch (e) {
      status(node, e.message, true);
    }
  }));
}

/** 💾 on a card: its words, pictures and voice into the LC Showrunner Library. A card saved before asks first. */
async function saveCard(node, kind, card, anchor, replace = false) {
  try {
    const r = await api.fetchApi("/lc_h3/library/save_card", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kind, card, replace }) }).then((x) => x.json());
    if (r.error) throw new Error(r.error);
    if (r.exists) {
      const { menu, close } = openMenu(anchor, `<span class="lcst-tip">${esc(r.name)} is in your Library already.</span>
        <div class="it" data-yes>💾 Update it</div><div class="it" data-no>Leave it</div>`);
      menu.querySelector("[data-yes]").onclick = () => (close(), saveCard(node, kind, card, anchor, true));
      menu.querySelector("[data-no]").onclick = close;
      return;
    }
    status(node, `💾 ${r.name} is in your Library (${r.files} file${r.files === 1 ? "" : "s"}).`);
  } catch (e) {
    status(node, e.message, true);
  }
}

/** 📚 Saved: the cards you saved with 💾. A click adds one to this story. */
async function openSavedCards(node, d, kind, anchor, save) {
  let list = [];
  try {
    list = (await api.fetchApi(`/lc_h3/library/cards?kind=${kind}&t=${Date.now()}`).then((r) => r.json())).cards || [];
  } catch (_) {}
  const { menu, close } = openMenu(anchor, list.length ? list.map((x, k) => {
    const pic = x.card.picture || x.card.outfit_picture || x.card.panorama;
    return `<div class="it" data-k="${k}" style="display:flex;gap:8px;align-items:center">${pic ? `<img src="${viewURL(pic)}&preview=webp;60" style="width:36px;height:36px;object-fit:cover;border-radius:3px">`
      : `<span style="width:36px"></span>`}<span style="flex:1">${esc(x.card.name || x.folder)}${x.missing.length ? ` <span class="lcst-warn">⚠️ ${x.missing.length} missing</span>` : ""}</span></div>`;
  }).join("") : `<span class="lcst-tip">Nothing saved yet. 💾 on a card puts it here.</span>`);
  menu.querySelectorAll("[data-k]").forEach((it) => (it.onclick = () => {
    const card = list[Number(it.dataset.k)].card;
    close();
    if (d[kind].some((x) => String(x.name || "").trim().toLowerCase() === String(card.name || "").trim().toLowerCase())) {
      return status(node, `${card.name} is in this story already.`, true);
    }
    const base = { cast: { who: "woman", look: "", picture: null, voice: null }, outfits: { who: "", description: "", picture: null },
      places: { description: "", sound: "", picture: null, anchors: [] }, props: { description: "", picture: null } }[kind];
    d[kind].push({ ...base, ...card, id: uid({ cast: "c", outfits: "o", places: "p", props: "r" }[kind]) });
    save(true);
    status(node, `📚 ${card.name} added.`);
  }));
}

/** 📂 Load: the saved projects, newest first, as a dropdown. */
async function loadProject(node, anchor) {
  let list = [];
  try {
    list = (await api.fetchApi(`/lc_h3/story/projects?t=${Date.now()}`).then((r) => r.json())).projects || [];
  } catch (_) {}
  const cur = getData(node).project;
  const { menu, close } = openMenu(anchor, list.length
    ? list.map((n) => `<div class="it${n === cur ? " on" : ""}" data-n="${esc(n)}">${esc(n)}</div>`).join("")
    : `<span class="lcst-tip">No saved projects yet.</span>`);
  menu.querySelectorAll("[data-n]").forEach((it) => (it.onclick = () => (close(), openProject(node, it.dataset.n))));
}

/** 💾 Save as: a variant of the project under a new name (its made shots come along); this node switches to it. */
function saveProjectAs(node, anchor) {
  const d = getData(node);
  const { menu, close } = openMenu(anchor, `<div class="lcst-row"><input data-as value="${esc(`${d.project || "project"} v2`)}" style="width:190px" placeholder="new project name">
    <button class="lcst-b pri" data-asgo>Save</button></div>
    <div class="lcst-tip">Copies the whole project (made shots too). The original stays as it is.</div>`);
  const input = menu.querySelector("[data-as]");
  input.focus();
  input.select();
  const go = async () => {
    const name = input.value.trim();
    if (!name) return;
    close();
    status(node, `Saving a copy as "${name}"…`);
    try {
      const j = await api.fetchApi("/lc_h3/story/save_as", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ story: d, name, max_shot_seconds: widget(node, "max_shot_seconds")?.value || 20 }) }).then((r) => r.json());
      if (j.error) throw new Error(j.error);
      setData(node, { ...d, ...(j.story || {}), project: j.project }, true); // its cards point at the copy's own files
      markSaved(node, j.saved);
      status(node, `Saved as "${j.project}"${j.copied ? " (made shots copied)" : ""}. You're working on the copy now.`);
      refreshBoard(node);
    } catch (e) {
      status(node, e.message, true);
    }
  };
  menu.querySelector("[data-asgo]").onclick = go;
  input.addEventListener("keydown", (e) => e.key === "Enter" && go());
}

/** 📦 Export: the whole project as one zip for another computer (story, plan, settings and every picture it uses,
 * which live in ComfyUI's input folder). Saves first, so the zip has what is on the board. */
function exportProject(node, anchor) {
  const d = getData(node);
  if (!String(d.project || "").trim()) return status(node, "✋ Name the project and 💾 Save it first.", true);
  const { menu, close } = openMenu(anchor, `<div class="lcst-tip" style="max-width:300px">One zip with the story, plan and every picture
      the project uses. 📥 Import it on the other computer.</div>
    <label class="lcst-row" style="gap:6px"><input type="checkbox" data-r checked> Include the renders (every take and the movie: much bigger)</label>
    <div class="lcst-row"><button class="lcst-b pri" data-go>📦 Export</button></div>`);
  menu.querySelector("[data-go]").onclick = async () => {
    const renders = menu.querySelector("[data-r]").checked;
    close();
    await saveProject(node);
    const project = getData(node).project;
    status(node, `Packing "${project}"${renders ? " with its renders" : ""}…`);
    try {
      const r = await api.fetchApi(`/lc_h3/story/export?project=${encodeURIComponent(project)}&renders=${renders ? 1 : 0}&t=${Date.now()}`);
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || r.statusText);
      const blob = await r.blob();
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${project}.zip`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 60000);
      status(node, `"${project}.zip" is in your downloads (${(blob.size / 2 ** 20).toFixed(1)} MB).`);
    } catch (e) {
      status(node, `Not exported: ${e.message}`, true);
    }
  };
}

/** 📥 Import: a zip from 📦 Export. Its pictures go back into the input folder, the project into output/LC_H3, and
 * this node opens it. A taken name asks: import under a new name, or replace (the old folder is kept in _replaced). */
function importProject(node, anchor) {
  const pick = document.createElement("input");
  pick.type = "file";
  pick.accept = ".zip";
  pick.onchange = async () => {
    const file = pick.files?.[0];
    if (!file) return;
    const send = (name = "", overwrite = false) => {
      const fd = new FormData();
      fd.append("name", name);
      fd.append("overwrite", overwrite ? "1" : "0");
      fd.append("file", file);
      return api.fetchApi("/lc_h3/story/import", { method: "POST", body: fd })
        .then(async (r) => ({ status: r.status, ...(await r.json().catch(() => ({ error: r.statusText }))) }))
        .catch((e) => ({ status: 0, error: String(e) }));
    };
    const done = async (r) => {
      if (r.error) return status(node, `Not imported: ${r.error}`, true);
      await openProject(node, r.project); // like 📂 Load: the board it replaces is not saved for you
      const parts = [`${r.pictures} picture${r.pictures === 1 ? "" : "s"} added`];
      if (r.already_here) parts.push(`${r.already_here} already here`);
      if (r.renamed?.length) parts.push(`${r.renamed.length} renamed (another picture had the name)`);
      const msg = `Imported "${r.project}": ${parts.join(", ")}.${r.missing?.length ? ` ⚠ ${r.missing.length} missing.` : ""}${r.models_missing?.length ? ` ⚠️ Not on this computer: ${r.models_missing.join(", ")}.` : ""}`;
      const gaps = !!(r.missing?.length || r.models_missing?.length);
      status(node, msg, gaps);
      toast(gaps ? "warn" : "success", msg);
    };
    status(node, `Importing ${file.name}…`);
    const r = await send();
    if (r.status !== 409) return done(r);
    status(node, `A project called "${r.exists}" is already here.`, true);
    const { menu, close } = openMenu(anchor, `<div class="lcst-tip" style="max-width:300px">A project called <b>${esc(r.exists)}</b> is
        already on this computer. Replace keeps the old folder in output/LC_H3/_replaced, nothing is deleted.</div>
      <div class="lcst-row"><button class="lcst-b pri" data-new>Import as ${esc(r.suggest)}</button>
        <button class="lcst-b" data-rep>Replace ${esc(r.exists)}</button></div>`);
    menu.querySelector("[data-new]").onclick = async () => (close(), done(await send(r.suggest)));
    menu.querySelector("[data-rep]").onclick = async () => (close(), done(await send(r.exists, true)));
  };
  pick.click();
}

/** 1248 x 864 -> "13:9"; the usual shapes keep their names (1024 x 576 -> "16:9"). */
function ratioName(w, h) {
  const common = [[16, 9], [9, 16], [4, 3], [3, 4], [3, 2], [2, 3], [1, 1], [21, 9], [5, 4], [4, 5]];
  const hit = common.find(([a, b]) => Math.abs(w / h - a / b) < 0.01);
  if (hit) return `${hit[0]}:${hit[1]}`;
  const g = (a, b) => (b ? g(b, a % b) : a);
  const k = g(w, h);
  return `${w / k}:${h / k}`;
}

/** The size line under the project name: the size the project was first made at, and a warning when made shots differ
 * (a resize that went wrong shows up here). It reads the project folder, so a reloaded workflow can't lose it. */
function paintSize(node) {
  const el = node.__lcst?.wrap.querySelector("[data-size]");
  if (!el) return;
  const info = node.__lcstSize;
  const project = getData(node).project;
  const paint = () => {
    const i = node.__lcstSize;
    if (!i || i.project !== project || !i.first) {
      el.textContent = "";
      return;
    }
    const f = i.first;
    const odd = i.shots.filter((s) => s.width !== f.width || s.height !== f.height);
    let text = `📐 ${f.width} × ${f.height} · ${ratioName(f.width, f.height)}${f.guess ? " (from the oldest shot)" : ""}`;
    let tip = "The size this project is made at (the size of the last Run). Change the size and Run: every shot made at the old size is made again, in order.";
    if (odd.length) {
      const groups = new Map();
      odd.forEach((s) => groups.set(`${s.width} × ${s.height} · ${ratioName(s.width, s.height)}`, [...(groups.get(`${s.width} × ${s.height} · ${ratioName(s.width, s.height)}`) || []), s.index]));
      text += ` ⚠ differs: ${[...groups].map(([k, v]) => `shot${v.length > 1 ? "s" : ""} ${v.join(", ")} ${k}`).join("; ")}`;
      tip += " Shots made at another size are made again on the next Run (they break the anchors and distort the joins).";
    }
    el.textContent = text;
    el.title = tip;
    el.style.color = odd.length ? "#ffcf7a" : "#9fd3ff";
  };
  if (info && info.project === project) paint();
  if (!project || (info && info.project === project && Date.now() - info.t < 3000)) return;
  node.__lcstSize = { ...(info && info.project === project ? info : {}), project, t: Date.now(), shots: info?.project === project ? info.shots : [] };
  api.fetchApi(`/lc_h3/story/size?project=${encodeURIComponent(project)}&t=${Date.now()}`).then((r) => r.json()).then((j) => {
    node.__lcstSize = { project, t: Date.now(), first: j.first || null, shots: j.shots || [] };
    paint();
  }).catch(() => {});
}

async function openProject(node, name) {
  try {
    const j = await api.fetchApi(`/lc_h3/story/load?project=${encodeURIComponent(name)}&t=${Date.now()}`).then((r) => r.json());
    if (j.error) throw new Error(j.error);
    if (!j.story) return status(node, `No story saved for "${name}".`, true);
    const s = { ...blank(), ...j.story, project: name };
    setData(node, s, true);
    status(node, j.story.imported ? `Imported "${name}" from the old Shot List. Check it, then 💾 Save.` : `Loaded "${name}".`);
    checkFiles(node);
  } catch (e) {
    status(node, e.message, true);
  }
}

/** 🆕 New: clears the board. When the board differs from the project's last save, the first click only warns (toast)
 * and a second click within 6 s clears anyway. Nothing on disk is touched. */
const boardSig = (d) => JSON.stringify(["look", "cast", "outfits", "places", "props", "shots"].map((k) => d[k] ?? null));
const hasContent = (d) => !!(String(d.look || "").trim() || d.cast.length || d.outfits.length || d.places.length || d.props.length || d.shots.length);
function toast(severity, detail, life = 6000) {
  try {
    app.extensionManager?.toast?.add({ severity, summary: "LC H3 Story", detail, life });
  } catch (_) {}
}
async function newProject(node) {
  const d = getData(node);
  if (hasContent(d) && !(node.__lcstNewArmed > Date.now())) {
    let saved = null;
    try {
      const j = await api.fetchApi(`/lc_h3/story/load?project=${encodeURIComponent(d.project || "")}&t=${Date.now()}`).then((r) => r.json());
      if (j?.story) saved = { ...blank(), ...j.story };
    } catch (_) {}
    if (!saved || boardSig(saved) !== boardSig(d)) {
      node.__lcstNewArmed = Date.now() + 6000;
      toast("warn", `Progress on "${d.project || "this project"}" has not been saved yet. 💾 Save first, or click 🆕 New again to clear the board anyway.`);
      status(node, "⚠ Not saved yet: 🆕 New again clears the board anyway.", true);
      return;
    }
  }
  node.__lcstNewArmed = 0;
  // exactly what a brand-new Story node starts with (only the ✨ writer's model is kept: it is a setting, not the story)
  if (node.properties) node.properties.lcstMin = [];
  node.__lcstBox?.clear?.();
  setData(node, { ...blank(), model: d.model }, true);
  toast("info", "Board cleared. Name the project and 💾 Save it.", 5000);
  status(node, "New board. ✋ Name the project, then 💾 Save.");
  const name = node.__lcst?.wrap?.querySelector('[data-k="project"]');
  if (name) {
    name.focus();
    name.select();
  }
}

// ------------------------------------------------------------------ the project's own files (lc_h3_project_files.py)
/** Saving copied pictures, voices and RefMods into the project folder: the cards point at those copies from now on. Only
 * the slots that still hold the old file change, so anything picked in the meantime stays. */
function applyFiles(node, files) {
  if (!files?.pics?.length && !files?.refmods?.length) return false;
  const d = getData(node);
  const key = (p) => [p.type || "input", String(p.subfolder || ""), p.filename].join("|");
  const pics = new Map((files.pics || []).map(([a, b]) => [key(a), b]));
  const mods = new Map(files.refmods || []);
  let hit = false;
  const walk = (x) => {
    if (!x || typeof x !== "object") return;
    if (!Array.isArray(x) && typeof x.filename === "string") {
      const to = pics.get(key(x));
      if (to) Object.assign(x, to), (hit = true);
      return;
    }
    for (const k of ["refmod", "outfit_refmod"]) if (typeof x[k] === "string" && mods.has(x[k])) (x[k] = mods.get(x[k])), (hit = true);
    for (const v of Object.values(x)) walk(v);
  };
  for (const k of ["cast", "outfits", "places", "props", "shots"]) walk(d[k]);
  if (!hit) return false;
  if (files.refmods?.length) RM_LIST = null; // the project's new copies aren't on the list yet
  setData(node, d, true);
  return true;
}

const SLOT_NAME = { refmod: "🎴 RefMod", outfit_refmod: "👗 outfit RefMod", picture: "picture", outfit_picture: "👗 outfit", voice: "🎤 voice", panorama: "360", anchors: "angle",
  start: "start frame", end: "end frame", line_audio: "🎙 line" };

/** The strip under the project name: an original that was overwritten or deleted, or a copy that is missing. The movie
 * keeps using the project's own files until you choose. */
async function checkFiles(node) {
  const project = getData(node).project;
  if (!project || !node.__lcst) return;
  let items = [];
  try {
    items = (await api.fetchApi(`/lc_h3/story/files?project=${encodeURIComponent(project)}&t=${Date.now()}`).then((r) => r.json())).items || [];
  } catch (_) {
    return;
  }
  if (getData(node).project !== project) return; // another project was opened meanwhile
  node.__lcst.files = { project, items };
  const told = (node.__lcst.told ||= new Set());
  const fresh = items.filter((x) => !told.has(x.state + x.rel));
  for (const x of fresh) told.add(x.state + x.rel);
  if (fresh.length) toast("warn", fresh.map((x) => fileWords(x)).join("\n"), 15000);
  paintFiles(node);
}

function fileWords(x) {
  const what = `${x.name ? `${x.name}'s ` : ""}${SLOT_NAME[x.slot] || "file"} (${x.file})`;
  if (x.state === "lost") return `🛑 ${what} is missing from the project folder.${x.back ? "" : " The original is gone too: pick another file on the card."}`;
  return `⚠️ The original of ${what} was replaced with another file. This project still uses its own copy.`;
}

function paintFiles(node) {
  const el = node.__lcst?.wrap.querySelector("[data-files]");
  if (!el) return;
  const f = node.__lcst.files;
  const items = f?.project === getData(node).project ? f.items : [];
  const shots = (x) => (x.shots.length ? ` Shot${x.shots.length > 1 ? "s" : ""} ${x.shots.join(", ")}.` : "");
  el.innerHTML = items.map((x, k) => `<div class="lcst-row" style="margin-top:4px">
      <span class="${x.state === "lost" ? "lcst-stop" : x.state === "changed" ? "lcst-warn" : "lcst-tip"}" style="flex:1">${esc(fileWords(x))}${esc(shots(x))}</span>
      ${x.state === "changed" ? `<button class="lcst-b pri" data-fuse="${k}|mine" title="Keep the file this project was made with, and stop asking about this one">Keep mine</button>
        <button class="lcst-b" data-fuse="${k}|new" title="Copy the new file into the project and use it. Its shots turn ✏️ and the next Run makes them again: 🔒 the ones you want to keep">Use the new one</button>`
      : x.back ? `<button class="lcst-b pri" data-fuse="${k}|back" title="Copy the original into the project folder again">Copy it back</button>` : ""}
    </div>`).join("");
  el.querySelectorAll("[data-fuse]").forEach((b) => (b.onclick = async () => {
    const [k, use] = b.dataset.fuse.split("|");
    const x = items[Number(k)];
    b.disabled = true;
    try {
      const r = await api.fetchApi("/lc_h3/story/file_use", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ project: f.project, rel: x.rel, use }) }).then((y) => y.json());
      if (r.error) throw new Error(r.error);
      if (applyFiles(node, r.files)) await saveProject(node);
      if (use === "new") {
        status(node, x.shots.length ? `${x.name}: the new file is in. Shot${x.shots.length > 1 ? "s" : ""} ${x.shots.join(", ")} turned ✏️: Run makes ${x.shots.length > 1 ? "them" : "it"} again, 🔒 keeps ${x.shots.length > 1 ? "them" : "it"}.` : `${x.name}: the new file is in.`);
        refreshBoard(node);
      }
    } catch (e) {
      status(node, e.message, true);
    }
    checkFiles(node);
  }));
  fit(node);
}

async function saveProject(node) {
  const d = getData(node);
  try {
    const j = await api.fetchApi("/lc_h3/story/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ story: d, max_shot_seconds: widget(node, "max_shot_seconds")?.value || 20 }),
    }).then((r) => r.json());
    if (j.error) throw new Error(j.error);
    markSaved(node, j.saved);
    const copied = new Set([...(j.files?.pics || []), ...(j.files?.refmods || [])].map((x) => JSON.stringify(x[1]))).size;
    applyFiles(node, j.files);
    status(node, `Saved "${j.project}".` + (copied ? ` ${copied} file${copied > 1 ? "s" : ""} copied into the project.` : "") + (j.moved?.length ? ` Shots taken out keep their takes: ${j.moved.join(", ")}. Put the shot back and they return.` : ""));
  } catch (e) {
    status(node, e.message, true);
  }
  checkFiles(node);
}

// ------------------------------------------------------------------ ✨ make this, ↶ the picture before
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** The picture a slot had goes on the card's list of earlier ones (newest first, 8 kept): ↶ brings it back. The files stay on disk. */
function keepOld(card, slot) {
  const old = card?.[slot];
  if (!old?.filename) return;
  const prev = ((card.prev = card.prev || {})[slot] = (card.prev[slot] || []).filter((p) => p.filename !== old.filename));
  prev.unshift({ type: old.type, subfolder: old.subfolder, filename: old.filename, ...(old.crop ? { crop: old.crop } : {}) });
  prev.length = Math.min(prev.length, 8);
}

/** ↶: the slot goes back one picture. The one it has now goes to the end of the list, so repeated clicks go round them all. */
function earlier(card, slot) {
  const cur = card[slot];
  const list = (card.prev?.[slot] || []).filter((p) => p.filename !== cur?.filename);
  if (!list.length) return false;
  const pick = list.shift();
  if (cur?.filename) list.push({ type: cur.type, subfolder: cur.subfolder, filename: cur.filename, ...(cur.crop ? { crop: cur.crop } : {}) });
  card.prev = { ...(card.prev || {}), [slot]: list };
  card[slot] = pick;
  return true;
}

/** What a picture slot is: which card and field it fills, and the job that makes it (kind + name for the Story Card Prompt, shot + slot for the Shot Card). */
function slotInfo(d, el) {
  const ds = el.dataset;
  if (ds.pic) {
    const [k, i] = ds.pic.split("|");
    const n = Number(i);
    if (k === "c") return { find: (x) => x.cast[n], slot: "picture", kind: "cast card", what: "headshot" };
    if (k === "w") return { find: (x) => x.cast[n], slot: "outfit_picture", kind: "cast outfit", what: "outfit picture" };
    if (k === "o") return { find: (x) => x.outfits[n], slot: "picture", kind: "outfit", what: "outfit picture" };
    if (k === "r") return { find: (x) => x.props[n], slot: "picture", kind: "prop", what: "prop picture" };
    if (k === "p") return { find: (x) => x.places[n], slot: "picture", kind: "place", what: "room picture" };
  }
  if (ds.pano) return { find: (x) => x.places[Number(ds.pano)], slot: "panorama", kind: "360 panorama", what: "360 panorama" };
  if (ds.start) return { find: (x) => x.shots[Number(ds.start)], slot: "start", shot: Number(ds.start) + 1, what: "start frame" };
  if (ds.end) return { find: (x) => x.shots[Number(ds.end)], slot: "end", shot: Number(ds.end) + 1, what: "end frame" };
  return null;
}

const setW = (n, w, v) => {
  w.value = v;
  w.callback?.(v, app.canvas, n, null, null);
};

/**
 * ✨ on a slot: aims the workflow's LC H3 Story Card Prompt (or Shot Card) at exactly this card, switches its section on, runs, and
 * puts every widget back as it was. Nothing to type, so nothing can aim at the wrong card.
 */
/** Every node of the workflow, the ones inside subgraph nodes too (the Cards & Storyboard node holds the card makers). */
function allNodes(graph) {
  const out = [];
  const walk = (g, seen) => {
    for (const n of g?._nodes || []) {
      out.push(n);
      if (n.subgraph && !seen.has(n.subgraph)) {
        seen.add(n.subgraph);
        walk(n.subgraph, seen);
      }
    }
  };
  walk(graph, new Set());
  return out;
}

/** The nodes of one section of a subgraph: the ones inside the group whose title matches (by position, like the Section Bypasser). */
function sectionNodes(maker, re) {
  const g = maker.graph;
  if (!g || g === app.graph) return [];
  const boxes = (g._groups || []).filter((x) => re.test(String(x.title || ""))).map((x) => Array.from(x._bounding || x.bounding || []));
  return (g._nodes || []).filter((n) => boxes.some(([x, y, w, h]) => n.pos[0] >= x && n.pos[0] <= x + w && n.pos[1] >= y && n.pos[1] <= y + h));
}

/** true when something is running ahead of job `id` (a shot, usually), so the picture comes after it */
async function queueAhead(id) {
  return (await runningIds()).some((x) => x !== String(id));
}

async function makeThis(node, info) {
  if (node.__lcstMaking) return status(node, "Still making the last picture: wait for it to finish.", true);
  const card = info.find(getData(node));
  const isShot = info.shot !== undefined;
  const nodes = allNodes(node.graph || app.graph);
  const maker = nodes.find((n) => n.type === (isShot ? "LCH3ShotCard" : "LCH3StoryCardPrompt"));
  if (!maker) return status(node, `Add ${isShot ? "LC H3 Shot Card" : "LC H3 Story Card Prompt"} and LC H3 Save to Story to this workflow first.`, true);
  const mw = (nm) => maker.widgets?.find((w) => w.name === nm);
  const want = isShot ? /storyboard/i : /story card prompt|cards? (&|and) storyboard/i;
  let bypasser = null;
  let target = null;
  for (const n of nodes) for (const w of n.widgets || []) if (w.type === "toggle" && want.test(String(w.label || w.name))) (bypasser = n), (target = w);
  const inSub = !!maker.graph && maker.graph !== app.graph;
  if (!bypasser && inSub) for (const n of nodes) for (const w of n.widgets || []) if (w.type === "toggle" && /\bmake\b/i.test(String(w.label || w.name))) bypasser = n; // Make goes off for the run
  // no switch: the nodes inside the Make group are bypassed for the run (the ✨ run once also rendered the movie, 2026-11-03)
  let makeNodes = [];
  if (inSub && !bypasser) {
    const boxes = (app.graph._groups || []).filter((x) => /\bmake\b/i.test(String(x.title || ""))).map((x) => Array.from(x._bounding || x.bounding || []));
    makeNodes = (app.graph._nodes || []).filter((n) => n.mode === 0 && boxes.some(([x, y, w, h]) => n.pos[0] >= x && n.pos[0] <= x + w && n.pos[1] >= y && n.pos[1] <= y + h));
    if (!makeNodes.some((n) => n.type === "LCH3Make")) return status(node, "✨ Could not find the Make node: it has to stay off while a picture is made, or the run would also render the movie.", true);
  }
  if (!bypasser && !inSub && (maker.mode === 2 || maker.mode === 4)) return status(node, `${isShot ? "Storyboard Maker" : "Story Card Prompt"} is switched off in the workflow: turn it on first.`, true);
  const aim = isShot ? { shot: String(info.shot), slot: info.slot } : { kind: info.kind, name: String(card?.name || "").trim() };
  const savers = nodes.filter((n) => n.type === "LCH3SaveToStory");
  const was = {
    maker: Object.keys(aim).map((k) => [mw(k), mw(k)?.value]),
    toggles: bypasser ? bypasser.widgets.map((w) => w.value) : null,
    savers: savers.map((n) => n.widgets.map((w) => w.value)),
  };
  const sect = sectionNodes(maker, isShot ? /storyboard maker/i : /story card prompt/i);
  was.modes = sect.map((n) => [n, n.mode]);
  was.make = makeNodes.map((n) => [n, n.mode]);
  const who = isShot ? `shot ${shotNo(getData(node), Number(info.shot) - 1)}` : aim.name;
  const before = card?.[info.slot]?.filename || "";
  const sidx = (n, nm) => n.widgets.find((w) => w.name === nm);
  node.__lcstMaking = true; // taken now: a second ✨ while this one waits for the lock is refused
  let job = null;
  // under the LC queue lock, so a shot the chain queues meanwhile is read off the movie graph, never this one
  await withQueueLock(async () => {
  try {
    for (const [k, v] of Object.entries(aim)) if (mw(k)) setW(maker, mw(k), v);
    for (const n of savers) {
      if (sidx(n, "kind")) setW(n, sidx(n, "kind"), "from card");
      if (sidx(n, "name")) setW(n, sidx(n, "name"), "");
    }
    if (bypasser) bypasser.widgets.forEach((w) => setW(bypasser, w, w === target));
    for (const [n] of was.modes) n.mode = 0;
    for (const [n] of was.make) n.mode = 4;
    await sleep(300); // the section switch settles before the graph is read
    status(node, `✨ Making ${who}'s ${info.what}...`);
    job = await submitChecked((out) => (makesShots(out) ? "✨ Not queued: Make was still on, so the run would also have rendered the movie." : null));
  } catch (e) {
    node.__lcstMaking = false;
    status(node, `✨ ${e.message || e}`, true);
  } finally {
    // the job is read at the moment it is queued: the workflow goes back exactly as it was
    for (const [w, v] of was.maker) if (w) setW(maker, w, v);
    savers.forEach((n, k) => n.widgets.forEach((w, j) => w.value !== was.savers[k][j] && setW(n, w, was.savers[k][j])));
    if (bypasser) bypasser.widgets.forEach((w, k) => w.value !== was.toggles[k] && setW(bypasser, w, was.toggles[k]));
    for (const [n, m] of was.modes) n.mode = m;
    for (const [n, m] of was.make) n.mode = m;
  }
  });
  if (!node.__lcstMaking || !job) return void (node.__lcstMaking = false);
  status(node, `✨ Making ${who}'s ${info.what}... (queued${(await queueAhead(job)) ? ", after the shot rendering now" : ""})`);
  await waitForJob(job); // this picture's own job: shots rendering before or after it don't keep it waiting
  node.__lcstMaking = false;
  const now = info.find(getData(node))?.[info.slot]?.filename || "";
  status(node, now && now !== before ? `✨ New ${info.what} for ${who}. The old one is kept: ↶ brings it back.` : `✨ ${who}'s ${info.what} did not change: check the run for an error.`, !(now && now !== before));
}

/** The whole prompt the ✨ 360 is drawn from, same words as the server's card_prompt: your own text (✎ Edit, pano_edit),
 * else what LC Vision read in the room picture (pano_prompt), else the description. */
function panoText(p, auto) {
  const flat = (x) => String(x || "").replace(/\s+/g, " ").trim();
  if (!auto && flat(p.pano_edit)) return flat(p.pano_edit);
  const head = "A 360 degree equirectangular panorama photo, taken from the middle of ", tail = " No people. Seamless 360 panorama, horizon level in the middle.";
  const read = flat(p.pano_prompt);
  if (read) return `${head}the place at seated eye level. ${read}${tail}`;
  const desc = String(p.description || p.name || "").trim().replace(/\.+$/, "");
  return desc ? flat(`${head}${desc} at seated eye level.${tail}`).replace(/\.\s*\./g, ".").replace(/(^|[.!?]\s+)([a-z])/g, (m, x, y) => x + y.toUpperCase()) : "";
}

/** The 360 prompt of a place card, shown and edited the way a shot's H3 prompt is. */
function paintPano(node, pv, i) {
  const p = getData(node).places[i];
  if (!p) return;
  const key = `pano:${p.id}`, mine = String(p.pano_edit || "").trim();
  const head = `<div class="lcst-pvh">${mine ? "<b>✎ your text: the cards no longer change it</b>" : String(p.pano_prompt || "").trim() ? "from the room picture" : "from the description"}</div>`;
  if (!node.__lcstEditing?.has(key)) {
    pv.innerHTML = `${head}<pre>${esc(panoText(p) || "…")}</pre>`;
    return;
  }
  pv.innerHTML = `${head}<textarea spellcheck="false">${esc(panoText(p))}</textarea>`
    + `<div class="lcst-row"><button class="lcst-b" data-pvsave>Use this text</button><button class="lcst-b" data-pvcancel>Cancel</button>`
    + `<button class="lcst-b" data-pvauto title="Throw your text away and build it from the cards again">↶ Back to automatic</button></div>`;
  const close = (text) => {
    node.__lcstEditing.delete(key);
    if (text === undefined) {
      paintPano(node, pv, i);
      return fit(node);
    }
    const d2 = getData(node), q = d2.places[i];
    if (text && text !== panoText(q, true)) q.pano_edit = text;
    else delete q.pano_edit;
    setData(node, d2, true);
  };
  pv.querySelector("[data-pvcancel]").onclick = () => close();
  pv.querySelector("[data-pvauto]").onclick = () => close("");
  pv.querySelector("[data-pvsave]").onclick = () => close(pv.querySelector("textarea").value.trim());
}

/** 🌐 360 from card: LC Vision reads the room picture and writes the whole place out (pano_prompt on the place card), then the
 * Card Prompt's ✨ 360 draws from that. */
async function pano360FromRoom(node, i) {
  if (node.__lcstMaking) return status(node, "Still making the last picture: wait for it to finish.", true);
  const d = getData(node);
  const p = d.places[i];
  if (!p?.picture?.filename) return status(node, "Put a room picture on the card first.", true);
  if (!String(p.name || "").trim()) return status(node, "Name the place first.", true);
  if (p.panorama?.filename && !window.confirm("Make a new 360 from the room picture?\nThe 360 on the card now is kept: ↶ brings it back.\nThe 360 prompt is written again.")) return;
  try {
    status(node, "🌐 LC Vision is reading the room picture...");
    const m = await api.fetchApi("/lc_vision/boxes/models").then((r) => (r.ok ? r.json() : null)).catch(() => null);
    if (!m) throw new Error("🌐 360 from card needs the LC Vision pack (ComfyUI_LC_Vision_nodes).");
    const q = new URLSearchParams({ filename: p.picture.filename, subfolder: p.picture.subfolder || "", type: p.picture.type || "input" });
    const blob = await api.fetchApi(`/view?${q}`).then((r) => {
      if (!r.ok) throw new Error("Could not open the room picture.");
      return r.blob();
    });
    const picture = await new Promise((res, rej) => {
      const fr = new FileReader();
      fr.onload = () => res(fr.result);
      fr.onerror = () => rej(new Error("Could not read the room picture."));
      fr.readAsDataURL(blob);
    });
    const j = await api.fetchApi("/lc_vision/place/describe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: m.default || "", picture }),
    }).then((r) => r.json());
    if (j.error) throw new Error(j.error);
    const now = getData(node);
    now.places[i].pano_prompt = j.text; // under 360 prompt on the card, to read and ✎ Edit
    delete now.places[i].pano_edit;
    (node.__lcstOpen = node.__lcstOpen || new Set()).add(`pano:${now.places[i].id}`);
    setData(node, now, true);
  } catch (e) {
    return status(node, e.message || String(e), true);
  }
  makeThis(node, { find: (x) => x.places[i], slot: "panorama", kind: "360 panorama", what: "360 panorama" });
}

/** The two small buttons on a picture slot (shown on hover): ✨ make this picture, ↶ the picture before. */
function decorateSlot(node, d, el, save) {
  const info = slotInfo(d, el);
  const card = info?.find(d);
  if (!card) return;
  const mk = document.createElement("button");
  mk.className = "mk";
  mk.textContent = "✨";
  mk.title = `Make this ${info.what}: aims the workflow's ${info.shot !== undefined ? "Shot Card" : "Story Card Prompt"} at this card and runs it. The picture on it now is kept (↶).`;
  mk.onclick = (e) => {
    e.stopPropagation();
    if (info.shot === undefined && !String(card.name || "").trim()) return status(node, "Name the card first, then ✨.", true);
    if (card[info.slot]?.filename && !window.confirm(`Make a new ${info.what}?\nThe one on the card is kept: ↶ brings it back.`)) return;
    makeThis(node, info);
  };
  el.appendChild(mk);
  if ((card.prev?.[info.slot] || []).some((p) => p.filename !== card[info.slot]?.filename)) {
    const un = document.createElement("button");
    un.className = "un";
    un.textContent = "↶";
    un.title = "The picture before this one (click again to go round them all)";
    un.onclick = (e) => {
      e.stopPropagation();
      if (earlier(card, info.slot)) save(true);
    };
    el.appendChild(un);
  }
}

// ------------------------------------------------------------------ the form
function render(node) {
  loadLoras(node);
  const face = ensureFace(node);
  const d = getData(node);
  const names = d.cast.map((c) => String(c.name || "").trim()).filter(Boolean);
  const places = d.places.map((p) => String(p.name || "").trim()).filter(Boolean);
  const focus = document.activeElement && face.wrap.contains(document.activeElement) ? document.activeElement : null;
  const fkey = focus ? [focus.dataset.k, focus.dataset.c, focus.dataset.p, focus.dataset.s, focus.dataset.f].join("|") : "";

  face.inner.innerHTML = `
    <section class="lcst-part lcst-top">
    ${node.type === SUITE ? '<style>.lcst-suitebar > :not([data-status]) { display: none !important; }</style>' : ""}
    <div class="lcst-row${node.type === SUITE ? " lcst-suitebar" : ""}">
      <span class="lcst-n">🎬</span>
      <input data-k="project" value="${esc(d.project)}" placeholder="project name" title="The project folder: output/LC_H3/<name>/" style="width:170px">
      <button class="lcst-b" data-load title="Open a saved project (an old Shot List project is imported)">📂 Load</button>
      <button class="lcst-b" data-save title="Save story.json and plan.json now (Run saves too)">💾 Save</button>
      <button class="lcst-b" data-saveas title="Save a variant under a new name: the made shots come along, the original stays as it is">💾 Save as</button>
      <button class="lcst-b" data-new title="Clear the board for a new project. Saved projects stay on disk (📂 Load brings them back)">🆕 New</button>
      <button class="lcst-b" data-export title="The whole project as one zip (story, plan and every picture it uses) to open on another computer">📦 Export</button>
      <button class="lcst-b" data-import title="Open a zip from 📦 Export: its pictures go back into the input folder and the project into output/LC_H3">📥 Import</button>
      <button class="lcst-b" data-finish style="display:none" title="Post processing on the newest draft or redo, once: upscale, frame rate, music, save as <project>_final. Use it once every shot is made. The Finish switch goes back off after.">🎬 Finish</button>
      <span class="lcst-status" data-status></span>
    </div>
    <div class="lcst-row"><span class="lcst-tip" data-size style="flex:1"></span></div>
    <div data-files></div>
    <div class="lcst-row">
      <button class="lcst-b pri" data-write title="Type a short pitch: the model fills in the look, cast, places and shots once. After that it is all plain text you edit." >✨ Write the story</button>
      <select data-model style="flex:1" title="The model ✨ writes with (any text model under models/LLM). It loads for the one answer and unloads after."></select>
    </div>
    </section>
    <section class="lcst-part"><div class="lcst-h"><span>🎨 Look</span></div><div class="lcst-pb">
    <input data-k="look" value="${esc(d.look)}" placeholder="The look of the whole movie: cinematic, soft natural light, shallow depth of field">
    </div></section>

    <section class="lcst-part"><div class="lcst-h"><span>🎭 Cast</span><span class="lcst-tip" style="flex:0;white-space:nowrap;font-weight:400">headshot = who they are, 👗 outfit = what they wear</span></div><div class="lcst-pb">
    ${d.cast.map((c, i) => `<div class="lcst-card lcst-pc">
        <div class="lcst-col" style="flex:0 0 84px">
          ${slotHTML(c.picture, `data-pic="c|${i}" title="Headshot: the face and hair. H3 takes who they are from it."`, "🙂 headshot", true)}
          ${slotHTML(c.outfit_picture, `data-pic="w|${i}" title="Outfit 1: the whole outfit, head to toe (✂ to crop). H3 takes the clothes from this picture, so the look words stay on the face."`, "👗 outfit", true)}
          ${refmodHTML(node, c.refmod, `data-rm="${i}"`)}
          ${refmodHTML(node, c.outfit_refmod, `data-rmw="${i}"`, "outfit")}
        </div>
        <div class="lcst-col">
          <div class="lcst-row">
            <input data-c="${i}" data-f="name" value="${esc(c.name)}" placeholder="Name" style="width:110px">
            <select data-c="${i}" data-f="who" title="Tells people apart in the prompt">${opts(WHO, c.who || "woman")}</select>
            <span style="flex:1"></span>
            <button class="lcst-b" data-voice="${i}" title="${esc(c.voice?.filename ? `Voice: ${c.voice.filename}. Click to change.${c.refmod ? " Your own clip wins over the RefMod's voice." : ""}` : refmodInfo(node, c.refmod)?.voice ? "Voice: from the 🎴 RefMod. Click to use your own clip instead." : "Add a voice clip (2-15 s): H3 copies the timbre, not the words")}">${c.voice?.filename ? "🎤 " + esc(c.voice.filename.replace(/^LC voice (.+)\.flac$/, "$1").slice(0, 14)) : refmodInfo(node, c.refmod)?.voice ? "🎤 from 🎴" : "🎤 voice"}</button>
            ${c.voice?.filename ? `<button class="lcst-b" data-novoice="${i}" title="Remove the voice">×</button>` : ""}
            <button class="lcst-b" data-copy="${i}" title="Copy name + look, to paste into any image workflow">📋</button>
            <button class="lcst-b" data-keep="cast|${i}" title="Save this card to your Library (input/LC Showrunner Library), for any other story">💾</button>
            <button class="lcst-b" data-del="cast|${i}" title="Remove this person">${TRASH}</button>
          </div>
          <textarea rows="2" data-c="${i}" data-f="look" placeholder="mid twenties, a soft oval face, green eyes, light freckles, fair skin, long wavy blonde hair" title="Describe the person in detail: age, face, eyes, freckles, skin, hair, and the build (slim, curvy, heavyset, muscular). Never clothes. The cast card is made from this, waist up in a white tank top, and the build carries into every shot.">${esc(c.look)}</textarea>
          <input data-c="${i}" data-f="outfit_notes" value="${esc(c.outfit_notes)}" placeholder="👗 outfit, in full detail: a cream cable knit sweater, a black pleated skirt, knee-high black boots" title="Describe the whole outfit head to toe in detail. Only the 👗 outfit picture is made from this (LC H3 Story Card Prompt: cast card + outfit). H3 reads only the first piece of clothing as its name (&quot;wearing cream cable knit sweater&quot;), so put the main piece first.">
        </div></div>`).join("")}
    <div class="lcst-row"><button class="lcst-b lcst-add" style="flex:1" data-add="cast">➕ Add person</button><button class="lcst-b lcst-add" style="width:auto" data-mine="cast" title="Add a card you saved with 💾">📚 Saved</button></div>
    </div></section>

    <section class="lcst-part"><div class="lcst-h"><span>👗 Outfits</span><span class="lcst-tip" style="flex:0;white-space:nowrap;font-weight:400">a change of clothes: pick it on a shot (👗), or name it in the action</span></div><div class="lcst-pb">
    ${d.outfits.map((o, i) => `<div class="lcst-card lcst-pc">
        <div class="lcst-col" style="flex:0 0 84px">
          ${slotHTML(o.picture, `data-pic="o|${i}"`, "outfit picture", true)}
          ${refmodHTML(node, o.refmod, `data-rmo="${i}"`, "outfit")}
        </div>
        <div class="lcst-col">
          <div class="lcst-row">
            <input data-o="${i}" data-f="name" value="${esc(o.name)}" placeholder="a simple name: gym clothes" style="flex:1" title="A simple name: red cocktail dress, yoga outfit, gym clothes. Never a list of pieces (shoes and pants pull close-ups wide). With a picture, this name is all H3 reads; the picture carries the rest. Pick it on a shot with 👗, or name it in the action.">
            <select data-o="${i}" data-f="who" title="Who wears it">${opts(["", "*", ...names], o.who === "*" || names.includes(o.who) ? o.who : "", { "": "who wears it…", "*": "👥 anyone" })}</select>
            <button class="lcst-b" data-keep="outfits|${i}" title="Save this card to your Library (input/LC Showrunner Library), for any other story">💾</button>
            <button class="lcst-b" data-del="outfits|${i}" title="Remove this outfit">${TRASH}</button>
          </div>
          <textarea rows="2" data-o="${i}" data-f="description" placeholder="in full detail, head to toe: an off the shoulder grey cutoff sweatshirt, high waisted black leggings, white gym shoes" title="Describe the whole outfit head to toe in detail. The outfit picture is made from this. With a picture, H3 never reads these words; with no picture, they are all there is.">${esc(o.description)}</textarea>
        </div></div>`).join("")}
    <div class="lcst-row"><button class="lcst-b lcst-add" style="flex:1" data-add="outfits">➕ Add outfit</button><button class="lcst-b lcst-add" style="width:auto" data-mine="outfits" title="Add a card you saved with 💾">📚 Saved</button></div>
    </div></section>

    <section class="lcst-part"><div class="lcst-h"><span>📍 Places</span></div><div class="lcst-pb">
    ${d.places.map((p, i) => `<div class="lcst-card lcst-pc">
        <div class="lcst-col" style="flex:0 0 84px">
          ${slotHTML(p.picture, `data-pic="p|${i}"`, "room picture", true)}
          ${slotHTML(p.panorama, `data-pano="${i}" title="A 360 panorama of this place (2:1, e.g. 2048 x 1024). Each shot then aims its own camera angle in it."`, "🌐 360").replace('class="lcst-slot"', 'class="lcst-slot pano"')}
          ${p.picture?.filename ? `<button class="lcst-b" data-p360="${i}" style="padding:2px 4px;font-size:11px" title="Make the 🌐 360 from the room picture: LC Vision reads the picture and writes the whole place out, then the Card Prompt draws the 360 from that. The 360 on the card now is kept (↶).">🌐 360 from card</button>` : ""}
        </div>
        <div class="lcst-col">
          <div class="lcst-row">
            <input data-p="${i}" data-f="name" value="${esc(p.name)}" placeholder="the cafe" style="width:150px" title="Shots pick their place by this name">
            <input data-p="${i}" data-f="sound" value="${esc(p.sound)}" placeholder="sounds only: rain on the glass, cups clinking, footsteps (never who speaks)" title="Sounds you can hear. Do not write who speaks or 'nobody speaks': naming speech makes H3 speak." style="flex:1">
            <button class="lcst-b" data-keep="places|${i}" title="Save this card to your Library (input/LC Showrunner Library), for any other story">💾</button>
            <button class="lcst-b" data-del="places|${i}" title="Remove this place">${TRASH}</button>
          </div>
          <textarea rows="2" data-p="${i}" data-f="description" placeholder="What is there: the room, the furniture, the light">${esc(p.description)}</textarea>
          <details class="lcst-pv"${node.__lcstOpen?.has(`pano:${p.id}`) ? " open" : ""} data-pvd="pano:${esc(p.id)}"><summary>360 prompt ▾<button class="lcst-b" data-panoedit="${i}" title="Write the 360's prompt by hand. ✨ on the 🌐 360 draws it from exactly these words.">✎ Edit</button><button class="lcst-b" data-panoref="${i}" title="Build it from the card again now and show exactly what the 360 is drawn from.">↻</button></summary><div data-panopv="${i}">…</div></details>
          <div class="lcst-anch"><span class="lcst-tip" title="More angles of the same room, up to 3 (4 with the room picture). Each one goes to H3 as its own picture, so the room holds from every side. Best with Ref2VA. A 2x2 sheet in one picture comes out as a split screen: use separate pictures.">🧭 room angles</span>
            ${(p.room_views || []).slice(0, 3).map((a, k) => slotHTML(a, `data-rview="${i}|${k}"`, "")).join("")}
            ${(p.room_views || []).length < 3 ? slotHTML(null, `data-rview="${i}|new"`, "+") : ""}
            ${p.panorama?.filename ? `<button class="lcst-b" data-r360="${i}" style="padding:2px 4px;font-size:11px" title="Cut the other three sides of the room from the 🌐 360 (90, 180 and 270 degrees from where the wide shot faces)">🧭 from 360</button>` : ""}
          </div>
          <div class="lcst-anch"><span class="lcst-tip" title="Frames of this room that keep it the same across cuts (📌 on a made shot adds one)">📌 anchors</span>
            ${(p.anchors || []).map((a, k) => slotHTML(a, `data-anch="${i}|${k}"`, "")).join("")}
            ${slotHTML(null, `data-anch="${i}|new"`, "+")}
          </div>
          ${p.panorama?.filename ? `<div class="lcst-row" title="Turn the view until it shows what your wide shot shows. Every shot's angle then counts from here: 90 = the right side of the room, -90 = the left, 180 = behind the camera.">
            <span class="lcst-tip">📷 the wide shot faces</span><input class="lcst-vn" type="number" step="0.5" data-vn="yaw">
            <span class="lcst-tip">pitch</span><input class="lcst-vn" type="number" step="0.5" data-vn="pitch">
            <span class="lcst-tip">fov</span><input class="lcst-vn" type="number" step="0.5" data-vn="fov">
            <span class="lcst-tip" style="flex:1">aim it at what the wide shot shows</span>
          </div>
          <div class="lcst-vw" data-front="${i}"><canvas data-vv title="Drag to look around. Wheel or Shift + drag zooms."></canvas><canvas data-vs title="Click to jump there"></canvas></div>` : ""}
        </div></div>`).join("")}
    <div class="lcst-row"><button class="lcst-b lcst-add" style="flex:1" data-add="places">➕ Add place</button><button class="lcst-b lcst-add" style="width:auto" data-mine="places" title="Add a card you saved with 💾">📚 Saved</button></div>
    </div></section>

    <section class="lcst-part"><div class="lcst-h"><span>👜 Props</span><span class="lcst-tip" style="flex:0;white-space:nowrap;font-weight:400">a shot gets the picture when it names the prop</span></div><div class="lcst-pb">
    ${d.props.map((r, i) => `<div class="lcst-card lcst-pc">
        ${slotHTML(r.picture, `data-pic="r|${i}"`, "prop picture", true)}
        <div class="lcst-col">
          <div class="lcst-row">
            <input data-r="${i}" data-f="name" value="${esc(r.name)}" placeholder="the red umbrella" style="flex:1" title="Name it in a shot's action with these exact words and the shot gets its picture">
            <button class="lcst-b" data-keep="props|${i}" title="Save this card to your Library (input/LC Showrunner Library), for any other story">💾</button>
            <button class="lcst-b" data-del="props|${i}" title="Remove this prop">${TRASH}</button>
          </div>
          <textarea rows="2" data-r="${i}" data-f="description" placeholder="what it looks like: a red umbrella with a curved wooden handle">${esc(r.description)}</textarea>
        </div></div>`).join("")}
    <div class="lcst-row"><button class="lcst-b lcst-add" style="flex:1" data-add="props">➕ Add prop</button><button class="lcst-b lcst-add" style="width:auto" data-mine="props" title="Add a card you saved with 💾">📚 Saved</button></div>
    </div></section>

    <section class="lcst-part"><div class="lcst-h"><span>🎞 Shots</span><span class="lcst-tip" style="flex:0;white-space:nowrap;font-weight:400">one shot = one segment</span>
      <button class="lcst-b" data-bmovie title="Play the whole movie (joined after every made shot)">🎬 movie</button>
      <button class="lcst-b" data-brefresh title="Look for new takes">⟳</button>
      <button class="lcst-b" data-minall="1" title="Minimize every shot to one line">▸ all</button>
      <button class="lcst-b" data-minall="0" title="Show every shot in full">▾ all</button></div><div class="lcst-pb">
    <div class="lcst-board" data-board></div>
    ${d.shots.map((s, i) => { const rs = rollSrc(d, i); const src = rs ? rs[0] : s; const lk = rs ? " disabled" : "";
      const hf = heardFrom(d, i), ll = s.listen ? " disabled" : "";  // a listener's line, place and length come from the speaker's shot
      const next = d.shots[i + 1]?.listen?.of === s.id ? d.shots[i + 1] : null;
      if ((node.properties?.lcstMin || []).includes(s.id)) {
        const sum = `${rs ? "🎞" : s.listen ? "👂" : "✂"} ${src.framing || "wide shot"} · ${peopleOf(d, i, names).join(", ") || "nobody"}${s.line ? ` · ${s.speaker || "?"}: \u201c${s.line}\u201d` : ""}${s.action ? ` · ${s.action}` : ""}`;
        return `<div class="lcst-card lcst-min${s.listen ? " lcst-ear" : ""}"><div class="lcst-row">
          <span class="lcst-n">${shotNo(d, i)}</span>
          <button class="lcst-b" data-min="${i}" title="Show this shot">▸</button>
          <span class="lcst-sum" title="${esc(sum)}">${esc(sum)}</span>
          <button class="lcst-b" data-mv="${i}|-1" title="Move up" ${i && !s.listen ? "" : "disabled"}>↑</button>
          <button class="lcst-b" data-mv="${i}|1" title="Move down" ${i < d.shots.length - (next ? 2 : 1) && !s.listen ? "" : "disabled"}>↓</button>
          <button class="lcst-b" data-del="shots|${i}" title="Remove this shot">${TRASH}</button>
        </div></div>`;
      }
      const fresh = s.listen && node.__lcstNew?.id === s.id && Date.now() - node.__lcstNew.t < 5000;
      return `<div class="lcst-card${s.listen ? " lcst-ear" : ""}${fresh ? " lcst-new" : ""}"${s.listen ? ` data-ear="${esc(s.id)}"` : ""}>
        ${s.listen ? `<div class="lcst-earband">👂 ${hf ? `Extra shot, added by the 👂 menu on shot ${shotNo(d, i - 1)}` : "Extra shot, added by the 👂 menu"}. Will be cut into the first shot</div>` : ""}
        <div class="lcst-row">
          <span class="lcst-n">${shotNo(d, i)}</span>
          <button class="lcst-b" data-min="${i}" title="Minimize this shot to one line">▾</button>
          <select data-s="${i}" data-f="framing"${lk} title="How the shot is framed">${opts(FRAMINGS, src.framing || "wide shot")}</select>
          ${s.listen ? `<select data-s="${i}" data-f="subject" title="Who listens">${opts(names, s.subject)}</select>` : ""}
          <select data-s="${i}" data-f="move" title="Camera move">${opts(MOVES, s.move || "still")}</select>
          ${i && !s.listen ? `<select data-s="${i}" data-f="join" title="cut: a new shot. keep rolling: no cut, the camera carries straight on from the shot before">${opts(["cut", "roll"], s.join === "roll" ? "roll" : "cut", { cut: "✂ cut", roll: "🎞 keep rolling" })}</select>` : ""}
          ${rs ? `<span class="lcst-tip" title="Keep rolling carries the camera straight on: the framing, the place, the 🌐 angle and the clothes come from shot ${rs[1]} (who is in it stays yours: someone can walk in), and the opening frames are the shot before's last moment (no start frame or blocking). Change them on shot ${rs[1]}, or make this a cut.">🔒 from shot ${rs[1]}</span>` : ""}
          <select data-s="${i}" data-f="where"${lk || ll} title="Where this shot is">${opts(["", ...places], !rs && places.includes(s.where) ? s.where : "", { "": i ? "same place" : places[0] || "place…" })}</select>
          <input class="lcst-sec" data-s="${i}" data-f="seconds"${ll} value="${s.listen ? "" : esc(s.seconds)}" placeholder="auto" title="Length in seconds. Empty = auto (fits the line). Your number wins; a line that can't fit stretches it.">
          ${String(s.seconds ?? "").trim() ? `<button class="lcst-b" data-auto="${i}" title="Back to auto: the length fits the line again">auto</button>` : ""}
          <span style="flex:1"></span>
          <button class="lcst-b" data-mv="${i}|-1" title="Move up" ${i && !s.listen ? "" : "disabled"}>↑</button>
          <button class="lcst-b" data-mv="${i}|1" title="Move down" ${i < d.shots.length - (next ? 2 : 1) && !s.listen ? "" : "disabled"}>↓</button>
          <button class="lcst-b" data-del="shots|${i}" title="Remove this shot">${TRASH}</button>
        </div>
        <textarea rows="2" data-s="${i}" data-f="action" placeholder="What happens (before the line). Or write timed beats: At 0.00 seconds, ... At 2.40 seconds, ...">${esc(s.action)}</textarea>
        ${peopleRow(d, i, names, rs)}
        ${s.listen ? `<div class="lcst-row">
          <span class="lcst-tip" style="flex:1" title="The same recorded line, heard instead of said. The line, the place and the length follow the shot before.">👂 ${hf ? `listens to ${esc(hf.speaker || "?")}: \u201c${esc(hf.line)}\u201d` : "its speaker's shot is gone"}</span>
          ${hf ? `<span class="lcst-tip">cut at</span><input class="lcst-sec" data-lcut="${i}" value="${esc(s.listen.cut ?? "")}" placeholder="auto" title="Seconds into the line. Empty = auto, a little before the middle. A new number only joins the movie again.">
          ${s.framing === "over the shoulder" ? `<select data-lside="${i}" title="Which side of the picture ${esc(hf.speaker)} is on in the shot before. Kept the same here, so nobody trades places at the cut.">${opts(["left", "right"], s.listen.side || "right", { left: `${hf.speaker} on the left`, right: `${hf.speaker} on the right` })}</select>` : ""}` : ""}
        </div>` : `<div class="lcst-row">
          <select data-s="${i}" data-f="speaker" style="width:100px" title="Who says the line. (V.O.) = voiceover: heard off screen, lips closed">${opts(["", ...names, ...names.map((n) => n + " (V.O.)")], s.speaker || "", { "": "no line" })}</select>
          <input data-s="${i}" data-f="line" value="${esc(s.line)}" placeholder="The line, word for word" style="flex:1">
          <span class="lcst-tip" data-wc="${i}">${words(s.line) ? words(s.line) + " words" : ""}</span>
          <button class="lcst-b${s.line_audio?.filename ? " on" : ""}" data-rec="${i}" title="${esc(s.line_audio?.filename
            ? `Recorded line: ${s.line_audio.filename} (${s.line_audio.seconds} s). Make locks it into the sound when the shot says the line, so the mouth moves to your voice. Click to change.`
            : "Recorded line (optional): pick a clip you made in Voice Studio. Make puts it in the sound at the second the line is said, and the shot's length fits it.")}">🎙${s.line_audio?.filename ? " " + Number(s.line_audio.seconds || 0).toFixed(1) + " s" : ""}</button>
          ${s.line_audio?.filename ? `<button class="lcst-b" data-norec="${i}" title="Remove the recorded line (H3 speaks the line itself again)">×</button>` : ""}
          ${canListen(d, i, names) || next ? `<select data-lsn="${i}" style="width:104px" title="Cut to the person listening in the middle of this line, while the voice plays on. Adds their shot right after this one.">${opts(["", "close-up", "over the shoulder"], next ? (["close-up", "over the shoulder"].includes(next.framing) ? next.framing : "close-up") : "", { "": "👂 no cut", "close-up": "👂 close-up", "over the shoulder": "👂 over the shoulder" })}</select>` : ""}
        </div>`}
        <div class="lcst-row">
          ${slotHTML(s.start, `data-start="${i}" title="${esc(s.start?.filename ? `Start frame: ${s.start.filename}\nClick to change, or drop a picture here` : "Start frame (cuts only): the first frame, kept exactly. The one way to get a background exactly: e.g. the person in front of this shot's 360 view (saved in the project's views folder).")}"`, "🖼 start").replace('class="lcst-slot"', `class="lcst-slot sm${rs ? " lcst-lock" : ""}"`).replace('<button class="x" data-clr>×</button>', REDO)}
          <input data-s="${i}" data-f="after" value="${esc(s.after)}" placeholder="What happens after the line (optional)" style="flex:1">
          ${slotHTML(s.end, `data-end="${i}" title="${esc(s.end?.filename ? `End frame: ${s.end.filename}\nClick to change, or drop a picture here` : "End frame (optional): the shot lands on this picture. Render it with a storyboard module (LC H3 Shot Card) or import one.")}"`, "🏁 end").replace('class="lcst-slot"', 'class="lcst-slot sm"').replace('<button class="x" data-clr>×</button>', REDO)}
          <button class="lcst-b${node.__lcstBox?.has(s.id) ? " on" : ""}" data-box="${i}"${lk} title="Blocking: draw where each person and prop is. The storyboard module (LC H3 Shot Card) places them there.">📐${(s.boxes || []).length ? " " + s.boxes.length : ""}</button>
        </div>
        ${loraRows(s, i, rs)}
        ${!rs && node.__lcstBox?.has(s.id) ? `<div class="lcst-bk" data-bk="${i}"><canvas data-bkc title="Drag on empty space for a new box, drag a box to move it, its corner to resize."></canvas><div data-bkr></div></div>` : ""}
        ${!rs && shotPlace(d, i)?.panorama?.filename ? `<div class="lcst-row">
          <button class="lcst-b${s.view?.on ? " on" : ""}" data-von="${i}" title="Aim this shot's camera in the place's 360 panorama. The view becomes the shot's background picture.">🌐 angle${s.view?.on ? "" : "…"}</button>
          ${s.view?.on ? `${[["◀", -90, "the left side of the room"], ["▲", 0, "what the wide shot shows"], ["▶", 90, "the right side of the room"], ["▼", 180, "behind the wide shot's camera"]]
            .map(([t, y, tip]) => `<button class="lcst-b" data-vp="${i}|${y}" title="Look at ${tip} (${y}°)">${t}</button>`).join("")}
          <span class="lcst-tip" title="0 = what the wide shot shows, 90 = right side, -90 = left side, 180 = behind the camera">angle</span><input class="lcst-vn" type="number" step="0.5" data-vn="yaw">
          <span class="lcst-tip">pitch</span><input class="lcst-vn" type="number" step="0.5" data-vn="pitch">
          <span class="lcst-tip">fov</span><input class="lcst-vn" type="number" step="0.5" data-vn="fov">
          <input data-vb="${i}" value="${esc(s.view.behind)}" placeholder="what is behind them: the arched windows" style="flex:1" title="Said in the Camera line too: H3 follows words over pictures">` : `<span class="lcst-tip">pick the camera angle in the 360 panorama</span>`}
        </div>
        ${s.view?.on ? `<div class="lcst-vw" data-view="${i}"><canvas data-vv title="Drag to look around. Wheel or Shift + drag zooms."></canvas><canvas data-vs title="Click to jump there"></canvas></div>` : ""}` : ""}
        <div data-warn="${i}"></div>
        <details class="lcst-pv"${node.__lcstOpen?.has(s.id) ? " open" : ""} data-pvd="${esc(s.id)}"><summary>H3 prompt ▾<button class="lcst-b" data-pvedit="${i}" title="Write this shot's lines by hand. What you save replaces the lines the cards build (Make still adds the people, pictures and sound); changes to the cards stop changing it until you go back to automatic.">✎ Edit</button><button class="lcst-b" data-pvref="${i}" title="Build it from the cards again now and show exactly what will be sent to the model.">↻</button></summary><div data-pv="${i}">…</div></details>
      </div>`; }).join("")}
    <button class="lcst-b lcst-add" data-add="shots">➕ Add shot</button>
    </div></section>`;

  const q = (sel) => face.wrap.querySelectorAll(sel);
  const save = (re) => setData(node, d, re);
  q("[data-k]").forEach((el) => (el.oninput = () => {
    d[el.dataset.k] = el.value;
    save(false);
  }));
  const bind = (attr, list) =>
    q(`[data-${attr}]`).forEach((el) => {
      const i = Number(el.dataset[attr]);
      const f = el.dataset.f;
      if (!f) return;
      const set = () => {
        d[list][i][f] = el.value;
        if (list === "shots" && f === "framing") syncSubject(d.shots[i], names);
        if (list === "shots" && f === "line") {
          const wc = face.wrap.querySelector(`[data-wc="${i}"]`);
          if (wc) wc.textContent = words(el.value) ? `${words(el.value)} words` : "";
          if (el.value && !d.shots[i].speaker) {
            const pick = names.length === 1 ? names[0] : names.includes(d.shots[i].subject) ? d.shots[i].subject : "";
            if (pick) {
              d.shots[i].speaker = pick;
              const sp = face.wrap.querySelector(`[data-s="${i}"][data-f="speaker"]`);
              if (sp) sp.value = pick;
            }
          }
        }
        // names and place names feed the dropdowns: redraw when one is finished
        save(el.tagName === "SELECT");
      };
      if (el.tagName === "SELECT") el.onchange = set;
      else {
        el.oninput = set;
        if (f === "name" && list === "cast") {
          const was = String(d.cast[i].name || "").trim();
          el.onchange = () => {
            renamePerson(d, was, String(el.value).trim());
            save(true);
          };
        } else if (f === "name" || f === "seconds") el.onchange = () => save(true); // seconds: shows / hides the auto button
      }
    });
  bind("c", "cast");
  bind("o", "outfits");
  bind("p", "places");
  bind("r", "props");
  bind("s", "shots");

  q("[data-pic]").forEach((el) => {
    const [kind, i] = el.dataset.pic.split("|");
    const item = kind === "c" || kind === "w" ? d.cast[Number(i)] : kind === "o" ? d.outfits[Number(i)] : kind === "r" ? d.props[Number(i)] : d.places[Number(i)];
    const field = kind === "w" ? "outfit_picture" : "picture"; // w: the cast card's 👗 outfit
    wireSlot(node, el, async (pic, lib) => {
      keepOld(item, field);
      item[field] = kind === "p" ? pic : await onGrey(node, pic); // cast, outfits and props go on plain grey
      if (kind === "p") delete item.pano_prompt; // it was read from the picture before
      if (kind === "w") {
        if (lib && !String(item.outfit_notes || "").trim()) item.outfit_notes = lib.text || ""; // the library card text
        return save(true);
      }
      if (lib) { // a library pick fills what the card doesn't say yet
        if (!String(item.name || "").trim()) item.name = lib.name || "";
        if (kind === "c" && !String(item.look || "").trim()) item.look = lib.text || "";
        if (kind === "c" && lib.who) item.who = lib.who;
        if (kind !== "c" && !String(item.description || "").trim()) item.description = lib.text || "";
      }
      save(true);
    }, { c: "cast", w: "outfits", o: "outfits", r: "props" }[kind] || "");
    el.querySelector("[data-clr]")?.addEventListener("click", (e) => {
      e.stopPropagation();
      keepOld(item, field);
      item[field] = null;
      if (kind === "p") delete item.pano_prompt; // it was read from that picture
      save(true);
    });
    el.querySelector("[data-crop]")?.addEventListener("click", (e) => {
      e.stopPropagation();
      openCrop(item[field], (crop) => {
        item[field] = { ...item[field] };
        if (crop) item[field].crop = crop;
        else delete item[field].crop;
        save(true);
      });
    });
  });
  q("[data-sla]").forEach((b) => (b.onclick = () => {
    const s = d.shots[Number(b.dataset.sla)];
    s.loras = [...(s.loras || []), { lora: "", strength: 1 }]; // blank until picked: a LoRA you did not choose never goes on
    save(true);
  }));
  mountLoraControls(face.wrap, d, save); // LC123's picker, strength and Info on the 🎛 rows
  q("[data-sls]").forEach((el) => (el.onchange = () => {
    const [i, k] = el.dataset.sls.split("|").map(Number);
    const v = parseFloat(el.value);
    d.shots[i].loras[k].strength = Number.isFinite(v) ? v : 1;
    save(true);
  }));
  q("[data-sld]").forEach((b) => (b.onclick = () => {
    const [i, k] = b.dataset.sld.split("|").map(Number);
    d.shots[i].loras.splice(k, 1);
    if (!d.shots[i].loras.length) delete d.shots[i].loras;
    save(true);
  }));
  q("[data-who]").forEach((el) => (el.onchange = () => {
    const i = Number(el.dataset.who.split("|")[0]), nm = el.dataset.who.slice(el.dataset.who.indexOf("|") + 1), s = d.shots[i];
    const here = new Set(peopleOf(d, i, names));
    if (el.checked) here.add(nm);
    else {
      here.delete(nm);
      if (s.outfit) delete s.outfit[nm]; // or it would change their clothes in the shots after this one
      if (s.outfit && !Object.keys(s.outfit).length) delete s.outfit;
    }
    s.people = names.filter((n) => here.has(n));
    syncSubject(s, names);
    save(true);
  }));
  q("[data-so]").forEach((el) => (el.onchange = () => {
    const [i, nm] = [Number(el.dataset.so.split("|")[0]), el.dataset.so.slice(el.dataset.so.indexOf("|") + 1)];
    const s = d.shots[i];
    s.outfit = { ...(s.outfit || {}) };
    if (el.value && el.value !== wornBefore(d, i, nm, robeOf(d)[nm] || [])?.id) s.outfit[nm] = el.value; // the one they wear already: nothing to save
    else delete s.outfit[nm];
    if (!Object.keys(s.outfit).length) delete s.outfit;
    save(true);
  }));
  q("[data-rview]").forEach((el) => {
    const [i, k] = el.dataset.rview.split("|");
    const p = d.places[Number(i)];
    p.room_views = Array.isArray(p.room_views) ? p.room_views : [];
    wireSlot(node, el, (pic) => {
      if (k === "new") p.room_views.push(pic);
      else p.room_views[Number(k)] = pic;
      p.room_views = p.room_views.slice(0, 3);
      save(true);
    });
    el.querySelector("[data-clr]")?.addEventListener("click", (e) => {
      e.stopPropagation();
      p.room_views.splice(Number(k), 1);
      save(true);
    });
  });
  q("[data-r360]").forEach((b) => (b.onclick = async () => {
    const p = d.places[Number(b.dataset.r360)];
    b.disabled = true;
    try {
      const j = await api.fetchApi("/lc_h3/story/room_views", { method: "POST", body: JSON.stringify({ project: d.project || "", place: p }) }).then((r) => r.json());
      if (j.error) throw new Error(j.error);
      p.room_views = j.views;
      save(true);
      status(node, `🧭 ${p.name}: three more room angles cut from the 360.`);
    } catch (e) {
      status(node, `🧭 ${e.message}`);
      b.disabled = false;
    }
  }));
  q("[data-anch]").forEach((el) => {
    const [i, k] = el.dataset.anch.split("|");
    const p = d.places[Number(i)];
    p.anchors = Array.isArray(p.anchors) ? p.anchors : [];
    wireSlot(node, el, (pic) => {
      if (k === "new") p.anchors.push(pic);
      else p.anchors[Number(k)] = pic;
      save(true);
    });
    el.querySelector("[data-clr]")?.addEventListener("click", (e) => {
      e.stopPropagation();
      p.anchors.splice(Number(k), 1);
      save(true);
    });
  });
  q("[data-pano]").forEach((el) => {
    const p = d.places[Number(el.dataset.pano)];
    wireSlot(node, el, (pic, lib) => {
      keepOld(p, "panorama");
      p.panorama = pic;
      if (lib && !String(p.description || "").trim()) p.description = lib.text || "";
      if (lib && !String(p.name || "").trim()) p.name = lib.name || "";
      save(true);
    }, "360");
    el.querySelector("[data-clr]")?.addEventListener("click", (e) => {
      e.stopPropagation();
      keepOld(p, "panorama");
      p.panorama = null;
      save(true);
    });
  });
  q("[data-panopv]").forEach((el) => {
    const i = Number(el.dataset.panopv);
    paintPano(node, el, i);
    for (const f of ["name", "description"]) // it follows the card as that is typed
      face.wrap.querySelector(`[data-p="${i}"][data-f="${f}"]`)?.addEventListener("input", () => { if (!node.__lcstEditing?.has(`pano:${d.places[i].id}`)) paintPano(node, el, i); });
  });
  q("[data-panoedit]").forEach((b) => (b.onclick = (e) => {
    e.preventDefault();
    e.stopPropagation();
    const i = Number(b.dataset.panoedit), key = `pano:${d.places[i].id}`;
    (node.__lcstEditing = node.__lcstEditing || new Set()).add(key);
    (node.__lcstOpen = node.__lcstOpen || new Set()).add(key);
    b.closest("details").open = true;
    paintPano(node, face.wrap.querySelector(`[data-panopv="${i}"]`), i);
    fit(node);
  }));
  q("[data-panoref]").forEach((b) => (b.onclick = (e) => {
    e.preventDefault();
    e.stopPropagation();
    const i = Number(b.dataset.panoref);
    paintPano(node, face.wrap.querySelector(`[data-panopv="${i}"]`), i);
    b.textContent = "✓";
    setTimeout(() => (b.textContent = "↻"), 900);
  }));
  q("[data-von]").forEach((b) => (b.onclick = () => {
    const i = Number(b.dataset.von);
    const s = d.shots[i];
    if (s.view?.on) s.view.on = false;
    else {
      // start from the last angle this shot had, else the angle of the shot before in the same place
      const place = shotPlace(d, i);
      const before = d.shots.slice(0, i).reverse().find((x, k) => x.view?.on && shotPlace(d, i - 1 - k) === place);
      s.view = { ...VIEW_DEFAULT, ...(before?.view || {}), ...(s.view || {}), behind: s.view?.behind ?? "", on: true };
    }
    save(true);
  }));
  q("[data-auto]").forEach((b) => (b.onclick = () => {
    d.shots[Number(b.dataset.auto)].seconds = "";
    save(true);
  }));
  q("[data-vb]").forEach((el) => (el.oninput = () => {
    d.shots[Number(el.dataset.vb)].view.behind = el.value;
    save(false);
  }));
  q("[data-start]").forEach((el) => {
    const s = d.shots[Number(el.dataset.start)];
    wireSlot(node, el, (pic) => {
      keepOld(s, "start");
      s.start = pic;
      save(true);
    });
    el.querySelector("[data-clr]")?.addEventListener("click", (e) => {
      e.stopPropagation();
      keepOld(s, "start");
      s.start = null;
      save(true);
    });
  });
  q("[data-end]").forEach((el) => {
    const s = d.shots[Number(el.dataset.end)];
    wireSlot(node, el, (pic) => {
      keepOld(s, "end");
      s.end = pic;
      save(true);
    });
    el.querySelector("[data-clr]")?.addEventListener("click", (e) => {
      e.stopPropagation();
      keepOld(s, "end");
      s.end = null;
      save(true);
    });
  });
  // minimized shots: kept with the workflow (node properties), not in the story, so nothing counts as edited
  q("[data-min]").forEach((b) => (b.onclick = (e) => {
    e.stopPropagation();
    const id = d.shots[Number(b.dataset.min)]?.id;
    node.properties = node.properties || {};
    const m = new Set(node.properties.lcstMin || []);
    if (m.has(id)) m.delete(id);
    else m.add(id);
    node.properties.lcstMin = [...m];
    save(true);
  }));
  q("[data-minall]").forEach((b) => (b.onclick = (e) => {
    e.stopPropagation();
    node.properties = node.properties || {};
    node.properties.lcstMin = b.dataset.minall === "1" ? d.shots.map((x) => x.id) : [];
    save(true);
  }));
  q("[data-box]").forEach((b) => (b.onclick = () => {
    const s = d.shots[Number(b.dataset.box)];
    node.__lcstBox = node.__lcstBox || new Set();
    if (node.__lcstBox.has(s.id)) node.__lcstBox.delete(s.id);
    else node.__lcstBox.add(s.id);
    save(true);
  }));
  q("[data-bk]").forEach((box) => blockingEditor(node, d, Number(box.dataset.bk), box, () => save(false)));
  q("[data-vp]").forEach((b) => (b.onclick = () => {
    const [i, y] = b.dataset.vp.split("|").map(Number);
    d.shots[i].view.yaw = y;
    save(true);
  }));
  q("[data-view]").forEach((box) => {
    const i = Number(box.dataset.view);
    const place = shotPlace(d, i);
    wireView(box, d.shots[i].view, viewURL(place?.panorama), () => Number(place?.front?.yaw) || 0, save);
  });
  q("[data-front]").forEach((box) => {
    const p = d.places[Number(box.dataset.front)];
    p.front = { yaw: 0, pitch: 0, fov: 90, ...(p.front || {}) };
    // the shots in this place count their angle from here: redraw them as it turns
    wireView(box, p.front, viewURL(p.panorama), 0, (re) => {
      save(re);
      q("[data-view]").forEach((b) => b._lcDraw?.());
    });
  });
  q("[data-voice]").forEach((b) => (b.onclick = () => openVoiceMenu(node, d, b, save, () => {
    const inp = document.createElement("input");
    inp.type = "file";
    inp.accept = "audio/*";
    inp.onchange = async () => {
      if (!inp.files?.[0]) return;
      try {
        d.cast[Number(b.dataset.voice)].voice = await upload(inp.files[0], d.project);
        save(true);
      } catch (e) {
        status(node, e.message, true);
      }
    };
    inp.click();
  })));
  q("[data-rec]").forEach((b) => (b.onclick = () => openLinePicker(node, d, Number(b.dataset.rec), save)));
  q("[data-norec]").forEach((b) => (b.onclick = () => {
    d.shots[Number(b.dataset.norec)].line_audio = null;
    save(true);
  }));
  q("[data-lsn]").forEach((sel) => (sel.onchange = async () => {
    const i = Number(sel.dataset.lsn), s = d.shots[i];
    const l = d.shots[i + 1]?.listen?.of === s.id ? d.shots[i + 1] : null;
    if (!sel.value) {
      if (l) {
        d.shots.splice(i + 1, 1);
        save(true);
        status(node, `👂 Shot ${shotNo(d, i)}a (the listener) was taken out.`);
        return;
      }
    } else if (l) l.framing = sel.value;
    else {
      const others = names.filter((n) => n !== s.speaker);
      const said = `${s.subject || ""} ${s.action || ""} ${s.after || ""}`.toLowerCase();
      const who = others.find((n) => said.includes(n.toLowerCase())) || others.find((n) => d.shots.some((x) => x !== s && x.subject === n && shotPlace(d, d.shots.indexOf(x)) === shotPlace(d, i))) || others[0];
      const card = d.cast.find((c) => String(c.name || "").trim() === who) || {};
      const their = ["woman", "girl"].includes(card.who) ? "her" : ["man", "boy"].includes(card.who) ? "his" : "their";
      d.shots.splice(i + 1, 0, { id: uid("s"), listen: { of: s.id, cut: "", side: "right" }, framing: sel.value, subject: who, move: "still", join: "cut",
        where: "", action: `${who} listens, ${their} lips closed.`, speaker: "", line: "", after: "", seconds: "" });
      const made = d.shots[i + 1];
      node.__lcstNew = { id: made.id, t: Date.now() };
      const tell = () => {
        status(node, `👂 Shot ${shotNo(d, i + 1)} was added under shot ${shotNo(d, i)}: ${who} listens.`);
        setTimeout(() => {  // bring the new card on screen: only the Story's own list scrolls, never the canvas
          const el = node.__lcst?.wrap.querySelector(`[data-ear="${made.id}"]`);
          let box = el?.parentElement;
          while (box && !(box.scrollHeight > box.clientHeight + 4 && /auto|scroll/.test(getComputedStyle(box).overflowY))) box = box === node.__lcst.wrap ? null : box.parentElement;
          if (!box) return;
          const k = box.getBoundingClientRect().height / box.offsetHeight || 1;  // the canvas zoom
          const a = el.getBoundingClientRect(), r = box.getBoundingClientRect();
          if (a.top < r.top || a.bottom > r.bottom) box.scrollTop += (a.top - r.top - r.height * 0.3) / k;
        }, 80);
      };
      save(true);
      tell();
      const j = await api.fetchApi(`/lc_h3/story/speaker_side?project=${encodeURIComponent(d.project || "")}&shot=${encodeURIComponent(s.id)}`).then((r) => r.json()).catch(() => ({}));
      const now = getData(node);  // the board may have changed while the finished shot was read
      const mine = now.shots.find((x) => x.id === made.id);
      if (j.side && mine?.listen && mine.listen.side !== j.side) {
        mine.listen.side = j.side;
        setData(node, now, true);
        tell();
      }
      return;
    }
    save(true);
  }));
  q("[data-lcut]").forEach((el) => (el.oninput = () => {
    d.shots[Number(el.dataset.lcut)].listen.cut = el.value.trim().replace(",", ".");
    save(false);
  }));
  q("[data-lside]").forEach((sel) => (sel.onchange = () => {
    d.shots[Number(sel.dataset.lside)].listen.side = sel.value;
    save(true);
  }));
  q("[data-rm],[data-rmw],[data-rmo]").forEach((sel) => (sel.onmousedown = () => refmodFetch(node)));
  q("[data-rm]").forEach((sel) => (sel.onchange = () => {
    d.cast[Number(sel.dataset.rm)].refmod = sel.value || null;
    save(true);
  }));
  q("[data-rmw]").forEach((sel) => (sel.onchange = () => {
    d.cast[Number(sel.dataset.rmw)].outfit_refmod = sel.value || null;
    save(true);
  }));
  q("[data-rmo]").forEach((sel) => (sel.onchange = () => {
    d.outfits[Number(sel.dataset.rmo)].refmod = sel.value || null;
    save(true);
  }));
  q("[data-novoice]").forEach((b) => (b.onclick = () => {
    d.cast[Number(b.dataset.novoice)].voice = null;
    save(true);
  }));
  q("[data-copy]").forEach((b) => (b.onclick = async () => {
    const c = d.cast[Number(b.dataset.copy)];
    const text = `${c.name}, a ${c.who || "person"} ${c.look || ""}`.trim();
    try {
      await navigator.clipboard.writeText(text);
      status(node, `Copied: ${text.slice(0, 60)}`);
    } catch (_) {
      window.prompt("Copy this:", text);
    }
  }));
  q("[data-del]").forEach((b) => (b.onclick = () => {
    const [list, i] = b.dataset.del.split("|");
    if (b.dataset.sure !== "1") {
      b.dataset.sure = "1";
      b.textContent = "sure?";
      setTimeout(() => {
        if (b.isConnected) {
          b.dataset.sure = "";
          b.innerHTML = TRASH;
        }
      }, 2500);
      return;
    }
    const [gone] = d[list].splice(Number(i), 1);
    if (list === "shots" && d.shots[Number(i)]?.listen?.of === gone.id) d.shots.splice(Number(i), 1);  // its listener goes with it
    save(true);
  }));
  q("[data-mv]").forEach((b) => (b.onclick = () => {
    const [i, dir] = b.dataset.mv.split("|").map(Number);
    const [s] = d.shots.splice(i, 1);
    let to = i + dir;
    if (dir > 0 && d.shots[i]?.listen?.of === s.id) to += 1;  // step over its own listener
    if (dir > 0 && d.shots[to]?.listen) to += 1;
    if (dir < 0 && d.shots[to]?.listen) to -= 1;
    d.shots.splice(Math.max(0, to), 0, s);
    followListeners(d);
    save(true);
  }));
  q("[data-keep]").forEach((b) => (b.onclick = () => {
    const [kind, i] = b.dataset.keep.split("|");
    saveCard(node, kind, d[kind][Number(i)], b);
  }));
  q("[data-mine]").forEach((b) => (b.onclick = () => openSavedCards(node, d, b.dataset.mine, b, save)));
  q("[data-add]").forEach((b) => (b.onclick = () => {
    const list = b.dataset.add;
    if (list === "cast") d.cast.push({ id: uid("c"), name: "", who: d.cast.length % 2 ? "man" : "woman", look: "", picture: null, voice: null });
    else if (list === "places") d.places.push({ id: uid("p"), name: d.places.length ? "" : "the place", description: "", sound: "", picture: null, anchors: [] });
    else if (list === "props") d.props.push({ id: uid("r"), name: "", description: "", picture: null });
    else if (list === "outfits") d.outfits.push({ id: uid("o"), name: "", who: names.length === 1 ? names[0] : "", description: "", picture: null });
    else {
      const first = !d.shots.length;
      d.shots.push({ id: uid("s"), framing: first ? "wide shot" : "close-up", subject: first ? "everyone" : names[0] || "everyone", move: "still",
        join: "cut", where: "", action: "", speaker: "", line: "", after: "", seconds: "",
        ...(names.length ? { people: first ? [...names] : [names[0]] } : {}) });
    }
    save(true);
    const sel = list === "cast" ? `[data-c="${d.cast.length - 1}"][data-f="name"]` : list === "places" ? `[data-p="${d.places.length - 1}"][data-f="name"]`
      : list === "props" ? `[data-r="${d.props.length - 1}"][data-f="name"]` : list === "outfits" ? `[data-o="${d.outfits.length - 1}"][data-f="name"]`
      : `[data-s="${d.shots.length - 1}"][data-f="action"]`;
    face.wrap.querySelector(sel)?.focus();
  }));
  q("[data-pvd]").forEach((el) => el.addEventListener("toggle", () => {
    node.__lcstOpen = node.__lcstOpen || new Set();
    if (el.open) node.__lcstOpen.add(el.dataset.pvd);
    else node.__lcstOpen.delete(el.dataset.pvd);
    fit(node);
  }));
  q("[data-pvedit]").forEach((b) => (b.onclick = (e) => {
    e.preventDefault();
    e.stopPropagation();
    const i = Number(b.dataset.pvedit);
    const id = getData(node).shots[i]?.id;
    node.__lcstEditing = node.__lcstEditing || new Set();
    node.__lcstOpen = node.__lcstOpen || new Set();
    node.__lcstEditing.add(id);
    node.__lcstOpen.add(id);
    const det = b.closest("details");
    if (det) det.open = true;
    const sh = node.__lcst.preview?.shots?.find((x) => x.shot === i + 1);
    const pv = face.wrap.querySelector(`[data-pv="${i}"]`);
    if (sh && pv) paintPrompt(node, pv, sh, i);
    fit(node);
  }));
  q("[data-pvref]").forEach((b) => (b.onclick = async (e) => {
    e.preventDefault();
    e.stopPropagation();
    clearTimeout(node.__lcstT);
    b.textContent = "…";
    await preview(node);
    b.textContent = "✓";
    setTimeout(() => (b.textContent = "↻"), 900);
  }));
  q("[data-model]").forEach((sel) => {
    fillModels(sel, d);
    sel.onchange = () => {
      d.model = sel.value;
      save(false);
    };
  });
  q("[data-write]").forEach((b) => (b.onclick = () => openWriter(node)));
  q("[data-brefresh]").forEach((b) => (b.onclick = () => refreshBoard(node)));
  q("[data-bmovie]").forEach((b) => (b.onclick = () => {
    const m = node.__lcst.board?.movie;
    if (m) openPlayer(node, [{ video: m }], null, 0, true);
  }));
  q("[data-load]").forEach((b) => (b.onclick = () => loadProject(node, b)));
  q("[data-save]").forEach((b) => (b.onclick = () => saveProject(node)));
  q("[data-saveas]").forEach((b) => (b.onclick = () => saveProjectAs(node, b)));
  q("[data-new]").forEach((b) => (b.onclick = () => newProject(node)));
  q("[data-export]").forEach((b) => (b.onclick = () => exportProject(node, b)));
  q("[data-finish]").forEach((b) => {
    b.onclick = () => finishMovie(node, b);
    // shown only in a workflow with a Finish switch; the board can draw before that node has loaded
    const show = () => (b.style.display = finishSwitches().length ? "" : "none");
    show();
    setTimeout(show, 1500);
  });
  q("[data-import]").forEach((b) => (b.onclick = () => importProject(node, b)));
  q("[data-p360]").forEach((b) => (b.onclick = () => pano360FromRoom(node, Number(b.dataset.p360))));

  q("[data-pic],[data-pano],[data-start],[data-end]").forEach((el) => decorateSlot(node, d, el, save));

  // a click on a section's title bar folds it away (kept with the workflow); the bar's own buttons still work
  const folded = new Set(node.properties?.lc_story_folded || []);
  face.inner.querySelectorAll("section.lcst-part:not(.lcst-top)").forEach((sec) => {
    const h = sec.querySelector(".lcst-h");
    const key = (h?.querySelector("span")?.textContent || "").replace(/[^\p{L}\p{N} ]/gu, "").trim().toLowerCase();
    if (!h || !key) return;
    h.insertAdjacentHTML("afterbegin", `<span class="lcst-fold">${folded.has(key) ? "▸" : "▾"}</span>`);
    sec.classList.toggle("min", folded.has(key));
    h.onclick = (e) => {
      if (e.target.closest("button,input,select")) return;
      const set = new Set(node.properties?.lc_story_folded || []);
      set.has(key) ? set.delete(key) : set.add(key);
      node.properties = { ...(node.properties || {}), lc_story_folded: [...set] };
      sec.classList.toggle("min", set.has(key));
      h.querySelector(".lcst-fold").textContent = set.has(key) ? "▸" : "▾";
      refold(node);
    };
  });

  // keep typing where it was after a redraw
  if (fkey) {
    const [k, c, p, s, f] = fkey.split("|");
    const sel = k ? `[data-k="${k}"]` : c ? `[data-c="${c}"][data-f="${f}"]` : p ? `[data-p="${p}"][data-f="${f}"]` : s ? `[data-s="${s}"][data-f="${f}"]` : "";
    if (sel) face.wrap.querySelector(sel)?.focus();
  }
  paintPreview(node);
  paintBoard(node);
  paintFiles(node);
  paintSize(node);
  fit(node);
}

/** Old stories (or the example) without ids: give every card one, so takes stay with their shot. */
function ensureIds(node) {
  const d = getData(node);
  let changed = false;
  for (const [list, p] of [["cast", "c"], ["outfits", "o"], ["places", "p"], ["props", "r"], ["shots", "s"]])
    for (const it of d[list]) if (!it.id) (it.id = uid(p)), (changed = true);
  if (changed) widget(node, "story").value = JSON.stringify(d);
}


// ------------------------------------------------------------------ LC H3 Story (Suite): the project is 📁 Project's
const SUITE = "LCH3StorySuite";
const isStory = (n) => n?.type === NODE || n?.type === SUITE;
const PROJ_NONE = "📂 No project", PROJ_NEW = "➕ new project";

/** The project the 📁 Project node wired into project gives ("" = none picked). */
function suiteProject(node) {
  const inp = (node.inputs || []).find((i) => i.name === "project");
  if (inp?.link == null) return "";
  const link = node.graph?.links?.[inp.link] ?? node.graph?.links?.get?.(inp.link);
  let src = link && node.graph.getNodeById(link.origin_id);
  if (src?.type === "GetNode") {
    const nm = src.widgets?.[0]?.value;
    const set = node.graph._nodes.find((n) => n.type === "SetNode" && n.widgets?.[0]?.value === nm);
    const l2 = set?.inputs?.[0]?.link != null && (node.graph.links?.[set.inputs[0].link] ?? node.graph.links?.get?.(set.inputs[0].link));
    src = l2 ? node.graph.getNodeById(l2.origin_id) : null;
  }
  if (!src) return "";
  if (src.type !== "LCH3Project") return String(src.widgets?.find((w) => typeof w.value === "string")?.value || "").trim();
  const pick = String(src.widgets?.find((w) => w.name === "project")?.value || "");
  if (pick === PROJ_NONE) return "";
  if (pick === PROJ_NEW) return String(src.widgets?.find((w) => w.name === "new_name")?.value || "").trim();
  return pick;
}

/** Follows 📁 Project: the board it leaves is saved, the project it picks is loaded (an old one converted once first),
 * and edits save by themselves a few seconds after the last change. */
async function suiteTick(node) {
  if (!node.__lcst || node.__lcstSuiteBusy) return;
  node.__lcstSuiteBusy = true;
  try {
    const want = suiteProject(node);
    const d = getData(node);
    if (want !== (node.__lcstSuiteProj ?? d.project)) {
      if (d.project && hasContent(d) && boardSig(d) !== node.__lcstSuiteSig) await saveProject(node); // leaving: keep its edits
      node.__lcstSuiteProj = want;
      if (!want) {
        status(node, "Pick a project in 📁 Project.", true);
      } else {
        const c = await api.fetchApi("/lc_h3/story/convert", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ project: want }) }).then((r) => r.json()).catch(() => ({}));
        const j = await api.fetchApi(`/lc_h3/story/load?project=${encodeURIComponent(want)}&t=${Date.now()}`).then((r) => r.json()).catch(() => ({}));
        if (j.story) {
          setData(node, { ...blank(), ...j.story, project: want, model: d.model }, true);
          await new Promise((r) => setTimeout(r, 400)); // the board redraws first, then the message shows
          status(node, c.converted ? `Converted "${want}" to the Suite: ${c.copied || 0} files copied into the project. The old story is kept as story_before_suite.json.`
            : `Loaded "${want}".`);
          checkFiles(node);
        } else {
          if (node.properties) node.properties.lcstMin = [];
          node.__lcstBox?.clear?.();
          setData(node, { ...blank(), project: want, model: d.model }, true);
          await new Promise((r) => setTimeout(r, 400));
          status(node, `New project "${want}". The board saves into it by itself.`);
        }
      }
      node.__lcstSuiteSig = boardSig(getData(node));
      node.__lcstSuiteEdit = 0;
      return;
    }
    // a workflow just opened on its own project: a newer save in the folder wins, or this older copy would go over it
    if (want && node.__lcstSuiteSig === undefined && !node.__lcstSuiteLooked) {
      node.__lcstSuiteLooked = true;
      if (await pickUpNewerSave(node)) node.__lcstSuiteSig = boardSig(getData(node));
      return;
    }
    // edits save by themselves, 4 s after the last change
    const sig = boardSig(d);
    if (!want || sig === node.__lcstSuiteSig) return (node.__lcstSuiteEdit = 0);
    if (!node.__lcstSuiteEdit) return (node.__lcstSuiteEdit = Date.now());
    if (Date.now() - node.__lcstSuiteEdit < 4000) return;
    if (d.project !== want) setData(node, { ...d, project: want }, false);
    await saveProject(node);
    node.__lcstSuiteSig = boardSig(getData(node));
    node.__lcstSuiteEdit = 0;
  } finally {
    node.__lcstSuiteBusy = false;
  }
}

// 📁 Project's 📦 / 📥: "lc-h3-flush" saves the open boards first, "lc-h3-reload" loads a project that was replaced on disk
document.addEventListener("lc-h3-flush", (e) => {
  for (const n of everyNode())
    if (n.type === SUITE && n.__lcst && getData(n).project && hasContent(getData(n)) && boardSig(getData(n)) !== n.__lcstSuiteSig)
      e.detail.wait.push(saveProject(n).then(() => (n.__lcstSuiteSig = boardSig(getData(n)))));
});
document.addEventListener("lc-h3-reload", (e) => {
  for (const n of everyNode())
    if (n.type === SUITE && n.__lcst && getData(n).project === e.detail.project) {
      n.__lcstSuiteSig = boardSig(getData(n)); // the board on screen is the old one: never saved over the new
      n.__lcstSuiteProj = "\u0000";
    }
});

app.registerExtension({
  name: "LC.AV.H3Story",
  setup() {
    setInterval(pollLoraFits, 2000); // ⚠️ on shot LoRAs that don't fit Make's model (needs LC123)
    // a finished run may have made a shot: every Story node looks for new takes
    api.addEventListener("execution_success", () => {
      for (const n of everyNode()) if (isStory(n) && n.__lcst) refreshBoard(n), checkFiles(n); // a RefMod may have been made over
    });
    // a stopped or failed run made nothing: ⏳ queued goes back to what the shot was
    for (const ev of ["execution_interrupted", "execution_error"])
      api.addEventListener(ev, async () => {
        await new Promise((r) => setTimeout(r, 800)); // the stopped job is out of the queue by then
        for (const n of everyNode()) {
          if (!isStory(n) || !n.__lcst?.queued) continue;
          const still = await queuedRedos(getData(n).project).catch(() => []); // the other ↻ shots are still waiting
          const by = Object.fromEntries((n.__lcst.board?.shots || []).map((s) => [s.shot_id, s.segments?.[0]?.index]));
          n.__lcst.queued = Object.fromEntries(Object.entries(n.__lcst.queued).filter(([id]) => still.includes(by[id])));
          paintBoard(n);
        }
      });
    document.addEventListener("lc-h3-making", () => {
      for (const n of everyNode()) if (isStory(n) && n.__lcst) paintBoard(n);
    });
    // LC H3 Save to Story put a picture on a card (story.json is saved already): the open Story node takes it too
    api.addEventListener("executed", (e) => {
      const p = e.detail?.output?.lc_story_card?.[0];
      if (!p) return;
      for (const n of everyNode()) if (isStory(n) && getData(n).project === p.project) applyCard(n, p);
    });
  },
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE && nodeData?.name !== SUITE) return;
    const suite = nodeData.name === SUITE;
    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated?.apply(this, arguments);
      hideJson(this);
      ensureIds(this);
      render(this);
      schedulePreview(this);
      if (!this.size || this.size[0] < MIN_W) this.setSize([MIN_W, this.computeSize()[1]]);
      if (suite) this.__lcstSuite = true, this.__lcstSuiteTimer = setInterval(() => suiteTick(this), 1500);
      return r;
    };
    // never override configure() or touch node.pos: the default restore path runs untouched
    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = onConfigure?.apply(this, arguments);
      if (!this.color && !this.bgcolor) (this.color = "#1a5a7a"), (this.bgcolor = "#0a0a0a"); // the pack color (saved colors win)
      hideJson(this);
      ensureIds(this);
      render(this);
      schedulePreview(this);
      if (!suite) pickUpNewerSave(this); // the Suite node loads from 📁 Project instead
      fetchLibraryPics(this);
      return r;
    };
    if (suite) {
      const onRemoved = nodeType.prototype.onRemoved;
      nodeType.prototype.onRemoved = function () {
        clearInterval(this.__lcstSuiteTimer);
        return onRemoved?.apply(this, arguments);
      };
    }
    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      const r = onExecuted?.apply(this, arguments);
      markSaved(this, message?.lc_saved?.[0]); // Run saved story.json
      applyFiles(this, message?.lc_files?.[0]);
      return r;
    };
  },
});

/** A picture from LC H3 Save to Story: into its slot on the card (a new card when the name had none). */
function applyCard(node, p) {
  const d = getData(node);
  const kind = p.kind === "character" ? "cast card" : p.kind; // saved before the rename
  // "cast outfit" (the cast card's 👗 slot) was missing here: the picture saved, the node never took it, and its next
  // Run wrote the card back without it (2026-11-07, "Uber run": outfit cards never populated)
  const list = kind === "cast card" || kind === "cast outfit" ? d.cast : kind === "outfit" ? d.outfits : kind === "prop" ? d.props
    : kind === "shot start" || kind === "shot end" ? d.shots : d.places;
  const slot = { "cast card": "picture", "cast outfit": "outfit_picture", outfit: "picture", place: "picture", prop: "picture",
    "360 panorama": "panorama", "shot start": "start", "shot end": "end" }[kind];
  if (!slot) return status(node, `A picture was saved to the story as "${kind}", which this Story node doesn't know. 📂 Load the project to see it.`, true);
  const card = list.find((x) => x.id === p.id);
  if (card) {
    card[slot] = p.pic;
    if (p.card?.prev?.[slot]) card.prev = { ...(card.prev || {}), [slot]: p.card.prev[slot] }; // ↶ brings the old one back
  }
  else if (p.new) list.push(p.card);
  else return status(node, "A picture was saved to the story, but this node has no such card. 📂 Load the project to see it.", true);
  d.saved = p.saved;
  setData(node, d, true);
  status(node, `🃏 ${p.card?.name || "Shot"}: new ${slot === "panorama" ? "360" : slot === "start" ? "start frame" : slot === "end" ? "end frame" : slot === "outfit_picture" ? "👗 outfit picture" : "picture"} saved.`);
}

/** This copy matches the save on disk from time t (so only a save made elsewhere is "newer"). No redraw. */
function markSaved(node, t) {
  if (!t) return;
  const w = widget(node, "story");
  try {
    const d = JSON.parse(w.value || "{}");
    d.saved = t;
    w.value = JSON.stringify(d);
  } catch (_) {}
}

/** A workflow carries the story as it was when the workflow was saved. The project folder may hold a newer save
 * (edited and run since, maybe from another copy of the workflow): that one wins, and the status says so. */
async function pickUpNewerSave(node) {
  const d = getData(node);
  if (!d.project) return;
  checkFiles(node);
  try {
    const j = await api.fetchApi(`/lc_h3/story/load?project=${encodeURIComponent(d.project)}&t=${Date.now()}`).then((r) => r.json());
    const disk = j.story;
    if (!disk || disk.imported || !(Number(disk.saved) > (Number(d.saved) || 0) + 1)) return;
    setData(node, { ...blank(), ...disk, project: d.project, ...(node.type === SUITE ? { model: d.model } : {}) }, true);
    if (node.type === SUITE) await new Promise((r) => setTimeout(r, 400)); // the board redraws first, then the message shows
    status(node, `Loaded the latest save of "${d.project}" (${new Date(disk.saved * 1000).toLocaleString()}), newer than the copy in this workflow.`);
    return true;
  } catch (_) {}
}
