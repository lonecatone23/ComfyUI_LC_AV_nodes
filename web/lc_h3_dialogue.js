/**
 * LC H3 Dialogue: fix_tones and fix_text grey out while no LC Vision model reaches the vision input (nothing wired, or
 * the loader is bypassed / muted), and their tooltip says they need LC Vision. Wire a running loader and they come back.
 */
import { app } from "../../scripts/app.js";

const TYPE = "LCH3Dialogue";
const NAMES = ["fix_tones", "fix_text"];
const NEED = {
  en: "Requires LC Vision: wire an LC Vision Loader into vision.",
  zh: "需要 LC Vision：把 LC Vision Loader 接到 vision。",
  ja: "LC Vision が必要です：LC Vision Loader を vision につないでください。",
  ko: "LC Vision이 필요합니다: LC Vision Loader를 vision에 연결하세요.",
  pt: "Precisa do LC Vision: ligue um LC Vision Loader em vision.",
};
const get = (id) => app.extensionManager?.setting?.get?.(id) ?? app.ui?.settings?.getSettingValue?.(id);
const live = new Set();

function lang() {
  for (const v of [get("LC123.Notes.Language"), get("Comfy.Locale")]) {
    if (!v || v === "auto") continue;
    const base = String(v).split(/[-_]/)[0];
    return v !== "zh-TW" && NEED[base] ? base : "en";
  }
  return "en";
}

function visionOn(node) {
  const inp = (node.inputs || []).find((i) => i.name === "vision");
  if (!inp || inp.link == null) return false;
  const link = node.graph?.links?.get ? node.graph.links.get(inp.link) : node.graph?.links?.[inp.link];
  const src = link && node.graph.getNodeById(link.origin_id);
  return !!src && src.mode !== 2 && src.mode !== 4;
}

function apply(node) {
  const on = visionOn(node);
  if (node._lcVisionOn === on) return;
  node._lcVisionOn = on;
  for (const w of node.widgets || []) {
    if (!NAMES.includes(w.name)) continue;
    if (w._lcTip === undefined) w._lcTip = w.tooltip ?? null;
    w.disabled = !on;
    if (on) {
      if (w._lcTip == null) delete w.tooltip;
      else w.tooltip = w._lcTip;
    } else {
      w.tooltip = NEED[lang()];
    }
  }
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "LC_AV.H3Dialogue.VisionGate",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== TYPE) return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = created?.apply(this, arguments);
      live.add(this);
      queueMicrotask(() => apply(this));
      return r;
    };
    const configure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = configure?.apply(this, arguments);
      this._lcVisionOn = undefined;
      setTimeout(() => apply(this), 0);
      return r;
    };
    const changed = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function () {
      const r = changed?.apply(this, arguments);
      apply(this);
      return r;
    };
    const removed = nodeType.prototype.onRemoved;
    nodeType.prototype.onRemoved = function () {
      live.delete(this);
      return removed?.apply(this, arguments);
    };
  },
});

// a loader switched to bypass / mute (by hand or by a bypasser) changes nothing on this node's links: check now and then
setInterval(() => {
  for (const n of live) {
    if (!n.graph) live.delete(n);
    else apply(n);
  }
}, 500);
