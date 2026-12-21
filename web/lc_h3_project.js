// LC H3 Project 📁: the project list stays current (projects made since the page loaded show up), and the name box
// only matters with ➕ new project, so it dims otherwise.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE = "LCH3Project";
const NEW = "➕ new project";
const NONE = "📂 No project";

async function refresh(node) {
  const w = node.widgets?.find((x) => x.name === "project");
  if (!w) return;
  try {
    const r = await api.fetchApi("/lc_h3/story/projects");
    const j = await r.json();
    const names = Array.isArray(j.projects) ? j.projects : [];
    w.options.values = [NONE, NEW, ...names];
    // a saved pick that's gone stays shown, so the run says so instead of quietly switching projects
    if (w.value && !w.options.values.includes(w.value)) w.options.values.push(w.value);
  } catch {
    /* outside ComfyUI or the route is down: keep the list it came with */
  }
  dim(node);
}

function dim(node) {
  const w = node.widgets?.find((x) => x.name === "project");
  const n = node.widgets?.find((x) => x.name === "new_name");
  if (!w || !n) return;
  const off = w.value !== NEW;
  n.disabled = off;
  if (n.options) n.options.disabled = off;
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "LC.AV.H3Project",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE) return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = created?.apply(this, arguments);
      const w = this.widgets?.find((x) => x.name === "project");
      if (w) {
        const cb = w.callback;
        w.callback = (v, ...rest) => {
          const out = cb?.call(w, v, ...rest);
          dim(this);
          return out;
        };
      }
      refresh(this);
      return r;
    };
    const configured = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = configured?.apply(this, arguments);
      setTimeout(() => refresh(this), 0);
      return r;
    };
  },
  async setup() {
    // a run may have made a new project: every Project node picks it up
    api.addEventListener("execution_success", () => {
      for (const n of app.graph?._nodes || []) if (n.type === NODE) refresh(n);
    });
  },
});

// LC H3 Project Settings 📁: the list of what this run will use shows on the node itself, read live from the graph
// (nothing runs). After a run it shows what was saved.
const SETTINGS = "LCH3ProjectSettings";

function signature() {
  // cheap check for "something changed": every node's mode and widget values (long text cut short)
  const parts = [];
  for (const n of app.graph?._nodes || []) {
    const vals = (n.widgets || []).map((w) => (typeof w.value === "object" ? JSON.stringify(w.value) : String(w.value)).slice(0, 120));
    parts.push(`${n.id}:${n.mode}:${vals.join("|")}`);
  }
  parts.push(String(app.graph?.links ? Object.keys(app.graph.links).length : 0));
  return parts.join(";");
}

// the LC Model Optimizer's ★ picks, shown as the file its own face shows (the file the run will load)
const OPT_FILES = { model_file: "model", text_encoder: "clip", vae: "vae", audio_vae: "audio_vae", latent_upscaler: "upscaler", lora: "lora" };
function resolvePicks(prompt) {
  for (const n of app.graph?._nodes || []) {
    const files = n._lcOptPlan?.files;
    const ins = prompt[String(n.id)]?.inputs;
    if (!Array.isArray(files) || !ins) continue;
    const byRole = Object.fromEntries(files.map((f) => [f.role, f]));
    const roles = n._lcOptPlan.roles;
    for (const [wn, role] of Object.entries(OPT_FILES)) {
      if (Array.isArray(roles) && !roles.includes(role)) { delete ins[wn]; continue; } // not used by this model
      const v = ins[wn];
      const f = byRole[role];
      if (typeof v === "string" && v.startsWith("★") && f?.label) ins[wn] = `${f.label} (${v.split(" ")[0]})`;
    }
  }
  return prompt;
}

// only the nodes the run would actually execute: everything upstream of an output node
function running(prompt) {
  const isOut = (ct) => !!LiteGraph.registered_node_types?.[ct]?.nodeData?.output_node;
  const keep = new Set();
  const stack = Object.keys(prompt).filter((id) => isOut(prompt[id]?.class_type));
  while (stack.length) {
    const id = stack.pop();
    if (keep.has(id) || !prompt[id]) continue;
    keep.add(id);
    for (const v of Object.values(prompt[id].inputs || {})) if (Array.isArray(v) && v.length === 2) stack.push(String(v[0]));
  }
  if (!keep.size) return prompt;
  return Object.fromEntries(Object.entries(prompt).filter(([id]) => keep.has(id)));
}

// the project wired into the Settings node: 📂 No project = "", ➕ new project = the name typed under it
function projectOf(node) {
  const inp = (node.inputs || []).find((i) => i.name === "project");
  if (inp?.link == null) return String(node.widgets?.find((w) => w.name === "project")?.value || "").trim();
  const link = node.graph?.links?.[inp.link] ?? node.graph?.links?.get?.(inp.link);
  let src = link && node.graph.getNodeById(link.origin_id);
  if (src?.type === "GetNode") { // through Set/Get to the node that makes it
    const name = src.widgets?.[0]?.value;
    const set = node.graph._nodes.find((n) => n.type === "SetNode" && n.widgets?.[0]?.value === name);
    const l2 = set?.inputs?.[0]?.link != null && (node.graph.links?.[set.inputs[0].link] ?? node.graph.links?.get?.(set.inputs[0].link));
    src = l2 ? node.graph.getNodeById(l2.origin_id) : null;
  }
  if (!src) return "";
  if (src.type === "LCH3Story" || src.type === "LCH3StorySuite") { // the story board's project
    try {
      return String(JSON.parse(src.widgets?.find((w) => w.name === "story")?.value || "{}").project || "").trim();
    } catch {
      return "";
    }
  }
  if (src.type !== NODE) return String(src.widgets?.find((w) => typeof w.value === "string")?.value || "").trim();
  const pick = String(src.widgets?.find((w) => w.name === "project")?.value || "");
  if (pick === NONE) return "";
  if (pick === NEW) return String(src.widgets?.find((w) => w.name === "new_name")?.value || "").trim();
  return pick;
}

async function preview(node) {
  if (!node._lcView || node._lcBusy) return;
  node._lcBusy = true;
  try {
    const p = await app.graphToPrompt();
    const out = running(resolvePicks(p?.output || {}));
    const r = await api.fetchApi("/lc_h3/project_settings/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: out, project: projectOf(node), workflow: node.widgets?.find((w) => w.name === "workflow")?.value,
        save: node.widgets?.find((w) => w.name === "save")?.value }),
    });
    const j = await r.json();
    if (j.text) node._lcView.value = j.text;
  } catch {
    /* route down or graph mid-change: keep what it shows */
  } finally {
    node._lcBusy = false;
  }
}

function addView(node) {
  if (node._lcView) return;
  const box = document.createElement("textarea");
  box.readOnly = true;
  box.placeholder = "What this run uses shows here.";
  Object.assign(box.style, {
    width: "100%", height: "100%", boxSizing: "border-box", resize: "none", fontFamily: "monospace", fontSize: "11px",
    background: "rgba(0,0,0,0.25)", color: "var(--input-text, #ddd)", border: "none", borderRadius: "4px", padding: "4px",
  });
  node.addDOMWidget("settings_view", "lc_settings_view", box, { serialize: false, getMinHeight: () => 120 });
  node._lcView = box;
  node._lcSig = "";
  node._lcTimer = setInterval(() => {
    if (!app.graph?._nodes?.includes(node)) return;
    const s = signature();
    if (s !== node._lcSig) {
      node._lcSig = s;
      preview(node);
    }
  }, 2000);
}

app.registerExtension({
  name: "LC.AV.H3ProjectSettings",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== SETTINGS) return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = created?.apply(this, arguments);
      addView(this);
      if (!this.size || this.size[1] < 260) this.setSize?.([Math.max(this.size?.[0] || 300, 300), 260]);
      return r;
    };
    const executed = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      const r = executed?.apply(this, arguments);
      const t = message?.text?.[0];
      if (t && this._lcView) this._lcView.value = t;
      return r;
    };
    const removed = nodeType.prototype.onRemoved;
    nodeType.prototype.onRemoved = function () {
      clearInterval(this._lcTimer);
      return removed?.apply(this, arguments);
    };
  },
});
