// LC H3 Project 📁: the project list stays current (projects made since the page loaded show up), and the name box
// only matters with ➕ new project, so it dims otherwise.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { tx } from "./lc_h3_i18n.js";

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

// ------------------------------------------------------------------ 📥 Import / 📦 Export
const say = (severity, detail, life = 9000) =>
  app.extensionManager?.toast?.add?.({ severity, summary: "📁 Project", detail, life });

/** A small question in the middle of the screen. buttons = [[label, value]]; Esc or a click outside = null. */
function ask(html, buttons) {
  return new Promise((done) => {
    const back = document.createElement("div");
    back.style.cssText = "position:fixed;inset:0;z-index:10000;background:#0008;display:flex;align-items:center;justify-content:center";
    const box = document.createElement("div");
    box.className = "lc-proj-ask";
    box.style.cssText = "background:#1b1b1b;color:#ddd;border:1px solid #1a5a7a;border-radius:8px;padding:16px;max-width:420px;font:13px/1.5 sans-serif";
    box.innerHTML = html;
    const row = document.createElement("div");
    row.style.cssText = "display:flex;gap:8px;margin-top:12px;flex-wrap:wrap";
    const end = (v) => {
      const ticks = Object.fromEntries([...box.querySelectorAll("input[type=checkbox]")].map((c) => [c.name, c.checked]));
      document.removeEventListener("keydown", key, true);
      back.remove();
      done(v == null ? null : { value: v, ...ticks });
    };
    const key = (e) => e.key === "Escape" && (e.stopPropagation(), end(null));
    for (const [label, value] of buttons) {
      const b = document.createElement("button");
      b.textContent = label;
      b.style.cssText = `padding:6px 12px;border-radius:6px;border:1px solid #444;cursor:pointer;color:#fff;background:${row.children.length ? "#333" : "#1a5a7a"}`;
      b.onclick = () => end(value);
      row.appendChild(b);
    }
    box.appendChild(row);
    back.appendChild(box);
    back.onpointerdown = (e) => e.target === back && end(null);
    document.addEventListener("keydown", key, true);
    document.body.appendChild(back);
  });
}

const escHtml = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

function busy(node, text) {
  node._lcProjBusy = text;
  if (node._lcProjRow) [...node._lcProjRow.children].forEach((b, i) => ((b.disabled = !!text), (b.textContent = text ? (i ? "" : text) : BTN[i][0])));
  node.setDirtyCanvas?.(true, true);
}

/** The open Story board saves its last edits before its folder is packed or replaced. */
async function flushBoards() {
  const wait = [];
  document.dispatchEvent(new CustomEvent("lc-h3-flush", { detail: { wait } }));
  await Promise.all(wait);
}

async function exportProject(node) {
  if (node._lcProjBusy) return;
  const pick = String(node.widgets?.find((w) => w.name === "project")?.value || "");
  const project = pick === NONE ? "" : pick === NEW ? String(node.widgets?.find((w) => w.name === "new_name")?.value || "").trim() : pick;
  if (!project) return say("warn", await tx("Pick the project to export first."));
  const a = await ask(
    `<b>📦 ${escHtml(project)}</b><br>${await tx("One zip with the whole project folder and its subfolders: cast, voices, lines, settings, every take and the movie.")}
    <label style="display:flex;gap:8px;margin-top:10px"><input type="checkbox" name="light"> ${await tx("Leave out the takes and movies (much smaller)")}</label>`,
    [["📦 Export", "go"], [await tx("Cancel"), null]]);
  if (!a) return;
  try {
    busy(node, "📦 packing…");
    await flushBoards();
    const r = await api.fetchApi("/lc_h3/story/export_prepare", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ project, renders: !a.light }) }).then((x) => x.json());
    if (r.error) throw new Error(r.error);
    const link = document.createElement("a"); // a plain download: gigabytes never pass through the page's memory
    link.href = api.apiURL(`/lc_h3/story/export_file?file=${encodeURIComponent(r.file)}&t=${Date.now()}`);
    link.download = r.file;
    document.body.appendChild(link);
    link.click();
    link.remove();
    say("success", await tx("{file} is on its way to your downloads ({n} files, {mb} MB).", { file: r.file, n: r.files, mb: r.mb }));
  } catch (e) {
    say("error", await tx("Not exported: {why}", { why: e.message }));
  } finally {
    busy(node, "");
  }
}

function send(node, file, name = "", overwrite = false) {
  return new Promise((done) => {
    const fd = new FormData();
    fd.append("name", name);
    fd.append("overwrite", overwrite ? "1" : "0");
    fd.append("convert", "1");
    fd.append("file", file);
    const x = new XMLHttpRequest(); // fetch can't tell how far an upload is
    x.open("POST", api.apiURL("/lc_h3/story/import"));
    if (api.user) x.setRequestHeader("Comfy-User", api.user);
    x.upload.onprogress = (e) => e.lengthComputable && busy(node, e.loaded < e.total ? `📥 ${Math.round((100 * e.loaded) / e.total)}%` : "📥 unpacking…");
    x.onload = () => {
      let j = {};
      try {
        j = JSON.parse(x.responseText);
      } catch {
        j = { error: `${x.status} ${x.statusText}` };
      }
      done({ status: x.status, ...j });
    };
    x.onerror = () => done({ status: 0, error: "ComfyUI didn't answer." });
    x.send(fd);
  });
}

function importProject(node) {
  if (node._lcProjBusy) return;
  const pick = document.createElement("input");
  pick.type = "file";
  pick.accept = ".zip";
  pick.onchange = () => pick.files?.[0] && takeZip(node, pick.files[0]);
  pick.click();
}

async function takeZip(node, file) {
  try {
    busy(node, "📥 0%");
    await flushBoards();
    let r = await send(node, file);
    if (r.status === 409) {
      busy(node, "📥 waiting…");
      const a = await ask(
        await tx("{name} is already here.<br>Replace moves the old folder to output/LC_H3/_replaced.", { name: `<b>${escHtml(r.exists)}</b>` }),
        [[await tx("Import as {name}", { name: r.suggest }), "new"], [await tx("Replace {name}", { name: r.exists }), "rep"], [await tx("Cancel"), null]]);
      if (!a) return;
      r = a.value === "new" ? await send(node, file, r.suggest) : await send(node, file, r.exists, true);
    }
    if (r.error) throw new Error(r.error);
    await refresh(node);
    const w = node.widgets.find((x) => x.name === "project");
    if (!w.options.values.includes(r.project)) w.options.values.push(r.project);
    document.dispatchEvent(new CustomEvent("lc-h3-reload", { detail: { project: r.project } }));
    w.value = r.project;
    w.callback?.(r.project);
    const lines = [await tx("{name} is imported and open.", { name: r.project })];
    if (r.converted) lines.push(await tx("It's from an older version, so it was converted. The old story is kept as story_before_suite.json."));
    const some = (l) => l.slice(0, 3).join(", ") + (l.length > 3 ? ", …" : "");
    if (r.missing?.length) lines.push("⚠️ " + (await tx("Missing files ({n}): {list}", { n: r.missing.length, list: some(r.missing) })));
    if (r.models_missing?.length) lines.push("⚠️ " + (await tx("Not on this computer: {list}", { list: some(r.models_missing) })));
    const gaps = !!(r.missing?.length || r.models_missing?.length);
    say(gaps ? "warn" : "success", lines.join(" "), gaps ? 20000 : 9000);
  } catch (e) {
    say("error", await tx("Not imported: {why}", { why: e.message }), 15000);
  } finally {
    busy(node, "");
  }
}

// The two buttons sit in the empty space beside the project output, so the node keeps its size in saved workflows.
// Nodes 2.0 doesn't draw on the canvas: there they are a row under the name.
const BTN = [["📥 Import", 10, importProject], ["📦 Export", 98, exportProject]];
const BTN_W = 82, BTN_Y = 4, BTN_H = 19;
const vue = () => !!window.LiteGraph?.vueNodesMode;

function addButtons(node) {
  if (vue()) {
    const row = document.createElement("div");
    row.style.cssText = "display:flex;gap:6px;width:100%;height:24px";
    for (const [label, , run] of BTN) {
      const b = document.createElement("button");
      b.textContent = label;
      b.style.cssText = "flex:1;border:0;border-radius:5px;background:#1a5a7a;color:#fff;font-size:12px;cursor:pointer";
      b.onclick = () => run(node);
      row.appendChild(b);
    }
    const w = node.addDOMWidget("project_zip", "lc_project_zip", row, { serialize: false, getMinHeight: () => 24, getMaxHeight: () => 24 });
    w.serialize = false;
    node._lcProjRow = row;
  }
  const draw = node.onDrawForeground;
  node.onDrawForeground = function (ctx) {
    const r = draw?.apply(this, arguments);
    if (this.flags?.collapsed || vue()) return r;
    ctx.save();
    ctx.font = "12px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const one = (label, x, w) => {
      ctx.fillStyle = "#1a5a7a";
      ctx.beginPath();
      ctx.roundRect(x, BTN_Y, w, BTN_H, 5);
      ctx.fill();
      ctx.fillStyle = "#fff";
      ctx.fillText(label, x + w / 2, BTN_Y + BTN_H / 2 + 1);
    };
    if (this._lcProjBusy) one(this._lcProjBusy, BTN[0][1], BTN[1][1] + BTN_W - BTN[0][1]);
    else for (const [label, x] of BTN) one(label, x, BTN_W);
    ctx.restore();
    return r;
  };
  const down = node.onMouseDown;
  node.onMouseDown = function (e, pos) {
    if (!vue() && !this.flags?.collapsed && pos[1] >= BTN_Y && pos[1] <= BTN_Y + BTN_H) {
      const hit = BTN.find(([, x]) => pos[0] >= x && pos[0] <= x + BTN_W);
      if (hit) {
        setTimeout(() => hit[2](this), 0);
        return true;
      }
    }
    return down?.apply(this, arguments);
  };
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
      addButtons(this);
      if (this.size[0] < 270) this.setSize?.([270, this.size[1]]);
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
