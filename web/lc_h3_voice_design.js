/**
 * LC H3 Voice Design: picking a set script shows its line and tone in the two boxes, so you see what H3 is asked for.
 * Editing either box switches the script to Custom. Your own line and tone are kept aside (node.properties) while a
 * script is picked, and come back when you pick Custom. On load a named script re-applies its current text.
 * The script's text follows the language and sex settings.
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_CLASS = "LCH3VoiceDesign";
let SCRIPTS = null;
const loading = api
  .fetchApi("/lc_av/h3_voice_scripts")
  .then((r) => r.json())
  .then((j) => (SCRIPTS = j.scripts || {}))
  .catch(() => (SCRIPTS = {}));

const w = (node, name) => (node.widgets || []).find((x) => x.name === name);

function setValue(node, name, value) {
  const wd = w(node, name);
  if (!wd || wd.value === value) return;
  wd.value = value;
  if (wd.inputEl && wd.inputEl.value !== value) wd.inputEl.value = value;
}

function setting(node, fn) {
  node._lcH3VDSetting = true;
  try {
    fn();
  } finally {
    node._lcH3VDSetting = false;
  }
  node.setDirtyCanvas?.(true, true);
}

// the picked script's text in the node's language, worded for its sex
function current(node) {
  const langs = SCRIPTS?.[w(node, "script")?.value];
  return langs?.[w(node, "language")?.value]?.[w(node, "sex")?.value];
}

// a set script's text, in any language
function isScriptText(line, tone) {
  return Object.values(SCRIPTS || {}).some((langs) =>
    Object.values(langs).some((sexes) => Object.values(sexes).some((x) => x.line === line && x.tone === tone)));
}

// script picked: keep the user's own text once, then show the script's
function applyScript(node, ownText = true) {
  const s = current(node);
  if (!s) return;
  const line = w(node, "line")?.value ?? "";
  const tone = w(node, "tone")?.value ?? "";
  node.properties = node.properties || {};
  if (ownText && !isScriptText(line, tone)) node.properties.lc_custom_text = { line, tone };
  setting(node, () => {
    setValue(node, "line", s.line);
    setValue(node, "tone", s.tone);
  });
}

// Custom picked by hand: bring back the user's own text, if a script had replaced it
function restoreCustom(node) {
  const saved = node.properties?.lc_custom_text;
  const line = w(node, "line")?.value ?? "";
  const tone = w(node, "tone")?.value ?? "";
  if (!saved || !isScriptText(line, tone)) return;
  setting(node, () => {
    setValue(node, "line", saved.line);
    setValue(node, "tone", saved.tone);
  });
}

function toCustom(node) {
  const wd = w(node, "script");
  if (!wd || wd.value === "Custom") return;
  wd.value = "Custom";
  node.properties = node.properties || {};
  delete node.properties.lc_custom_text; // the edited text is the custom text now
  node.setDirtyCanvas?.(true, true);
}

function hook(node) {
  if (node._lcH3VDHooked) return;
  node._lcH3VDHooked = true;
  const wrap = (name, fn) => {
    const wd = w(node, name);
    if (!wd) return;
    const old = wd.callback;
    wd.callback = function (...a) {
      const r = old?.apply(this, a);
      if (!node._lcH3VDSetting) fn();
      return r;
    };
  };
  wrap("script", () =>
    loading.then(() => (w(node, "script")?.value === "Custom" ? restoreCustom(node) : applyScript(node))));
  // a named script changes language with the node; Custom text is yours and stays
  for (const name of ["language", "sex"]) wrap(name, () => loading.then(() => applyScript(node, false)));
  for (const name of ["line", "tone"]) {
    const box = w(node, name);
    const edited = () => {
      if (node._lcH3VDSetting) return;
      const s = current(node);
      if (s && box.value !== s[name]) toCustom(node);
    };
    wrap(name, edited);
    box?.inputEl?.addEventListener("input", () => setTimeout(edited, 0)); // classic textarea: typing, not just blur
  }
}

app.registerExtension({
  name: "LC.AV.H3VoiceDesign",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE_CLASS) return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = created?.apply(this, arguments);
      hook(this);
      loading.then(() => applyScript(this));
      return r;
    };
    const configure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = configure?.apply(this, arguments);
      hook(this);
      loading.then(() => applyScript(this)); // a named script follows its current text; Custom keeps what was saved
      return r;
    };
  },
});
