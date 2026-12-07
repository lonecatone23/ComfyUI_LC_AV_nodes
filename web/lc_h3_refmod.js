/**
 * LC H3 RefMod Loader: a saved RefMod that is no longer in models/refmods gets "⚠️ not found" on its widget label.
 * ComfyUI keeps showing a combo's saved value even when the file is gone, which reads like the list never updates.
 * Display only: the widget name and the saved value stay the same.
 */
import { app } from "../../scripts/app.js";

const LABEL = "refmod";
const MISSING = "refmod ⚠️ not found";

function check(node) {
  const w = (node.widgets || []).find((x) => x.name === "refmod");
  if (!w) return;
  const vals = typeof w.options?.values === "function" ? w.options.values() : w.options?.values;
  if (!Array.isArray(vals)) return;
  const want = w.value && !vals.includes(w.value) ? MISSING : LABEL;
  if ((w.label || LABEL) === want) return;
  w.label = want;
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "LC.H3.RefModLoad.Missing",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "LCH3RefModLoad") return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = created?.apply(this, arguments);
      const w = (this.widgets || []).find((x) => x.name === "refmod");
      if (w) {
        const cb = w.callback;
        w.callback = (...a) => { const out = cb?.apply(w, a); check(this); return out; };
      }
      setTimeout(() => check(this), 0);
      return r;
    };
    const configured = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = configured?.apply(this, arguments);
      setTimeout(() => check(this), 0);
      return r;
    };
    // the R refresh swaps the list in place: the next frame re-checks
    const draw = nodeType.prototype.onDrawForeground;
    nodeType.prototype.onDrawForeground = function () {
      check(this);
      return draw?.apply(this, arguments);
    };
  },
});
