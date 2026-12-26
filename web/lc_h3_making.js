/**
 * LC H3 Make: a line at the bottom of the node says which shot it is making, by the number on its card, and how many
 * come after it: ⏳ queued (↻) or still to make (all remaining). The Story board marks the same shot 🎬 making now (it listens to "lc-h3-making").
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { everyNode, pendingShotIds } from "./lc_h3_queue.js";

let now = null; // {project, index, shot_id, label, left}
let waiting = 0;

export const makingNow = () => now;

function write(el) {
  // queued = jobs really waiting in ComfyUI. all remaining queues one shot at a time: the others are still to make
  const toMake = now ? Number(now.left) || 0 : 0;
  const more = !now ? "" : toMake > waiting ? ` · ${toMake} more to make` : waiting ? ` · ${waiting} more ⏳ queued` : "";
  el.textContent = now ? `🎬 Making shot ${now.label}${more}` : "🎬 Idle";
  el.style.color = now ? "#ffdd88" : "#7fa3b3";
}

function paint() {
  for (const n of everyNode()) if (n.__lcMaking) write(n.__lcMaking);
}

async function count() {
  if (!now) return;
  waiting = (await pendingShotIds()).length;
  paint();
}

export function setMaking(shot) {
  now = shot;
  waiting = 0;
  paint();
  document.dispatchEvent(new CustomEvent("lc-h3-making"));
  count();
}

app.registerExtension({
  name: "LC.AV.H3Making",
  setup() {
    api.addEventListener("lc_h3_making", (e) => setMaking(e.detail || null));
    api.addEventListener("status", count); // the queue changed
    for (const ev of ["execution_success", "execution_interrupted", "execution_error"]) api.addEventListener(ev, () => now && setMaking(null));
  },
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== "LCH3Make") return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = created?.apply(this, arguments);
      const el = document.createElement("div");
      el.style.cssText = "font:12px Arial,sans-serif;line-height:22px;height:22px;text-align:center;background:#0a0a0a;border-radius:5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis";
      const w = this.addDOMWidget("making_now", "lc_making_now", el, { serialize: false, getMinHeight: () => 22, getMaxHeight: () => 22 });
      w.serialize = false;
      this.__lcMaking = el;
      write(el); // the node isn't in the graph yet
      return r;
    };
  },
});
