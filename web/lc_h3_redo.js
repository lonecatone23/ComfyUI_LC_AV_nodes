/**
 * LC H3 Redo / LC H3 Redo Join: a setting shows only for the modes that use it.
 *   Redo: keep_voice          -> picture + sound, sound only
 *   Join: passes, split_speech -> voice swap (the mode of the LC H3 Redo wired into it)
 * Hiding is display only: the value stays saved and comes back with the mode. When the mode can't be read
 * (it is wired, or nothing is wired into Join) everything shows.
 */
import { app } from "../../scripts/app.js";

const USED_BY = {
  LCH3Redo: { keep_voice: ["picture + sound", "sound only"] },
  LCH3RedoJoin: { passes: ["voice swap"], split_speech: ["voice swap"] },
};
const find = (node, name) => node.widgets?.find((w) => w.name === name);
const wired = (node, name) => node.inputs?.some((i) => i.link != null && (i.widget?.name || i.name) === name);

function modeOf(node) {
  let from = node;
  if (node.comfyClass === "LCH3RedoJoin") {
    let slot = node.inputs?.findIndex((i) => i.name === "redo") ?? -1;
    for (let hop = 0; hop < 20 && slot >= 0; hop++) {
      from = from.getInputNode?.(slot);
      if (from?.type !== "Reroute") break;
      slot = 0;
    }
  }
  if (from?.comfyClass !== "LCH3Redo" || wired(from, "redo")) return null;
  return find(from, "redo")?.value ?? null;
}

function sync(node) {
  const mode = modeOf(node);
  let changed = false;
  for (const [name, modes] of Object.entries(USED_BY[node.comfyClass] || {})) {
    const w = find(node, name);
    if (!w) continue;
    const hide = mode !== null && !wired(node, name) && !modes.includes(mode); // a wired setting needs its socket
    if (!!w.hidden === hide) continue;
    w.hidden = hide;
    w.options = { ...w.options, hidden: hide }; // Nodes 2.0 reads it here
    changed = true;
  }
  if (!changed) return;
  node.widgets = [...node.widgets]; // Nodes 2.0 redraws the list
  node.setDirtyCanvas?.(true, true);
}

function syncJoins(graph) {
  for (const n of graph?._nodes || []) if (n.comfyClass === "LCH3RedoJoin") sync(n);
}

app.registerExtension({
  name: "LC.AV.H3Redo",
  nodeCreated(node) {
    if (!USED_BY[node.comfyClass]) return;
    const update = () => {
      sync(node);
      syncJoins(node.graph);
    };
    const mode = node.comfyClass === "LCH3Redo" ? find(node, "redo") : null;
    if (mode) {
      const picked = mode.callback;
      mode.callback = function () {
        const r = picked?.apply(this, arguments);
        update();
        return r;
      };
    }
    for (const name of ["onConfigure", "onConnectionsChange"]) {
      const was = node[name];
      node[name] = function () {
        const r = was?.apply(this, arguments);
        setTimeout(update);
        return r;
      };
    }
    setTimeout(update);
  },
});
