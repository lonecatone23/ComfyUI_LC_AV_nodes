/**
 * Model names saved on Windows ("MiniMax\\file.safetensors") on a Linux machine, and the other way round: when a
 * workflow opens, a dropdown whose value isn't on its list takes the same name written with the other slash, if the
 * list has it. Nothing else is touched.
 */
import { app } from "../../scripts/app.js";

const flat = (s) => s.replace(/\\/g, "/");

function fix(graph, seen = new Set()) {
  if (!graph || seen.has(graph)) return 0;
  seen.add(graph);
  let n = 0;
  for (const node of graph._nodes || graph.nodes || []) {
    for (const w of node.widgets || []) {
      if (typeof w.value !== "string" || !/[\\/]/.test(w.value)) continue;
      let list = w.options?.values;
      try {
        if (typeof list === "function") list = list(w, node);
      } catch (_) {
        continue;
      }
      if (!Array.isArray(list) || list.includes(w.value)) continue;
      const hit = list.find((v) => typeof v === "string" && flat(v) === flat(w.value));
      if (hit) (w.value = hit), n++;
    }
    if (node.subgraph) n += fix(node.subgraph, seen);
  }
  return n;
}

app.registerExtension({
  name: "LC_AV.ModelSlashes",
  afterConfigureGraph() {
    const n = fix(app.rootGraph || app.graph);
    if (n) console.log(`[LC_AV] ${n} model names matched to this computer's slashes.`);
  },
});
