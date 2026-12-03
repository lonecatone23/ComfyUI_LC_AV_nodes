/**
 * LC Load Video: a "choose video to upload" button, like ComfyUI's own load nodes.
 *  - It opens your computer's file browser. The video is copied into the input folder and its path goes in the box.
 *  - Dropping a video file on the node does the same.
 * The button lives in the browser only (not saved in the workflow), so the node's saved values stay [path, audio_only].
 * The path box still takes a pasted path (no copy).
 */
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const W = (node, name) => (node.widgets || []).find((w) => w.name === name);
const VIDEO = /\.(mp4|mov|m4v|mkv|webm|avi|gif|mpg|mpeg|wmv|flv|ts)$/i;
const LABEL = "📂 choose video to upload";

function setPath(node, path) {
  const w = W(node, "path");
  if (!w) return;
  w.value = path;
  w.callback?.(path);
  node.setDirtyCanvas?.(true, true);
}

/** Upload with progress on the button, then point the path at the copy in the input folder. */
function upload(node, file, button) {
  return new Promise((resolve, reject) => {
    const body = new FormData();
    body.append("image", file, file.name);
    body.append("type", "input");
    const xhr = new XMLHttpRequest();
    xhr.open("POST", api.apiURL("/upload/image"));
    const user = api.user || localStorage?.getItem?.("Comfy.userId");
    if (user) xhr.setRequestHeader("Comfy-User", user);
    const say = (t) => {
      if (button) button.label = button.name = t;
      node.setDirtyCanvas?.(true, true);
    };
    xhr.upload.onprogress = (e) => e.lengthComputable && say(`⏳ uploading ${Math.round((100 * e.loaded) / e.total)}%`);
    xhr.onload = async () => {
      say(LABEL);
      if (xhr.status !== 200) return reject(new Error(`upload failed (${xhr.status})`));
      const u = JSON.parse(xhr.responseText);
      try {
        const r = await api.fetchApi("/lc_av/videos");
        const hit = r.ok && ((await r.json()).videos || []).find((v) => v.type === "input" && v.name === u.name && v.subfolder === (u.subfolder || ""));
        setPath(node, hit ? hit.path : u.name);
      } catch {
        setPath(node, u.name);
      }
      resolve();
    };
    xhr.onerror = () => {
      say(LABEL);
      reject(new Error("upload failed"));
    };
    say("⏳ uploading 0%");
    xhr.send(body);
  });
}

function choose(node, button) {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = "video/*,.mkv,.avi,.ts,.flv,.wmv";
  input.style.display = "none";
  input.onchange = () => {
    const f = input.files?.[0];
    input.remove();
    if (f) upload(node, f, button).catch((e) => alert(`[LC Load Video] ${e.message}`));
  };
  document.body.appendChild(input);
  input.click();
}

app.registerExtension({
  name: "LC.LoadVideo.Pick",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "LCLoadVideo") return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = created?.apply(this, arguments);
      const b = this.addWidget("button", LABEL, null, () => choose(this, b));
      b.serialize = false; // browser only: last in the list, so saved values (matched by position) stay [path, audio_only]
      b.options = { ...(b.options || {}), serialize: false };
      return r;
    };
    nodeType.prototype.onDragOver = function (e) {
      return !!e?.dataTransfer?.types?.includes?.("Files");
    };
    nodeType.prototype.onDragDrop = function (e) {
      const f = [...(e?.dataTransfer?.files || [])].find((x) => VIDEO.test(x.name) || x.type.startsWith("video/"));
      if (!f) return false;
      const b = (this.widgets || []).find((w) => w.type === "button");
      upload(this, f, b).catch((err) => alert(`[LC Load Video] ${err.message}`));
      return true;
    };
  },
});
