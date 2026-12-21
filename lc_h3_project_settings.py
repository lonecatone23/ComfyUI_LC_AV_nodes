"""LC H3 Project Settings 📁: writes down what a run used (models, LoRAs, sampler, steps ...) into the project folder.

output/LC_H3/<project>/settings/<workflow>.json = the last run, settings/history.jsonl = every run.
LC H3 Make also puts the same list into each take's json ("settings"), so a take always says what made it.
It records and shows. It never changes a widget.
"""

import json
import os
import re
import time

# widget names that say what a run used (inputs wired from another node are left out: they show up on that node)
MODEL_KEYS = ("base_model", "model_file", "unet_name", "ckpt_name", "model_name", "model", "diffusion_model", "clip_name", "clip_name1", "clip_name2",
              "clip_name3", "text_encoder", "vae_name", "vae", "audio_vae", "latent_upscaler", "lora_name", "lora", "upscale_model", "refmod")
RUN_KEYS = ("sampler_name", "sampler", "scheduler", "steps", "total_steps", "cfg", "shift", "denoise", "strength_model",
            "strength", "weight_dtype", "attention", "spark", "fixed_seed")
LORA_RE = re.compile(r"^lora_\d+$")  # LC LoRA Loader / power loader rows: {"on":..., "lora":..., "strength":...}
SKIP_TYPES = ("LCSaveImageMetadata",)  # writes metadata, uses nothing: its zeros would only confuse the list


def _plain(v):
    return v if isinstance(v, (str, int, float, bool)) else None


def settings_of(prompt) -> list:
    """[{node, type, title, values}] for every node in the run's prompt that names a model or a sampler setting."""
    out = []
    for nid, n in sorted((prompt or {}).items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0):
        if not isinstance(n, dict) or n.get("class_type") in SKIP_TYPES:
            continue
        ins = n.get("inputs") or {}
        vals = {}
        for k, v in ins.items():
            if isinstance(v, list):  # wired: a run setting from a plain value node (Steps slider ...) is read there
                src = ((prompt or {}).get(str(v[0])) or {}).get("inputs") or {} if v else {}
                if k not in RUN_KEYS or not any(_plain(src.get(x)) is not None for x in ("value", "int", "float")):
                    continue
                v = next(src.get(x) for x in ("value", "int", "float") if _plain(src.get(x)) is not None)
            if k in MODEL_KEYS or k in RUN_KEYS:
                pv = _plain(v)
                if k in ("vae_name", "vae") and str(pv or "").lower().startswith("tae"):  # live preview only
                    continue
                if pv not in (None, "", "None", "none"):
                    vals[k] = pv
            elif k == "lora_rows":  # LC LoRA Loader's rows: a JSON list of {on, lora, strength}
                try:
                    v = json.loads(v) if isinstance(v, str) else v
                except ValueError:
                    v = []
                for i, row in enumerate(v if isinstance(v, list) else [], 1):
                    if isinstance(row, dict) and row.get("on", True) and row.get("lora") not in (None, "", "None"):
                        vals[f"lora_{i}"] = f"{row.get('lora')} @ {row.get('strength', 1.0)}"
            elif LORA_RE.match(k) and isinstance(v, dict) and v.get("on", True) and v.get("lora") not in (None, "", "None"):
                vals[k] = f"{v.get('lora')} @ {v.get('strength', 1.0)}"
        if any(k in MODEL_KEYS or LORA_RE.match(k) for k in vals) or any(k in ("sampler_name", "scheduler", "steps", "total_steps") for k in vals):
            title = ((n.get("_meta") or {}).get("title")) or n.get("class_type", "")
            out.append({"node": str(nid), "type": n.get("class_type", ""), "title": title, "values": vals})
    return out


META_KEYS = ("seed", "steps", "cfg", "sampler", "scheduler", "denoise", "width", "height", "models", "positive", "negative")


def meta_rows(meta) -> dict:
    """The plain values of an LC Save Metadata dict, in a fixed order."""
    if not isinstance(meta, dict):
        return {}
    return {k: meta[k] for k in META_KEYS if _plain(meta.get(k)) not in (None, "", 0, 0.0)}


def optimizer_rows(summary) -> list:
    """The Optimizer summary's lines that say what was used (base, files, speed-ups); estimates and hints left out."""
    keep = []
    for line in str(summary or "").splitlines():
        s = line.strip()
        if s and not s.startswith(("estimate:", "💡", "⚠️ running")) and (":" in s):
            keep.append(s)
    return keep


def text_of(rows: list, meta=None, opt=None) -> str:
    lines = []
    if opt:
        lines.append("Model Optimizer:")
        lines += [f"  {s}" for s in opt]
    if meta:
        lines.append("Save Metadata:")
        lines += [f"  {k}: {v}" for k, v in meta.items()]
    if rows and (opt or meta):
        lines.append("Also in the workflow:")
    for r in rows:
        lines.append(f"{r['title']}:")
        lines += [f"  {k}: {v}" for k, v in r["values"].items()]
    return "\n".join(lines) or "(nothing found)"


EVERY, FIRST, NEVER = "every run", "first run only", "never"
SAVE_MODES = [EVERY, FIRST, NEVER]


def _norm(v):
    s = str(v)
    return "★" if s.startswith("★") or s.endswith("(★)") else s  # ★ Recommended = the resolved ★ file


def _tag(workflow):
    return re.sub(r"[^\w\-]", "_", str(workflow or "").strip()) or "workflow"


def face_text(prompt, project=None, workflow=None, save=None) -> str:
    """The node's face. No project: what the workflow uses now. A project: what its last run of this workflow saved,
    and every setting changed since, so the same look is one glance away."""
    live = settings_of(prompt)
    if not str(project or "").strip():
        return text_of(live)
    from .lc_h3_segment import project_dir

    base = os.path.basename(project_dir(project))
    ref = "showrunner" if save == NEVER else _tag(workflow)  # Redo / Voice match the film, they never write
    path = os.path.join(project_dir(project), "settings", ref + ".json")
    try:
        with open(path, encoding="utf-8-sig") as f:
            saved = json.load(f)
    except (OSError, ValueError):
        return f"📁 {base}: nothing saved for {ref} yet.\n\nNow in the workflow:\n" + text_of(live)
    # by node type + setting: the same sampler is titled differently in Showrunner and Redo
    now = {(r["type"], k): (r["title"], v) for r in live for k, v in r["values"].items()}
    was = {(r["type"], k): (r["title"], v) for r in saved.get("nodes") or [] for k, v in r["values"].items()}
    keys = list(now) if save == NEVER else list(was) + [k for k in now if k not in was]  # never: only what this uses
    changed = []
    for key in keys:
        a, b = (was.get(key) or (None, None))[1], (now.get(key) or (None, None))[1]
        if a is None or b is None or _norm(a) != _norm(b):
            title = (now.get(key) or was.get(key))[0]
            changed.append(f"  {title} · {key[1]}: {'(none)' if a is None else a}  →  now {'(none)' if b is None else b}")
    head = f"📁 {base} · {ref} · {'first run' if save == FIRST else 'last run'} {saved.get('saved', '?')}"
    head += f"\n⚠️ {len(changed)} changed since:\n" + "\n".join(changed) if changed else "\n✅ the workflow matches it"
    body = text_of(saved.get("nodes") or [], saved.get("metadata") or None, saved.get("optimizer") or None)
    return head + "\n\nSaved:\n" + body


class LCH3ProjectSettings:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "project": ("STRING", {"default": "", "tooltip": "The Showrunner project name (the 📁 project box). "
                                       "Blank = shows the list without saving it."}),
                "workflow": ("STRING", {"default": "showrunner", "tooltip": "Which workflow this is (showrunner, redo, "
                                        "voice, refmod ...). Each one keeps its own settings file."}),
                "save": (SAVE_MODES, {"default": EVERY, "tooltip": "every run: the file always holds the latest run (SR "
                                      "Showrunner). first run only: written once, never replaced (SR RefMod Maker). never: "
                                      "nothing is written, the node compares this workflow against the Showrunner run "
                                      "(SR Redo, SR Voice Studio)."}),
            },
            "optional": {
                "after": ("*", {"tooltip": "Optional: wire any output here so it saves after that node has run."}),
                "metadata": ("LC_SAVE_META", {"tooltip": "LC Save Metadata's metadata: prompt, seed, steps, cfg, sampler, "
                                              "scheduler, size and models, exactly as the pictures are saved with."}),
                "optimizer": ("STRING", {"forceInput": True, "tooltip": "The LC Model Optimizer's summary: the files it "
                                         "really loaded (★ Recommended resolved) and the speed-ups it used."}),
            },
            "hidden": {"prompt": "PROMPT"},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("settings",)
    OUTPUT_TOOLTIPS = ("The list of models and settings this run used.",)
    FUNCTION = "record"
    OUTPUT_NODE = True
    CATEGORY = "LC AV/H3 Long Video"
    DESCRIPTION = ("Writes down what this run used (models, text encoder, VAE, LoRAs, sampler, scheduler, steps ...) into "
                   "the project folder: settings/<workflow>.json and settings/history.jsonl. Records and shows only.")

    @classmethod
    def VALIDATE_INPUTS(cls, input_types=None, **_):
        return True

    @classmethod
    def IS_CHANGED(cls, **_):
        return time.time()

    def record(self, project, workflow, save=EVERY, after=None, metadata=None, optimizer=None, prompt=None):
        rows = settings_of(prompt)
        meta, opt = meta_rows(metadata), optimizer_rows(optimizer)
        text = text_of(rows, meta, opt)
        if str(project or "").strip() and save == NEVER:  # records nothing: shows how the run compares with the film
            return {"ui": {"text": [face_text(prompt, project, workflow, save)]}, "result": (text,)}
        if str(project or "").strip() and save == FIRST:
            from .lc_h3_segment import project_dir

            if os.path.isfile(os.path.join(project_dir(project), "settings", _tag(workflow) + ".json")):
                return {"ui": {"text": [face_text(prompt, project, workflow, save)]}, "result": (text,)}
        if str(project or "").strip():
            from .lc_h3_segment import project_dir

            folder = os.path.join(project_dir(project), "settings")
            os.makedirs(folder, exist_ok=True)
            tag = re.sub(r"[^\w\-]", "_", str(workflow or "").strip()) or "workflow"
            entry = {"workflow": tag, "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "optimizer": opt, "metadata": meta,
                     "nodes": rows}
            with open(os.path.join(folder, tag + ".json"), "w", encoding="utf-8") as f:
                json.dump(entry, f, indent=1, ensure_ascii=False)
            with open(os.path.join(folder, "history.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            text = f"saved {os.path.basename(project_dir(project))}/settings/{tag}.json\n\n" + text
        return {"ui": {"text": [text]}, "result": (text,)}


class LCH3ProjectPath:
    """The save prefix for a file that belongs in a Showrunner project: LC_H3/<project>/<folder>/<project>_<name>."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "project": ("STRING", {"default": "", "tooltip": "The Showrunner project name (the 📁 project box)."}),
                "folder": ("STRING", {"default": "", "tooltip": "A folder inside the project (voices, lines, cast/Anika ...). "
                                      "Blank = the project folder itself, next to the movie."}),
                "name": ("STRING", {"default": "final", "tooltip": "Added to the project name: final -> <project>_final_00001. "
                                    "Blank = the project name alone."}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("filename_prefix", "project", "folder")
    OUTPUT_TOOLTIPS = ("Plug into a save node's filename_prefix.", "The project name as its folder spells it.",
                       "The folder alone (LC_H3/<project>/<folder>), for a folder node.")
    FUNCTION = "path"
    CATEGORY = "LC AV/H3 Long Video"
    DESCRIPTION = ("Where a Showrunner Suite workflow saves: inside output/LC_H3/<project>/, named after the project. "
                   "Same folder rule as the Story board, so odd characters land in the same folder.")

    def path(self, project, folder, name):
        from .lc_h3_segment import project_dir

        parts = [p for p in re.split(r"[\\/]+", str(folder or "")) if p.strip(" .")]
        parts = [re.sub(r"[^\w\- ]", "_", p).strip() for p in parts]
        nm = re.sub(r"[^\w\- ]", "_", str(name or "").strip())
        if not str(project or "").strip():  # 📂 No project: plain names in output/LC_H3/_No project
            return ("/".join(["LC_H3", NO_FOLDER, *parts, nm or "output"]), "", "/".join(["LC_H3", NO_FOLDER, *parts]))
        base = os.path.basename(project_dir(project))
        stem = f"{base}_{nm}" if nm else base
        return ("/".join(["LC_H3", base, *parts, stem]), base, "/".join(["LC_H3", base, *parts]))


class LCH3ProjectMovie:
    """The movie to finish: the newest draft or redo in the project folder (<project>_final left out)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"project": ("STRING", {"default": "", "tooltip": "The Showrunner project name."})},
            "optional": {"draft": ("STRING", {"forceInput": True, "tooltip": "LC H3 Make's video: Make runs first, so a "
                                              "new draft is in the folder before this looks."})},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("path",)
    OUTPUT_TOOLTIPS = ("The newest movie: the draft, or your latest redo when it is newer.",)
    FUNCTION = "pick"
    CATEGORY = "LC AV/H3 Long Video"
    DESCRIPTION = ("Picks the movie to finish from the project folder: Make's draft, or a redo from SR Redo when that is "
                   "newer. A finished movie (<project>_final) is never picked.")

    @classmethod
    def IS_CHANGED(cls, **_):
        return time.time()

    def pick(self, project, draft=None):
        from .lc_load_video import project_movie

        p = project_movie(project) or str(draft or "")
        if not p:
            raise ValueError(f"LC H3 Project Movie: the project '{project}' has no movie yet.")
        return (p,)


NEW = "➕ new project"
NONE = "📂 No project"
NO_FOLDER = "_No project"  # the _ keeps it out of the project list


def list_projects() -> list:
    """The project folders in output/LC_H3, newest first (the Story board's Load list)."""
    import folder_paths

    root = os.path.join(folder_paths.get_output_directory(), "LC_H3")
    try:
        names = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and not d.startswith("_")]
        return sorted(names, key=lambda d: -os.path.getmtime(os.path.join(root, d)))
    except OSError:
        return []


class LCH3Project:
    """Picks the Showrunner project: an existing one from the list, or a new one by name. A typo can't start a stray
    folder: a picked project must exist, and only ➕ new project makes one."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "project": ([NONE, NEW] + list_projects(), {"tooltip": "Your Showrunner projects, newest first. Pick one so "
                                                     "everything saves into its folder. ➕ new project starts one with the name below. "
                                                     "📂 No project: the workflow works on its own and saves to output/LC_H3/_No project."}),
                "new_name": ("STRING", {"default": "", "tooltip": "Only with ➕ new project: the new project's name. "
                                        "A name that's already a project just opens it."}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("project",)
    OUTPUT_TOOLTIPS = ("The project name, for every 📁 project input (RefMod Maker, Load Video, Project Path ...).",)
    FUNCTION = "pick"
    CATEGORY = "LC AV/H3 Long Video"
    DESCRIPTION = ("Picks the project the whole workflow saves into: one from the list, or ➕ new project. "
                   "Lists output/LC_H3, newest first.")

    @classmethod
    def VALIDATE_INPUTS(cls, project, new_name):
        return True  # the list moves as projects are made; pick() checks the folder itself

    def pick(self, project, new_name):
        from .lc_h3_segment import project_dir

        if project == NONE:
            return ("",)
        if project == NEW:
            name = str(new_name or "").strip()
            if not name:
                raise ValueError("LC H3 Project: type a name for the new project, or pick one from the list.")
            os.makedirs(project_dir(name), exist_ok=True)
            return (name,)
        if not os.path.isdir(project_dir(project)):
            raise ValueError(f"LC H3 Project: there is no project '{project}' any more. Pick one from the list, "
                             "or ➕ new project.")
        return (project,)


try:  # the node's face shows the list live, from the graph as it is now, without running anything
    from aiohttp import web
    from server import PromptServer

    @PromptServer.instance.routes.post("/lc_h3/project_settings/preview")
    async def _settings_preview(request):
        try:
            body = await request.json()
            return web.json_response({"text": face_text(body.get("prompt") or {}, body.get("project"), body.get("workflow"),
                                                        body.get("save"))})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)
except Exception as e:  # outside ComfyUI
    print(f"[LC AV] project settings preview route not registered: {e}")


NODE_CLASS_MAPPINGS = {"LCH3Project": LCH3Project, "LCH3ProjectSettings": LCH3ProjectSettings, "LCH3ProjectPath": LCH3ProjectPath,
                       "LCH3ProjectMovie": LCH3ProjectMovie}
NODE_DISPLAY_NAME_MAPPINGS = {"LCH3Project": "LC H3 Project 📁", "LCH3ProjectSettings": "LC H3 Project Settings 📁", "LCH3ProjectPath": "LC H3 Project Path 📁",
                              "LCH3ProjectMovie": "LC H3 Project Movie 📁"}
