"""
LC H3 project export / import (no node)
---------------------------------------
📦 Export and 📥 Import on LC H3 Project 📁 (and the old LC H3 Story): a whole movie project as one zip, to carry it to
another computer.

A project folder (output/LC_H3/<project>/) only points at most of its pictures: the cast, outfit, place, prop and
start-frame pictures live in ComfyUI's input folder (input/lc_h3_refs/...). Export packs the folder plus every
picture, video and sound its files point at; Import puts them back on the other machine and rewrites the paths to
that machine's folders.

  GET  /lc_h3/story/export?project=NAME&renders=0|1   -> <project>.zip (renders = takes/ and the finished movie)
  POST /lc_h3/story/export_prepare  {project, renders}      -> {file, project, mb, files}, then
  GET  /lc_h3/story/export_file?file=                        -> the zip, straight to the browser's downloads (any size)
  POST /lc_h3/story/import  multipart: file, name?, overwrite?, convert?  -> {project, pictures, renamed, missing}
                                                                 409 {exists, suggest} when the name is taken

🎴 RefMods on the cast cards travel too (small files). Shot LoRAs don't: they are named in the manifest, and Import
says which ones this computer doesn't have.

Zip layout: lc_export.json (manifest), <project>/<the folder as it is>, input/<rel path>, output/<rel path>,
refmods/<rel path>. Older exports have project/ instead of the project's name (manifest without "root"). A project
folder someone zipped by hand (no manifest) is read too: the folder with the story in it is the project.
"""

from __future__ import annotations

import asyncio
import datetime
import filecmp
import json
import os
import re
import shutil
import tempfile
import time
import zipfile

import folder_paths


def _root() -> str:
    return os.path.join(folder_paths.get_output_directory(), "LC_H3")


def _name(project: str) -> str:
    """A project name as its folder name (the same rule as project_dir), "" for no usable name."""
    safe = re.sub(r"[^A-Za-z0-9 _.-]", "_", (project or "").strip())
    return safe if safe.strip(" .") else ""


def _folder(project: str, any_file: bool = True) -> str | None:
    """The project's folder when it holds a story, a plan or a project file."""
    name = _name(project)
    path = os.path.join(_root(), name)
    if not name:
        return None
    files = ("story.json", "plan.json", "project.json", os.path.join("assets", "assets.json"))
    return path if any(os.path.isfile(os.path.join(path, f)) for f in files) else None


FORMAT = "lc_h3_project"
MEDIA = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".mp4", ".webm", ".mov", ".mkv", ".wav", ".mp3", ".flac",
         ".ogg", ".m4a", ".safetensors", ".npy", ".pt", ".latent")
STORED = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".webm", ".mov", ".mkv", ".mp3", ".ogg", ".m4a", ".flac")
_EXPORTS = os.path.join(tempfile.gettempdir(), "lc_h3_exports")


class NameTaken(Exception):
    def __init__(self, name: str, suggest: str):
        super().__init__(f"A project called '{name}' already exists.")
        self.name, self.suggest = name, suggest


def _dirs() -> dict:
    return {"input": os.path.realpath(folder_paths.get_input_directory()),
            "output": os.path.realpath(folder_paths.get_output_directory())}


def _inside(path: str, base: str) -> bool:
    try:
        return os.path.commonpath([os.path.realpath(path), base]) == base
    except ValueError:  # another drive
        return False


def _rel(path: str, base: str) -> str:
    return os.path.relpath(os.path.realpath(path), base).replace("\\", "/")


STORY_FILES = ("story.json", "plan.json", "project.json")
TOPS = ("project", "input", "output", "refmods")


def _renders(rel: str) -> bool:
    """takes/ (every render, latent and snapshot) and the finished movie at the top of the folder."""
    first = rel.split("/", 1)[0]
    return first == "takes" or ("/" not in rel and rel.lower().endswith((".mp4", ".webm", ".mov", ".mkv")))


def _json_files(folder: str, renders: bool) -> list:
    out = []
    for root, dirs, files in os.walk(folder):
        for f in files:
            p = os.path.join(root, f)
            rel = _rel(p, os.path.realpath(folder))
            if f.lower().endswith(".json") and rel != "files.json" and (renders or not _renders(rel)):
                out.append(p)
    return out


def _refs(data, dirs: dict, found: dict) -> None:
    """Every file a project's JSON points at, as found[(base, rel)] = absolute path. Three shapes: a picture slot
    {filename, subfolder, type}, a card's input-relative "file", and any absolute path inside input / output."""
    if isinstance(data, dict):
        fn = data.get("filename")
        if isinstance(fn, str) and fn and not os.path.isabs(fn):
            base = "output" if data.get("type") == "output" else "input"
            sub = str(data.get("subfolder") or "").strip("/\\")
            p = os.path.join(dirs[base], sub, fn)
            if os.path.isfile(p) and _inside(p, dirs[base]):
                found[(base, _rel(p, dirs[base]))] = p
        for v in data.values():
            _refs(v, dirs, found)
    elif isinstance(data, list):
        for v in data:
            _refs(v, dirs, found)
    elif isinstance(data, str) and data.lower().endswith(MEDIA) and len(data) < 1024:
        cands = [data] if os.path.isabs(data) else [os.path.join(dirs["input"], data), os.path.join(dirs["output"], data)]
        for p in cands:
            if os.path.isfile(p):
                for base in ("input", "output"):
                    if _inside(p, dirs[base]):
                        found[(base, _rel(p, dirs[base]))] = p
                        break
                break


def _models(data, refmods: set, loras: set) -> None:
    """The RefMods ("refmod" on a cast card) and LoRAs ("loras": [{"lora"}] on a shot) a project's JSON names."""
    if isinstance(data, dict):
        for rm in (data.get("refmod"), data.get("outfit_refmod")):
            if isinstance(rm, str) and rm.strip():
                refmods.add(rm.strip())
        for x in data.get("loras") if isinstance(data.get("loras"), list) else []:
            if isinstance(x, dict) and str(x.get("lora") or "").strip():
                loras.add(str(x["lora"]).strip())
        for v in data.values():
            _models(v, refmods, loras)
    elif isinstance(data, list):
        for v in data:
            _models(v, refmods, loras)


def _refmod_dir() -> str:
    from .lc_h3_refmod import FOLDER

    return os.path.realpath(folder_paths.get_folder_paths(FOLDER)[0])


def _has_lora(name: str) -> bool:
    for n in (name, name.replace("\\", "/"), name.replace("/", "\\")):
        try:
            if folder_paths.get_full_path("loras", n):
                return True
        except Exception:
            pass
    return False


def export_zip(project: str, renders: bool = False) -> tuple[str, str]:
    """(zip path, download name)."""
    folder = _folder(project, any_file=True)
    if not folder:
        raise ValueError(f"No project called '{project}'.")
    name = os.path.basename(folder)
    rfolder = os.path.realpath(folder)
    dirs = _dirs()
    found: dict = {}
    refmods, loras = set(), set()
    for jf in _json_files(folder, renders):
        try:
            with open(jf, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue
        _refs(data, dirs, found)
        if os.path.basename(jf) == "story.json" and os.path.dirname(os.path.realpath(jf)) == rfolder:  # the cast in use now
            _models(data, refmods, loras)
    from .lc_h3_refmod import refmod_path

    rm_files = {n.replace("\\", "/"): refmod_path(n) for n in refmods}
    rm_files = {n: p for n, p in rm_files.items() if not (p and _inside(p, rfolder))}  # the project's own go with its folder
    # a file inside the project folder travels with the folder itself
    extra = {k: v for k, v in found.items() if not _inside(v, rfolder)}
    os.makedirs(_EXPORTS, exist_ok=True)
    for old in os.listdir(_EXPORTS):  # one export at a time is plenty: clear the last one
        try:
            os.remove(os.path.join(_EXPORTS, old))
        except OSError:
            pass
    out = os.path.join(_EXPORTS, f"{name}.zip")
    root = name if name.lower() not in TOPS else "project"  # the zip opens as the project's own folder tree
    files, times = 0, {}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        for at, _dirs_, fs in os.walk(folder):
            for f in fs:
                p = os.path.join(at, f)
                rel = _rel(p, rfolder)
                if (not renders and _renders(rel)) or f.endswith(".tmp"):
                    continue
                times[rel] = os.path.getmtime(p)  # a zip's own dates are 2 s steps in local time: too rough for "changed since made"
                z.write(p, f"{root}/{rel}", compress_type=zipfile.ZIP_STORED if f.lower().endswith(STORED) else None)
                files += 1
        for (base, rel), p in sorted(extra.items()):
            z.write(p, f"{base}/{rel}", compress_type=zipfile.ZIP_STORED if p.lower().endswith(STORED) else None)
        for n, p in sorted(rm_files.items()):
            if p and _safe_member("refmods/" + n):
                z.write(p, "refmods/" + n, compress_type=zipfile.ZIP_STORED)
        z.writestr("lc_export.json", json.dumps({
            "format": FORMAT, "version": 2, "project": name, "root": root, "renders": bool(renders),
            "made": datetime.datetime.now().isoformat(timespec="seconds"),
            "input_dir": dirs["input"], "output_dir": dirs["output"],
            "times": times, "project_files": files, "pictures": sorted(f"{b}/{r}" for b, r in extra),
            "refmods": sorted(rm_files), "loras": sorted(loras)}, indent=1, ensure_ascii=False))
    lost = [n for n, p in rm_files.items() if not p]
    print(f"[LC AV] exported {name}: {files} project files + {len(extra)} pictures + {len(rm_files) - len(lost)} RefMods -> {out}"
          + (f". ⚠️ RefMods not found here, so not in the zip: {', '.join(lost)}" if lost else "")
          + (f". LoRAs to copy yourself: {', '.join(sorted(loras))}" if loras else ""))
    return out, f"{name}.zip"


def _free_name(name: str) -> str:
    k = 2
    while os.path.exists(os.path.join(_root(), f"{name} {k}")):
        k += 1
    return f"{name} {k}"


def _safe_member(m: str, root: str = "project") -> str | None:
    """A zip entry as a clean relative path under one of the tops, or None (absolute, .., drive, odd top). root = what the
    zip calls the project's folder; it comes back as project/."""
    m = m.replace("\\", "/")
    if m.startswith("/") or ":" in m or any(p in ("..", "") for p in m.rstrip("/").split("/")):
        return None
    if root != "project" and m.startswith(root + "/"):
        return "project/" + m[len(root) + 1:]
    return m if m == "lc_export.json" or m.split("/", 1)[0] in TOPS else None


def _by_hand(z, filename: str) -> tuple[dict, list]:
    """A project folder zipped by hand: (a manifest for it, its members). The topmost folder with a story or a plan in it
    is the project; whatever else is in the zip stays out."""
    names = {i.filename.replace("\\", "/"): i for i in z.infolist() if not i.is_dir()}
    tops = {n.rsplit("/", 1)[0] if "/" in n else "" for n in names if n.rsplit("/", 1)[-1] in STORY_FILES}
    if not tops:
        raise ValueError("There is no Showrunner project in this zip (no story.json, plan.json or project.json).")
    depth = min(t.count("/") + bool(t) for t in tops)
    tops = sorted(t for t in tops if t.count("/") + bool(t) == depth)
    if len(tops) > 1:
        raise ValueError(f"This zip has {len(tops)} projects in it ({', '.join(t.rsplit('/', 1)[-1] for t in tops[:4])}). Zip one at a time.")
    top = tops[0]
    members = []
    for n, info in names.items():
        if top and not n.startswith(top + "/"):
            continue
        m = _safe_member("project/" + (n[len(top) + 1:] if top else n))
        if not m:
            raise ValueError(f"Unsafe path in the zip: {info.filename}")
        members.append((m, info))
    strings, was = [], ""

    def walk(x):
        for v in x.values() if isinstance(x, dict) else x if isinstance(x, list) else ():
            walk(v)
        if isinstance(x, str) and len(x) < 1024:
            strings.append(x.replace("\\", "/"))

    for m, info in members:
        if m.endswith(".json") and info.file_size < 32 * 1024 * 1024:
            try:
                data = json.loads(z.read(info).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                continue
            if m in tuple("project/" + f for f in STORY_FILES) and isinstance(data, dict):
                was = was or str(data.get("project") or "")
            walk(data)

    def base(pattern):  # where the other computer had its output / input folder
        hits = [h.group(1) for h in (re.match(pattern, s) for s in strings) if h]
        return max(set(hits), key=hits.count) if hits else ""

    return ({"format": FORMAT, "project": _name(top.rsplit("/", 1)[-1] or was or os.path.splitext(os.path.basename(filename))[0]),
             "was": was, "output_dir": base(r"((?:[A-Za-z]:|/).*?)/LC_H3/"), "input_dir": base(r"((?:[A-Za-z]:|/).*?/input)/"),
             "renders": any(m.startswith("project/takes/") for m, _ in members)}, members)


def _lost_pictures(folder: str, dirs: dict) -> list:
    """The pictures and sounds the story points at that aren't on this computer."""
    out = []

    def walk(x):
        if isinstance(x, dict):
            fn = x.get("filename")
            if isinstance(fn, str) and fn and x.get("type", "input") in ("input", "output"):
                base = x.get("type") or "input"
                rel = "/".join(p for p in (str(x.get("subfolder") or "").strip("/\\").replace("\\", "/"), fn) if p)
                if not os.path.isfile(os.path.join(dirs[base], *rel.split("/"))):
                    out.append(f"{base}/{rel}")
        for v in x.values() if isinstance(x, dict) else x if isinstance(x, list) else ():
            walk(v)

    for f in ("story.json", "project.json"):
        try:
            with open(os.path.join(folder, f), encoding="utf-8") as h:
                walk(json.load(h))
            break
        except (OSError, ValueError):
            continue
    return list(dict.fromkeys(out))


def _fix_paths(data, rename: dict, old_dirs: dict, dirs: dict):
    """Rewrite one JSON value for this machine: renamed pictures and the old machine's input / output folders."""
    if isinstance(data, dict):
        fn, sub = data.get("filename"), str(data.get("subfolder") or "").strip("/\\").replace("\\", "/")
        if isinstance(fn, str) and fn:
            base = "output" if data.get("type") == "output" else "input"
            key = f"{base}/{sub}/{fn}" if sub else f"{base}/{fn}"
            if key in rename:
                data["filename"] = rename[key].rsplit("/", 1)[-1]
        return {k: _fix_paths(v, rename, old_dirs, dirs) for k, v in data.items()}
    if isinstance(data, list):
        return [_fix_paths(v, rename, old_dirs, dirs) for v in data]
    if isinstance(data, str) and data.lower().endswith(MEDIA):
        s = data.replace("\\", "/")
        for base in ("input", "output"):
            old = (old_dirs.get(base) or "").replace("\\", "/").rstrip("/")
            if old and s.lower().startswith(old.lower() + "/"):
                rel = s[len(old) + 1:]
                rel = rename.get(f"{base}/{rel}", f"{base}/{rel}").split("/", 1)[1]
                return os.path.join(dirs[base], *rel.split("/"))
        if not os.path.isabs(data) and f"input/{s}" in rename:  # a card's input-relative file
            return rename[f"input/{s}"].split("/", 1)[1]
    return data


def _put_refmod(z, info, rel: str) -> str:
    """A RefMod out of the zip into models/refmods. Returns the name it has here: the same file already on this computer
    is used where it is, and a different one by that name stays (this one gets "_imported")."""
    from .lc_h3_refmod import refmod_path

    base = _refmod_dir()
    dst = os.path.join(base, *rel.split("/"))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".lcimport"
    try:
        with z.open(info) as src, open(tmp, "wb") as out:
            shutil.copyfileobj(src, out, 1 << 20)
        have = refmod_path(rel)
        if have and filecmp.cmp(tmp, have, shallow=False):
            return rel
        stem, ext = os.path.splitext(dst)
        new, k = dst, 2
        while have and os.path.exists(new) and not filecmp.cmp(tmp, new, shallow=False):
            new, k = (f"{stem}_imported{ext}" if new == dst else f"{stem}_imported{k}{ext}"), k + (new != dst)
        if have and new == dst:  # the name is taken by a copy in another folder: don't hide that one
            new = f"{stem}_imported{ext}"
        os.replace(tmp, new)
        return _rel(new, base)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _fix_refmods(data, rename: dict):
    if isinstance(data, dict):
        return {k: (rename.get(v.replace("\\", "/"), v) if k in ("refmod", "outfit_refmod") and isinstance(v, str) else _fix_refmods(v, rename)) for k, v in data.items()}
    if isinstance(data, list):
        return [_fix_refmods(v, rename) for v in data]
    return data


def _fix_sig(sig: str, rename: dict, rm_rename: dict, old_dirs: dict, dirs: dict) -> str:
    """A shot's signature ("Anika:pics/a.png:voice.wav|...") for this machine: the same file names the cards now have, or
    every shot would come up as changed since made."""
    for base in ("output", "input"):
        old = (old_dirs.get(base) or "").rstrip("/\\")
        if old:
            for o in {old + "\\", old + "/", old.replace("\\", "/") + "/"}:
                sig = sig.replace(o, dirs[base] + os.sep)
    for a, b in sorted(rename.items(), key=lambda x: -len(x[0])):
        sig = sig.replace(a.split("/", 1)[1], b.split("/", 1)[1])
    for a, b in sorted(rm_rename.items(), key=lambda x: -len(x[0])):
        sig = sig.replace(f":refmod:{a}", f":refmod:{b}").replace(":refmod:" + a.replace("/", "\\"), f":refmod:{b}")
    return sig


def _fix_sigs(data, *how):
    if isinstance(data, dict):
        return {k: (_fix_sig(v, *how) if k == "sig" and isinstance(v, str) else _fix_sigs(v, *how)) for k, v in data.items()}
    return [_fix_sigs(v, *how) for v in data] if isinstance(data, list) else data


def _restore_times(folder: str, members: list, times) -> None:
    """The dates the files had on the computer they came from. "Made", "changed since made" and "join broken" all compare
    them; with today's date on everything, an edited shot looked freshly made and good joins looked broken."""
    times = times if isinstance(times, dict) else {}
    for m, info in members:
        if not m.startswith("project/"):
            continue
        rel = m.split("/", 1)[1]
        p = os.path.join(folder, *rel.split("/"))
        try:
            t = float(times.get(rel) or time.mktime(info.date_time + (0, 0, -1)))
            os.utime(p, (t, t))
        except (OSError, ValueError, TypeError, OverflowError):
            continue
    if times:
        return
    # a zip from an older version: its dates are rounded, and in the other computer's time zone. A rolling take records
    # the exact date of the ending it started from: the same moment, give or take both, means the same ending
    for jf in _json_files(folder, True):
        m = re.fullmatch(r"seg_(\d{3})\.json", os.path.basename(jf))
        if not m:
            continue
        tail = os.path.join(os.path.dirname(jf), f"seg_{int(m.group(1)) - 1:03d}_tail.mp4")
        try:
            with open(jf, encoding="utf-8") as f:
                from_t = float(json.load(f).get("from_tail_mtime") or 0)
            gap = from_t - os.path.getmtime(tail)
            if from_t and abs(gap) <= 15 * 3600 and abs(gap - round(gap / 900) * 900) <= 2.5:
                os.utime(tail, (from_t, from_t))
        except (OSError, ValueError, TypeError, AttributeError):
            continue


def _own_files(folder: str, was: str, old_dirs: dict, dirs: dict) -> None:
    """The project's own copies: its story points at this folder, and they stop following files of the other computer."""
    from .lc_h3_project_files import _write, heal, ledger

    files = {k: {a: b for a, b in v.items() if a != "from"} for k, v in ledger(folder).items()}
    for e in files.values():
        e["origin"] = _fix_sig(str(e.get("origin") or ""), {}, {}, old_dirs, dirs)
    if files:
        _write(folder, files)
    path = os.path.join(folder, "story.json")
    try:
        with open(path, encoding="utf-8") as f:
            story = json.load(f)
    except (OSError, ValueError):
        return
    if heal(story, folder, was):
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(story, f, indent=1, ensure_ascii=False)
        os.replace(path + ".tmp", path)


def import_zip(path: str, name: str = "", overwrite: bool = False, filename: str = "") -> dict:
    dirs = _dirs()
    with zipfile.ZipFile(path) as z:
        try:
            man = json.loads(z.read("lc_export.json").decode("utf-8"))
        except KeyError:
            man = None
        by_hand = man is None
        if by_hand:
            man, members = _by_hand(z, filename)
        else:
            if man.get("format") != FORMAT:
                raise ValueError("This zip isn't a Showrunner project.")
            members = []
            for info in z.infolist():
                if info.is_dir():
                    continue
                m = _safe_member(info.filename, str(man.get("root") or "project"))
                if not m:
                    raise ValueError(f"Unsafe path in the zip: {info.filename}")
                members.append((m, info))
        need = sum(i.file_size for _, i in members)
        free = shutil.disk_usage(_root() if os.path.isdir(_root()) else dirs["output"]).free
        if need > free - 512 * 1024 * 1024:
            raise ValueError(f"Not enough disk space: the project needs {need / 2**30:.1f} GB.")
        target = _name(name or man.get("project") or "")
        if not target or len(target) > 80:
            raise ValueError("The project needs a short folder name.")
        folder = os.path.join(_root(), target)
        real_folder = os.path.realpath(folder)
        for m, _ in members:  # every destination checked before anything is written: one bad member refuses the zip
            top, rel = m.split("/", 1) if "/" in m else (m, "")
            if top == "project":
                ok = _inside(os.path.join(folder, *rel.split("/")), real_folder)
            elif top in ("input", "output"):
                ok = _inside(os.path.join(dirs[top], *rel.split("/")), dirs[top])
            elif top == "refmods":  # model files only, into models/refmods only
                ok = rel.lower().endswith(".safetensors") and _inside(os.path.join(_refmod_dir(), *rel.split("/")), _refmod_dir())
            else:
                ok = True  # lc_export.json: read only, never written
            if not ok:
                raise ValueError(f"Unsafe path in the zip: {m}")
        if os.path.exists(folder):
            if not overwrite:
                raise NameTaken(target, _free_name(target))
            keep = os.path.join(_root(), "_replaced", f"{target} {datetime.datetime.now():%Y-%m-%d %H%M%S}")
            os.makedirs(os.path.dirname(keep), exist_ok=True)
            shutil.move(folder, keep)  # never deleted: an overwrite parks the old folder in output/LC_H3/_replaced/
        os.makedirs(folder, exist_ok=True)
        rename, pictures, same = {}, 0, 0
        rm_rename: dict = {}
        for m, info in members:
            top, rel = m.split("/", 1) if "/" in m else (m, "")
            if top == "project":
                dst = os.path.join(folder, *rel.split("/"))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with z.open(info) as src, open(dst, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
            elif top == "refmods":
                got = _put_refmod(z, info, rel)
                if got != rel:
                    rm_rename[rel] = got
            elif top in ("input", "output"):
                dst = os.path.join(dirs[top], *rel.split("/"))
                if not _inside(dst, dirs[top]):
                    continue
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                tmp = dst + ".lcimport"
                with z.open(info) as src, open(tmp, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
                if os.path.exists(dst):
                    if filecmp.cmp(tmp, dst, shallow=False):  # already here, the same bytes
                        os.remove(tmp)
                        same += 1
                        continue
                    stem, ext = os.path.splitext(dst)  # a different picture by that name stays: this one gets a new name
                    k, new = 2, f"{stem}_imported{ext}"
                    while os.path.exists(new) and not filecmp.cmp(tmp, new, shallow=False):
                        new, k = f"{stem}_imported{k}{ext}", k + 1
                    if os.path.exists(new):  # imported before: the same bytes are already there under that name
                        os.remove(tmp)
                        same += 1
                    else:
                        os.replace(tmp, new)
                        pictures += 1
                    rename[m] = f"{top}/{_rel(new, dirs[top])}"
                    continue
                else:
                    os.replace(tmp, dst)
                pictures += 1
    old_dirs = {"input": man.get("input_dir", ""), "output": man.get("output_dir", "")}
    for jf in _json_files(folder, True):
        try:
            with open(jf, encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue
        data = _fix_refmods(_fix_paths(data, rename, old_dirs, dirs), rm_rename)
        data = _fix_sigs(data, rename, rm_rename, old_dirs, dirs)
        rel = _rel(jf, os.path.realpath(folder))
        if isinstance(data, dict) and rel in ("project.json", "story.json", "plan.json", "assets/assets.json") \
                and "project" in data:
            data["project"] = target  # the folder's own name (a copied project kept the old one)
        with open(jf + ".tmp", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
        os.replace(jf + ".tmp", jf)
    _own_files(folder, str(man.get("was") or man.get("project") or ""), old_dirs, dirs)
    _restore_times(folder, members, man.get("times"))  # last: the rewrites above date the json files today
    missing = []
    for p in man.get("pictures", []):
        base = p.split("/", 1)[0]
        r = rename.get(p, p).split("/", 1)[1]
        if not os.path.isfile(os.path.join(dirs[base], *r.split("/"))):
            missing.append(p)
    if by_hand:
        missing = _lost_pictures(folder, dirs)
    from .lc_h3_refmod import refmod_path

    # what this computer still lacks: the RefMods and LoRAs the story names
    refmods, loras = set(), set()
    try:
        with open(os.path.join(folder, "story.json"), encoding="utf-8") as f:
            _models(json.load(f), refmods, loras)
    except Exception:
        pass
    lacking = [f"RefMod {n}" for n in sorted(refmods) if not refmod_path(n)] + [f"LoRA {n}" for n in sorted(loras) if not _has_lora(n)]
    print(f"[LC AV] imported {target}: {pictures} new pictures, {same} already here, {len(rename)} renamed"
          + (f". ⚠️ Not on this computer: {', '.join(lacking)}" if lacking else ""))
    return {"project": target, "pictures": pictures, "already_here": same,
            "renamed": [f"{a} -> {b}" for a, b in rename.items()], "missing": missing, "models_missing": lacking,
            "from": man.get("project"), "renders": man.get("renders", False)}


try:
    from aiohttp import web
    from server import PromptServer

    @PromptServer.instance.routes.get("/lc_h3/story/export")
    async def _export_route(request):
        try:
            renders = request.query.get("renders", "0") in ("1", "true", "yes")
            path, fname = await asyncio.to_thread(export_zip, request.query.get("project", ""), renders)
        except Exception as exc:
            print(f"[LC AV] movie/export: {exc}")
            return web.json_response({"error": str(exc)}, status=400)
        quoted = fname.encode("ascii", "replace").decode().replace('"', "_")
        return web.FileResponse(path, headers={"Content-Disposition": f'attachment; filename="{quoted}"',
                                               "Cache-Control": "no-store"})

    @PromptServer.instance.routes.post("/lc_h3/story/export_prepare")
    async def _export_prepare_route(request):
        try:
            body = await request.json()
            path, fname = await asyncio.to_thread(export_zip, str(body.get("project") or ""), bool(body.get("renders", True)))
            with zipfile.ZipFile(path) as z:
                n = len(z.namelist()) - 1
            return web.json_response({"file": fname, "mb": round(os.path.getsize(path) / 2 ** 20, 1), "files": n})
        except Exception as exc:
            print(f"[LC AV] movie/export: {exc}")
            return web.json_response({"error": str(exc)}, status=400)

    @PromptServer.instance.routes.get("/lc_h3/story/export_file")
    async def _export_file_route(request):
        name = os.path.basename(request.query.get("file", ""))
        path = os.path.join(_EXPORTS, name)
        if not name.endswith(".zip") or not os.path.isfile(path):
            return web.json_response({"error": "That export is gone. Export it again."}, status=404)
        return web.FileResponse(path, headers={"Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store"})

    @PromptServer.instance.routes.post("/lc_h3/story/import")
    async def _import_route(request):
        tmp = None
        try:
            fields = {}
            reader = await request.multipart()  # streamed to disk: a project with its renders can be gigabytes
            while True:
                part = await reader.next()
                if part is None:
                    break
                if part.name == "file":
                    fields["filename"] = part.filename or ""
                    os.makedirs(_EXPORTS, exist_ok=True)
                    fd, tmp = tempfile.mkstemp(suffix=".zip", dir=_EXPORTS)
                    with os.fdopen(fd, "wb") as out:
                        while True:
                            chunk = await part.read_chunk(1 << 20)
                            if not chunk:
                                break
                            out.write(chunk)
                else:
                    fields[part.name] = (await part.text()).strip()
            if not tmp:
                return web.json_response({"error": "No file was sent."}, status=400)
            if not zipfile.is_zipfile(tmp):
                return web.json_response({"error": "That file isn't a zip."}, status=400)
            res = await asyncio.to_thread(import_zip, tmp, fields.get("name", ""),
                                          fields.get("overwrite", "") in ("1", "true", "yes"), fields.get("filename", ""))
            if fields.get("convert", "") in ("1", "true", "yes"):  # the Suite: a project from an older version gets its own copy of every file
                from .lc_h3_story import convert_project

                c = await asyncio.to_thread(convert_project, res["project"])
                res.update(converted=bool(c.get("converted")), copied=int(c.get("copied") or 0))
            return web.json_response(res)
        except NameTaken as exc:
            return web.json_response({"error": str(exc), "exists": exc.name, "suggest": exc.suggest}, status=409)
        except Exception as exc:
            print(f"[LC AV] movie/import: {exc}")
            return web.json_response({"error": str(exc)}, status=400)
        finally:
            if tmp and os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
except Exception as e:  # running outside ComfyUI (tests)
    print(f"[LC AV] project export / import routes not registered: {e}")
