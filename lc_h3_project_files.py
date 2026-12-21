"""
LC H3 project files (no node): a project is its own island.
----------------------------------------------------------
Everything a story uses is copied into its folder when it is saved, and the story reads the copies:

  output/LC_H3/<project>/
    cast/<Name>/        headshot.png  outfit.png  voice.wav  <RefMod>.safetensors
    outfits/ props/     <card name>.png
    places/<Name>/      room.png  360.png  angle.png
    shots/              start and end frames, recorded lines
    files.json          where every copy came from, and what that file looked like then

A file in the Library, models/refmods or the input folder can then be deleted or overwritten and the movie stays as it is.
The board says so, and you decide: keep the project's copy, or use the new file. Nothing is swapped or made again by itself.

  GET  /lc_h3/story/files?project=                -> {"items": [{state: changed | lost, ...}]}
  POST /lc_h3/story/file_use {project, rel, use}  -> {"files": the slots to change}; use: mine | new | back
"""
from __future__ import annotations

import contextvars
import filecmp
import hashlib
import json
import os
import re
import shutil
import threading

import folder_paths

TOP = "LC_H3"
LEDGER = "files.json"
NAMES = {"picture": "headshot", "outfit_picture": "outfit", "voice": "voice", "panorama": "360", "anchors": "angle",
         "room_views": "room_angle"}
_LOCK = threading.RLock()
_CACHE: dict = {}
_AS_NEW: contextvars.ContextVar = contextvars.ContextVar("lc_h3_as_new", default="")  # what if this file were a new one?


# ------------------------------------------------------------------ the ledger
def ledger(folder: str) -> dict:
    """{"cast/Anika/headshot.png": {from, origin, size, mtime, sha}}"""
    path = os.path.join(folder, LEDGER)
    try:
        t = os.stat(path).st_mtime_ns
    except OSError:
        return {}
    hit = _CACHE.get(path)
    if not hit or hit[0] != t:
        try:
            with open(path, encoding="utf-8") as f:
                files = json.load(f).get("files")
        except (OSError, ValueError, AttributeError):
            files = None
        hit = _CACHE[path] = (t, files if isinstance(files, dict) else {})
    return hit[1]


def _write(folder: str, files: dict) -> None:
    path = os.path.join(folder, LEDGER)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"version": 1, "files": files}, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)
    _CACHE.pop(path, None)


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ names and places
def _safe(name, fallback="unnamed") -> str:
    s = re.sub(r'[<>:"/\\|?*%#\x00-\x1f]', " ", str(name or ""))
    s = re.sub(r"\s+", " ", s).strip(" .")[:60].strip(" .")
    if re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?", s):
        s = "_" + s
    return s or fallback


def _is_slot(v) -> bool:
    return isinstance(v, dict) and bool(v.get("filename"))


def _rel_in(folder: str, path: str) -> str:
    """path as a path inside the project folder, or ""."""
    try:
        base, p = os.path.realpath(folder), os.path.realpath(path)
        return os.path.relpath(p, base).replace("\\", "/") if path and os.path.commonpath([base, p]) == base else ""
    except ValueError:  # another drive
        return ""


def _prefix(folder: str) -> str:
    return f"{TOP}/{os.path.basename(folder)}/"


def _slot(folder: str, rel: str) -> dict:
    d, _, name = (_prefix(folder) + rel).rpartition("/")
    return {"type": "output", "subfolder": d, "filename": name}


def _key(slot: dict) -> dict:
    return {"type": slot.get("type") or "input", "subfolder": str(slot.get("subfolder") or ""), "filename": str(slot.get("filename") or "")}


def _source(entry: dict) -> str:
    """The file a copy came from, as it is now ("" when it is gone)."""
    kind, _, rel = str((entry or {}).get("from") or "").partition(":")
    if kind == "refmod":
        from .lc_h3_refmod import refmod_path

        return refmod_path(rel)
    if kind not in ("input", "output") or not rel:
        return ""
    from .lc_h3_refs import inside_comfy

    base = folder_paths.get_output_directory() if kind == "output" else folder_paths.get_input_directory()
    p = inside_comfy(os.path.join(base, *rel.split("/")))
    return p if p and os.path.isfile(p) else ""


def _cards(story: dict):
    """(section, card, folder in the project) for every card and shot."""
    for section in ("cast", "outfits", "places", "props", "shots"):
        for c in story.get(section) or []:
            if isinstance(c, dict):
                yield section, c, f"{section}/{_safe(c.get('name'))}" if section in ("cast", "places") else section


def _slots(section: str, card: dict):
    """(holder, key, slot, file name without its ending) for every file a card points at. holder[key] is the slot."""
    for k, v in list(card.items()):
        if k == "prev":  # the ↶ pictures: the ones used so far are in the folder already
            continue
        found = [(card, k, v)] if _is_slot(v) else [(v, n, x) for n, x in enumerate(v) if _is_slot(x)] if isinstance(v, list) else []
        for holder, at, x in found:
            if section == "shots":
                stem = os.path.splitext(os.path.basename(str(x["filename"])))[0]
            elif section in ("outfits", "props"):
                stem = card.get("name")
            else:
                stem = "room" if section == "places" and k == "picture" else NAMES.get(k, k)
            yield holder, at, x, _safe(stem)


def _rm_keys(section: str, card: dict, sub: str):
    """(key, folder in the project) for each RefMod a card can hold: a person's 🎴 RefMod next to the headshot, their
    outfit RefMods in cast/<Name>/outfits/ (an outfit card's too, by who wears it)."""
    if section == "cast":
        yield "refmod", sub
        yield "outfit_refmod", sub + "/outfits"
    elif section == "outfits":
        who = str(card.get("who") or "").strip()
        yield "refmod", f"cast/{_safe(who)}/outfits" if who and who != "*" else "outfits"  # * = anyone: the wardrobe


# ------------------------------------------------------------------ copying in
def _within(folder: str, path: str) -> bool:
    base = os.path.realpath(folder)
    try:
        return os.path.commonpath([os.path.realpath(path), base]) == base
    except ValueError:  # another drive
        return False


def _put(folder: str, sub: str, stem: str, src: str) -> str:
    """Copies src to <folder>/<sub>/<stem>.ext. Never over another file (a take may have been made from it): a different
    one gets the next number. The same bytes are used as they are."""
    ext = os.path.splitext(src)[1].lower()
    d = os.path.join(folder, *sub.split("/"))
    if not _within(folder, d) or os.path.dirname(os.path.realpath(os.path.join(d, stem + ext))) != os.path.realpath(d):
        raise ValueError(f"{sub}/{stem}{ext} isn't inside this project.")  # a ledger path stays inside the project
    os.makedirs(d, exist_ok=True)
    k = 1
    while True:
        name = f"{stem}{'' if k == 1 else f'_{k}'}{ext}"
        dest = os.path.join(d, name)
        if not os.path.exists(dest):
            tmp = dest + ".part"
            try:
                shutil.copy2(src, tmp)
                os.replace(tmp, dest)
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
            return f"{sub}/{name}"
        if os.path.getsize(dest) == os.path.getsize(src) and filecmp.cmp(src, dest, shallow=False):
            return f"{sub}/{name}"
        k += 1


def _entry(source: str, origin: str, src: str) -> dict:
    st = os.stat(src)
    return {"from": source, "origin": origin, "size": st.st_size, "mtime": st.st_mtime, "sha": _sha(src)}


def _bring(folder: str, files: dict, sub: str, stem: str, src: str, source: str, origin: str) -> str:
    """The project's copy of src, made now or made before. A source copied before keeps that copy, even when the file
    behind it was replaced since: only you swap it (file_use)."""
    for rel in reversed(list(files)):
        if files[rel].get("from") == source and rel.rpartition("/")[0] == sub and os.path.isfile(os.path.join(folder, *rel.split("/"))):
            return rel
    rel = _put(folder, sub, stem, src)
    if rel not in files:  # the same picture from two places: the first one is the one it follows
        files[rel] = _entry(source, origin, src)
    return rel


def _copy_previews(old: str, new: str) -> None:
    """The decoded angle pictures of a RefMod go along, so its card keeps its thumbnail and Make doesn't decode them again."""
    from .lc_h3_refmod import preview_rel

    base = folder_paths.get_input_directory()
    a, b = (os.path.dirname(os.path.join(base, *preview_rel(n, 0).split("/"))) for n in (old, new))
    if os.path.isdir(a) and not os.path.exists(b):
        try:
            shutil.copytree(a, b)
        except OSError:
            pass


def take_in(story: dict, folder: str) -> dict:
    """Copies every file the story uses into the project folder and points the story at the copies (in place). Returns
    what changed, for the open node: {"pics": [[old slot, new slot]], "refmods": [[old, new]]}."""
    from .lc_h3_refmod import refmod_path
    from .lc_h3_story import _pic_abs, _pic_file

    out = {"pics": [], "refmods": []}
    with _LOCK:
        files = dict(ledger(folder))
        before = len(files)
        for section, card, sub in _cards(story):
            for holder, at, slot, stem in _slots(section, card):
                src = _pic_abs(slot)
                if not src or not os.path.isfile(src) or _rel_in(folder, src):
                    continue  # gone (the card says so already), or the project's own
                old = _key(slot)
                source = f"{old['type']}:" + "/".join(x for x in (old["subfolder"].replace("\\", "/").strip("/"), old["filename"]) if x)
                new = _slot(folder, _bring(folder, files, sub, stem, src, source, _pic_file(slot)))
                holder[at] = {**slot, **new}
                out["pics"].append([old, new])
            for key, rsub in _rm_keys(section, card, sub):
                rm = str(card.get(key) or "").strip()
                src = refmod_path(rm) if rm else ""
                if src and not _rel_in(folder, src):
                    stem = _safe(os.path.splitext(os.path.basename(src))[0], "refmod")
                    new = _prefix(folder) + _bring(folder, files, rsub, stem, src, "refmod:" + rm.replace("\\", "/"), rm)
                    card[key] = new
                    out["refmods"].append([rm, new])
                    _copy_previews(rm, new)
        if len(files) != before:
            _write(folder, files)
    return out


def heal(story, folder: str, was: str = "") -> bool:
    """A project folder that was renamed, copied (Save as) or imported under another name: its story still points at the
    old folder's files. Points it at this folder's own. was = the old name, when it is known."""
    mine, files, hit = os.path.basename(folder), ledger(folder), False

    def own(path: str) -> str:
        m = re.match(rf"{TOP}/([^/]+)/(.+)$", path.replace("\\", "/"))
        if not m or m.group(1) == mine or not (m.group(1) == was or m.group(2) in files):
            return ""
        return m.group(2) if os.path.isfile(os.path.join(folder, *m.group(2).split("/"))) else ""

    def walk(x):
        nonlocal hit
        if isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, dict):
            if x.get("type") == "output" and _is_slot(x):
                rel = own(f"{str(x.get('subfolder') or '').strip('/')}/{x['filename']}")
                if rel:
                    x.update(_slot(folder, rel))
                    hit = True
            for key in ("refmod", "outfit_refmod"):
                rel = own(x[key]) if isinstance(x.get(key), str) else ""
                if rel:
                    x[key], hit = _prefix(folder) + rel, True
            for v in x.values():
                walk(v)

    walk(story)
    return hit


# ------------------------------------------------------------------ "changed since made"
def origin(folder: str, path: str) -> str:
    """A file as a shot's signature names it: a copy goes by the name it had before it was copied, so the takes an older
    project has already made stay made. A file you swapped for a newer one carries a #, so its shots show as changed."""
    if not path:
        return ""
    p = path
    if not os.path.isabs(p):
        base = folder_paths.get_output_directory() if p.replace("\\", "/").startswith(TOP + "/") else folder_paths.get_input_directory()
        p = os.path.join(base, p)
    rel = _rel_in(folder, p)
    if not rel:
        return path
    name = str(ledger(folder).get(rel, {}).get("origin") or f"project:{rel}")
    return name + "#new" if _AS_NEW.get() == rel else name


def _shots_using(story: dict, rel: str) -> list:
    """Shot numbers that would be made differently with another file there."""
    from .lc_h3_story import build_plan

    now = build_plan(story)[0]["shots"]
    token = _AS_NEW.set(rel)
    try:
        then = build_plan(story)[0]["shots"]
    finally:
        _AS_NEW.reset(token)
    return sorted({a.get("shot") for a, b in zip(now, then) if a.get("sig") != b.get("sig")})


# ------------------------------------------------------------------ watching the originals
def _same(entry: dict, src: str) -> tuple:
    """(the file is still the one that was copied, its fingerprint)."""
    st = os.stat(src)
    if st.st_size == entry.get("size") and abs(st.st_mtime - float(entry.get("mtime") or 0)) < 0.01:
        return True, entry.get("sha")
    sha = _sha(src)
    return sha == entry.get("sha"), sha


def watch(project: str) -> list:
    """The files of a project that need a word: changed (the original was overwritten) and lost (the project's own copy
    is missing). A deleted original says nothing: the project reads its own copy."""
    from .lc_h3_segment import project_dir
    from .lc_h3_story import _pic_abs, load_project

    folder = project_dir(project)
    files = ledger(folder)
    story = (load_project(project) if files else None) or {}
    out, seen = [], set()
    for section, card, _sub in _cards(story):
        found = [(_rel_in(folder, _pic_abs(slot)), at if isinstance(at, str) else "anchors") for _h, at, slot, _s in _slots(section, card)]
        for key, _rsub in _rm_keys(section, card, _sub):
            rm = str(card.get(key) or "").replace("\\", "/")
            if rm.startswith(_prefix(folder)):
                found.append((rm[len(_prefix(folder)):], key))
        for rel, slot in found:
            e = files.get(rel)
            if not e or rel in seen:
                continue
            seen.add(rel)
            src = _source(e)
            state = ""
            if not os.path.isfile(os.path.join(folder, *rel.split("/"))):
                state = "lost"
            elif src:
                same, sha = _same(e, src)
                state = "" if same or sha == e.get("seen") else "changed"
            if state:
                shot = next(n for n, s in enumerate(story["shots"], 1) if s is card) if section == "shots" else 0
                out.append({"state": state, "rel": rel, "file": os.path.basename(rel), "from": str(e.get("from") or "").partition(":")[2],
                            "slot": slot, "name": f"Shot {shot}" if shot else str(card.get("name") or ""), "back": bool(src),
                            "shots": _shots_using(story, rel)})
    return out


def file_use(project: str, rel: str, use: str) -> dict:
    """mine: keep the project's copy and stop asking. new: copy the new file in next to it and use that. back: the
    project's copy was deleted, copy it in again. Returns the slots to change on the node."""
    from .lc_h3_segment import project_dir

    folder = project_dir(project)
    out = {"pics": [], "refmods": []}
    with _LOCK:
        files = {k: dict(v) for k, v in ledger(folder).items()}
        e = files.get(rel)
        if not e:
            raise ValueError("That file isn't in this project.")
        src = _source(e)
        if use == "mine":
            e["seen"] = _sha(src) if src else "gone"
            _write(folder, files)
            return out
        if use not in ("new", "back"):
            raise ValueError("Unknown choice.")
        if not src:
            raise ValueError("The original is gone too. Pick another file on the card.")
        sub, _, name = rel.rpartition("/")
        stem = os.path.splitext(name)[0]
        if use == "back" and _same(e, src)[0]:
            got = _put(folder, sub, stem, src)  # the same file again, under its own name
        else:
            got = _put(folder, sub, stem, src)
            was = str(e.get("origin") or "").partition("#")[0]
            entry = _entry(str(e["from"]), was, src)
            entry["origin"] = f"{was}#{entry['sha'][:8]}"
            files.pop(got, None)
            files[got] = entry  # the newest copy of a source is the last one
            _write(folder, files)
        if got != rel:
            if got.lower().endswith(".safetensors"):
                out["refmods"].append([_prefix(folder) + rel, _prefix(folder) + got])
            else:
                out["pics"].append([_slot(folder, rel), _slot(folder, got)])
    return out


def own_refmods(project: str) -> list:
    """The RefMods in this project's cast and outfits folders, as the cards name them."""
    from .lc_h3_segment import project_dir

    out = []
    if str(project or "").strip():
        folder = project_dir(project)
        for d, _dirs, fs in [w for top in ("cast", "outfits") for w in os.walk(os.path.join(folder, top))]:
            out += [_prefix(folder) + os.path.relpath(os.path.join(d, f), folder).replace("\\", "/")
                    for f in fs if f.lower().endswith(".safetensors")]
    return sorted(out, key=str.lower)


try:
    import asyncio

    from aiohttp import web
    from server import PromptServer

    @PromptServer.instance.routes.get("/lc_h3/story/files")
    async def _files_route(request):
        try:
            items = await asyncio.get_running_loop().run_in_executor(None, watch, request.query.get("project", ""))
            return web.json_response({"items": items})
        except Exception as exc:
            return web.json_response({"error": str(exc), "items": []}, status=400)

    @PromptServer.instance.routes.post("/lc_h3/story/file_use")
    async def _file_use_route(request):
        try:
            b = await request.json()
            files = await asyncio.get_running_loop().run_in_executor(
                None, file_use, str(b.get("project") or ""), str(b.get("rel") or ""), str(b.get("use") or ""))
            return web.json_response({"files": files})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)
except Exception as _e:  # pragma: no cover - outside ComfyUI
    print(f"[LC H3] project file routes not registered: {_e}")
