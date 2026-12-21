"""
LC H3 library (no node): ready-made cast headshots, outfits, props and 360 panoramas for the Story cards.

The pack ships the catalog and small thumbnails (assets/library/); the full pictures come from the online library on the
first pick and stay in the LC Showrunner Library, in an "LC Pack" folder of each section (Characters/LC Pack/female/...,
Locations/LC Pack/exterior/...). A picture in the pack's assets/library/full/ is used first, if there. Stories saved with the
old input/lc_h3_library/ paths are moved over when they load.

  GET  /lc_h3/library?category=cast|outfits|props|360  -> {"items": [...]}, each with its card text and a thumbnail URL
  GET  /lc_h3/library/thumb?stem=...                    -> the thumbnail
  POST /lc_h3/library/get {stem}                        -> {"pic": {...}, "item": {...}}: the full picture (downloaded once)
  GET  /lc_h3/library/cards?kind=cast|outfits|places|props -> {"cards": [...]}: the cards you saved yourself
  POST /lc_h3/library/save_card {kind, card, replace}   -> {"folder"} or {"exists": true}: <Section>/<Name>/ with its files + card.json
  POST /lc_h3/library/ensure {story}                    -> {"fetched": n, "moved": n, "story"}: downloads the library
                                                           pictures a story uses; "story" comes back when old paths moved
"""
from __future__ import annotations

import json
import os
import re

import folder_paths

PACK = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(PACK, "assets", "library")
BASE_URL = "https://huggingface.co/datasets/Lonecatone23/lc-h3-library/resolve/main/"
OLD_SUB = "lc_h3_library"  # the cache before the LC Showrunner Library (2026-12-06)
PACK_DIR = "LC Pack"
SECTION = {"cast": "Characters", "outfits": "Outfits", "props": "Props", "360": "Locations"}
_catalog = {}


def catalog() -> dict:
    if not _catalog:
        try:
            with open(os.path.join(LIB, "catalog.json"), encoding="utf-8") as f:
                _catalog.update(json.load(f))
        except Exception as exc:
            print(f"[LC H3] library: no catalog ({exc}).")
    return _catalog


def _safe_rel(rel: str) -> str:
    """A catalog path as a relative path that can't step out of its folder."""
    rel = str(rel or "").replace("\\", "/").lstrip("/")
    if not rel or ".." in rel.split("/") or re.match(r"^[A-Za-z]:", rel):
        raise ValueError("bad library path")
    return rel


def _sub(rel: str) -> str:
    """The input/ subfolder a catalog file lands in: "cast/female/a.png" -> "LC Showrunner Library/Characters/LC Pack/female"."""
    from .lc_library import NAME

    parts = rel.split("/")
    return "/".join([NAME, SECTION.get(parts[0], "Props"), PACK_DIR] + parts[1:-1])


def _local(rel: str) -> str:
    return os.path.join(folder_paths.get_input_directory(), *_sub(rel).split("/"), rel.split("/")[-1])


def _old_local(rel: str) -> str:
    return os.path.join(folder_paths.get_input_directory(), OLD_SUB, *rel.split("/"))


def _rel_of(sub: str, filename: str) -> str:
    """The catalog path of a story picture in the library (new or old folder), or ""."""
    if sub == OLD_SUB or sub.startswith(OLD_SUB + "/"):
        return "/".join(sub.split("/")[1:] + [filename])
    from .lc_library import NAME

    parts = sub.split("/")
    if len(parts) >= 3 and parts[0] == NAME and parts[2] == PACK_DIR:
        cat = next((k for k, v in SECTION.items() if v == parts[1]), "")
        return "/".join([cat] + parts[3:] + [filename]) if cat else ""
    return ""


def fetch(stem: str, announce: bool = False) -> tuple:
    """(pic, item) for a library entry, downloading the full picture the first time."""
    item = catalog().get(stem)
    if not item:
        raise ValueError(f"'{stem}' is not in the library.")
    rel = _safe_rel(item["file"])
    dest = _local(rel)
    if not os.path.isfile(dest):
        shipped = os.path.join(LIB, "full", *rel.split("/"))
        old = _old_local(rel)
        if os.path.isfile(old):  # already downloaded to the old cache
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            os.replace(old, dest)
        elif os.path.isfile(shipped):
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            import shutil

            shutil.copy(shipped, dest)
        else:
            from .lc_first_download import download

            download(BASE_URL + rel, dest, f"library {item.get('name') or stem}", cancel=False, announce=announce)
    return {"type": "input", "subfolder": _sub(rel), "filename": rel.split("/")[-1]}, item


def ensure_pics(data) -> tuple:
    """Downloads every library picture a story points at that isn't on disk yet (the sample story, a shared one), and
    points old lc_h3_library/ pictures at their new folder (in place). Returns (downloaded, moved)."""
    by_file = {it.get("file"): stem for stem, it in catalog().items()}
    got = moved = 0
    stack = [data]
    while stack:
        x = stack.pop()
        if isinstance(x, list):
            stack += x
            continue
        if not isinstance(x, dict):
            continue
        sub = str(x.get("subfolder") or "").replace("\\", "/")
        rel = _rel_of(sub, str(x.get("filename") or "")) if x.get("type") == "input" and x.get("filename") else ""
        if rel:
            stem = by_file.get(rel)
            if stem and not os.path.isfile(_local(rel)):
                fetch(stem, announce=True)
                got += 1
            if sub != _sub(rel):
                x["subfolder"] = _sub(rel)
                moved += 1
            continue
        stack += list(x.values())
    return got, moved


# ------------------------------------------------------------------ your own cards
CARD_SECTION = {"cast": "Characters", "outfits": "Outfits", "places": "Locations", "props": "Props"}


def _card_folder(kind: str, name: str) -> str:
    """<library>/<Section>/<Name>, the name made safe for a folder (accents and other alphabets stay)."""
    from .lc_library import root

    if kind not in CARD_SECTION:
        raise ValueError("unknown card")
    safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", str(name or ""))
    safe = re.sub(r"\s+", " ", safe).strip(" .")[:80].strip(" .")
    if not safe:
        raise ValueError("Give the card a name first.")
    if safe.lower() == PACK_DIR.lower() or safe.startswith("_") or re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?", safe):
        raise ValueError(f"'{safe}' can't be a folder name. Give the card another name.")
    return os.path.join(root(), CARD_SECTION[kind], safe)


def _is_file_slot(v) -> bool:
    return isinstance(v, dict) and bool(v.get("filename"))


def _refmod_for_library(name: str, folder: str) -> str:
    """The RefMod file a project uses, named so any story can use it: the original when it is still the same file, else a
    copy in the character's Library folder."""
    import filecmp

    from .lc_h3_project_files import _put, ledger
    from .lc_h3_refmod import refmod_path
    from .lc_h3_segment import project_dir
    from .lc_library import root

    src = refmod_path(name)
    if not src:
        raise ValueError(f"The card's RefMod file is gone: {name.rsplit('/', 1)[-1]}")
    _top, project, rel = name.split("/", 2)
    was = str(ledger(project_dir(project)).get(rel, {}).get("from") or "").partition(":")[2]
    here = refmod_path(was) if was else ""
    if here and filecmp.cmp(src, here, shallow=False):
        return was
    got = _put(os.path.dirname(folder), os.path.basename(folder), os.path.splitext(os.path.basename(src))[0], src)
    return os.path.relpath(os.path.join(os.path.dirname(folder), got), root()).replace("\\", "/")


def save_card(kind: str, card: dict, replace: bool = False) -> dict:
    """The card's words, pictures and voice in one folder. No file there is ever overwritten: a new picture gets the
    next number, so a story using the old one keeps it. Only card.json is renewed."""
    import filecmp
    import shutil

    from .lc_h3_story import _pic_abs
    from .lc_library import NAME, ensure

    folder = _card_folder(kind, (card or {}).get("name"))
    if os.path.isfile(os.path.join(folder, "card.json")) and not replace:
        return {"exists": True, "name": os.path.basename(folder)}
    slots = [(k, v) for k, v in card.items() if _is_file_slot(v)]
    slots += [(f"{k}_{n}", x) for k, v in card.items() if isinstance(v, list) for n, x in enumerate(v, 1) if _is_file_slot(x)]
    files = {}
    rm = str(card.get("refmod") or "").replace("\\", "/")
    for key, v in slots:  # every file is checked before anything is written
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", str(key)):  # the key is the file's name in the card folder
            raise ValueError(f"The card has a slot this Library can't save: {str(key)[:40]!r}")
        src = _pic_abs(v)
        if not src or not os.path.isfile(src):
            raise ValueError(f"The card's {key.replace('_', ' ')} file is gone: {v.get('filename')}")
        files[key] = src
    ensure()
    for key in ("refmod", "outfit_refmod"):  # a project's own copy: a Library card can't depend on a project
        v = str(card.get(key) or "").replace("\\", "/")
        if kind in ("cast", "outfits") and v.startswith("LC_H3/"):
            card = {**card, key: _refmod_for_library(v, folder)}
    os.makedirs(folder, exist_ok=True)
    sub = "/".join([NAME, CARD_SECTION[kind], os.path.basename(folder)])

    def put(key, v):
        src, ext = files[key], os.path.splitext(files[key])[1].lower()
        k = 1
        while True:
            name = f"{key}{'' if k == 1 else f'_{k}'}{ext}"
            dest = os.path.join(folder, name)
            if os.path.dirname(os.path.realpath(dest)) != os.path.realpath(folder):
                raise ValueError(f"The card's {key} file would land outside its card folder.")
            if not os.path.exists(dest):
                shutil.copyfile(src, dest)
                break
            if os.path.samefile(src, dest) or filecmp.cmp(src, dest, shallow=False):
                break
            k += 1
        return {**v, "type": "input", "subfolder": sub, "filename": name}

    out = {}
    for k, v in card.items():
        if k in ("id", "prev") or (k == "who" and kind != "cast" and v != "*"):  # prev: the ↶ pictures of that story; * = anyone travels
            continue
        if _is_file_slot(v):
            v = put(k, v)
        elif isinstance(v, list):
            v = [put(f"{k}_{n}", x) if _is_file_slot(x) else x for n, x in enumerate(v, 1)]
        out[k] = v
    tmp = os.path.join(folder, "card.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"kind": kind, "card": out}, f, ensure_ascii=False, indent=1)
    os.replace(tmp, os.path.join(folder, "card.json"))
    return {"folder": sub, "name": os.path.basename(folder), "files": len(files)}


def list_cards(kind: str) -> list:
    from .lc_library import NAME, root

    if kind not in CARD_SECTION:
        return []
    base, out = os.path.join(root(), CARD_SECTION[kind]), []
    for n in sorted(os.listdir(base), key=str.lower) if os.path.isdir(base) else []:
        try:
            with open(os.path.join(base, n, "card.json"), encoding="utf-8") as f:
                j = json.load(f)
            card = j["card"]
            if j.get("kind") != kind or not isinstance(card, dict):
                continue
        except (OSError, ValueError, KeyError, TypeError):
            continue
        sub, gone = "/".join([NAME, CARD_SECTION[kind], n]), []

        def here(v, n=n, sub=sub, gone=gone):  # its files are the ones next to card.json, wherever the folder came from
            f = os.path.basename(str(v["filename"]))
            if os.path.isfile(os.path.join(base, n, f)):
                return {**v, "type": "input", "subfolder": sub, "filename": f}
            gone.append(f)
            return None

        card = {k: here(v) if _is_file_slot(v) else [y for y in (here(x) if _is_file_slot(x) else x for x in v) if y is not None] if isinstance(v, list) else v
                for k, v in card.items()}
        out.append({"folder": n, "card": card, "missing": gone})
    return out


try:
    import asyncio

    from aiohttp import web
    from server import PromptServer

    @PromptServer.instance.routes.get("/lc_h3/library")
    async def _list(request):
        cat = request.query.get("category", "")
        out = []
        for stem, it in catalog().items():
            if cat and it.get("category") != cat:
                continue
            rel = it.get("file", "")
            try:
                have = os.path.isfile(_local(_safe_rel(rel)))
            except ValueError:
                continue
            out.append({**it, "stem": stem, "have": have, "thumb": f"/lc_h3/library/thumb?stem={stem}"})
        return web.json_response({"items": out})

    @PromptServer.instance.routes.get("/lc_h3/library/thumb")
    async def _thumb(request):
        stem = re.sub(r"[^A-Za-z0-9_-]", "", request.query.get("stem", ""))
        path = os.path.join(LIB, "thumbs", stem + ".webp")
        if not stem or not os.path.isfile(path):
            return web.Response(status=404)
        return web.FileResponse(path, headers={"Cache-Control": "max-age=86400"})

    @PromptServer.instance.routes.post("/lc_h3/library/get")
    async def _get(request):
        try:
            data = await request.json()
            pic, item = await asyncio.get_running_loop().run_in_executor(None, fetch, str(data.get("stem") or ""))
            return web.json_response({"pic": pic, "item": item})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @PromptServer.instance.routes.get("/lc_h3/library/cards")
    async def _cards(request):
        return web.json_response({"cards": list_cards(request.query.get("kind", ""))})

    @PromptServer.instance.routes.post("/lc_h3/library/save_card")
    async def _save_card(request):
        try:
            d = await request.json()
            r = await asyncio.get_running_loop().run_in_executor(None, save_card, str(d.get("kind") or ""), d.get("card") or {}, bool(d.get("replace")))
            return web.json_response(r)
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @PromptServer.instance.routes.post("/lc_h3/library/ensure")
    async def _ensure(request):
        try:
            data = await request.json()
            story = data.get("story")
            got, moved = await asyncio.get_running_loop().run_in_executor(None, ensure_pics, story)
            return web.json_response({"fetched": got, "moved": moved, **({"story": story} if moved else {})})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)
except Exception as _e:  # pragma: no cover - outside ComfyUI
    print(f"[LC H3] library routes not registered: {_e}")
