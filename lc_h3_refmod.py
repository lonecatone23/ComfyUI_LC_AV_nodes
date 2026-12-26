"""
LC H3 RefMod Loader / LC H3 RefMod Apply (BETA)
-----------------------------------------------
A RefMod is a MiniMax H3 reference saved as latents: pictures (and voices) encoded once, kept in
ComfyUI/models/refmods, and added to any H3 conditioning without re-encoding. They work on FL2VA (start frame) as
well as REF2VA: the H3 model reads `minimax_refs` on either.

Reads the RefMod files from ComfyUI-MiniMaxH3Mod: the v5 bundle (header key `refmod_meta`, kind "bundle", one
`ref_i` tensor per member) and the v4 single file (one `latent` tensor). Layouts: picture [1,24,1,H,W],
video [1,24,T,H,W], audio [1,32,2,T].

Apply appends to the conditioning's `minimax_refs`, so Apply nodes chain. H3 numbers each kind on its own:
<Picture n>, <Video n>, <Audio n>, counted over every reference already in the conditioning. The info output
says which labels this node added, so the prompt can name them.
"""
from __future__ import annotations

import json
import os
import re

import torch
import torch.nn.functional as F

import folder_paths

FOLDER = "refmods"
REFMOD_TYPE = "LC_H3_REFMOD"
USE = ["everything", "pictures", "voice", "face"]
FACE_ORDER = ("face", "headshot", "head_front", "three_quarter", "head_three_quarter")
AUDIO_LATENT_FPS = 40  # H3 audio latent frames per second
LABEL = {"image": "Picture", "video": "Video", "audio": "Audio"}

if FOLDER not in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths[FOLDER] = ([os.path.join(folder_paths.models_dir, FOLDER)], {".safetensors"})
try:
    from . import lc_library

    lc_library.register(FOLDER, os.path.join(folder_paths.models_dir, FOLDER), {".safetensors"})
except Exception:
    lc_library = None


def _files():
    """Every RefMod in models/refmods and the LC Showrunner Library (hidden "_" folders left out), then the ones made
    with 📂 No project (output/LC_H3/_No project)."""
    try:
        names = folder_paths.get_filename_list(FOLDER)
    except Exception:
        names = []
    names = [n for n in names if n.lower().endswith(".safetensors")]
    if lc_library:
        names = [n for n in names if not lc_library.hidden(n)]
    return sorted(dict.fromkeys(n.replace("\\", "/") for n in names), key=str.lower) + _no_project_files()


def _no_project_dir() -> str:
    from .lc_h3_project_settings import NO_FOLDER

    return os.path.join(folder_paths.get_output_directory(), "LC_H3", NO_FOLDER)


def _no_project_files() -> list:
    """RefMods made with 📂 No project, named like a project's own (LC_H3/_No project/cast/...)."""
    out_dir = folder_paths.get_output_directory()
    found = [os.path.relpath(os.path.join(d, f), out_dir).replace("\\", "/")
             for d, _dirs, fs in os.walk(_no_project_dir()) for f in fs if f.lower().endswith(".safetensors")]
    return sorted(found, key=str.lower)


def _project_wired(prompt, unique_id) -> bool:
    """Is a node plugged into the Maker's project input? 📁 Project sends "" for 📂 No project, the same as an unwired,
    empty box, but only the first one promises output/LC_H3/_No project."""
    try:
        return isinstance(prompt[str(unique_id)]["inputs"].get("project"), list)
    except (KeyError, TypeError, AttributeError):
        return False


def _find(name):
    """Full path of a RefMod name. A name saved before a file moved (into a character's library folder, say) is
    still found by its file name."""
    name = str(name or "").replace("\\", "/").strip()
    if not name:
        return ""
    if name.startswith("LC_H3/"):  # a project's own copy (output/LC_H3/<project>/cast/...): that file or nothing
        from .lc_h3_refs import inside_comfy

        p = inside_comfy(os.path.join(folder_paths.get_output_directory(), *name.split("/")))
        return p if p and p.lower().endswith(".safetensors") and os.path.isfile(p) else ""
    for n in (name.replace("/", os.sep), name):
        try:
            p = folder_paths.get_full_path(FOLDER, n)
        except Exception:
            p = None
        if p:
            return p
    base = os.path.basename(name).lower()
    for f in _files():
        if os.path.basename(f).lower() == base:
            if f.startswith("LC_H3/"):
                return _find(f)
            try:
                p = folder_paths.get_full_path(FOLDER, f.replace("/", os.sep)) or folder_paths.get_full_path(FOLDER, f)
            except Exception:
                p = None
            if p:
                return p
    return ""


def _valid(kind, z):
    if kind == "audio":
        return z.ndim == 4 and tuple(z.shape[:3]) == (1, 32, 2) and z.shape[-1] > 0
    ok = z.ndim == 5 and tuple(z.shape[:2]) == (1, 24) and all(n > 0 for n in z.shape[2:])
    ok = ok and z.shape[-1] % 2 == 0 and z.shape[-2] % 2 == 0
    return ok and (kind != "image" or z.shape[2] == 1)


def read_refmod(path, use="everything"):
    """[{name, kind, latent}] from a RefMod file, in file order."""
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as f:
        header = f.metadata() or {}
        raw = header.get("refmod_meta") or header.get("audio_refmod_meta")
        if not raw:
            raise ValueError(f"{os.path.basename(path)} is not a RefMod (no refmod_meta in its header).")
        meta = json.loads(raw)
        if meta.get("kind") == "bundle":
            members = meta.get("members")
            if not isinstance(members, list) or not members:
                raise ValueError(f"{os.path.basename(path)}: the bundle lists no members.")
            pairs = [(m, f"ref_{i}") for i, m in enumerate(members)]
        else:
            pairs = [(meta, "latent")]
        out = []
        for i, (m, key) in enumerate(pairs):
            kind = m.get("kind")
            if kind not in LABEL:
                raise ValueError(f"{os.path.basename(path)}: member {i} has unknown kind {kind!r}.")
            if (use == "pictures" and kind == "audio") or (use == "voice" and kind != "audio"):
                continue
            z = f.get_tensor(key).clone()
            if not _valid(kind, z):
                raise ValueError(f"{os.path.basename(path)}: member {i} ({kind}) has shape {tuple(z.shape)}.")
            out.append({"name": str(m.get("name") or f"{os.path.splitext(os.path.basename(path))[0]}_{i}"),
                        "kind": kind, "latent": z})
    return out


# ------------------------------------------------------------------ RefMods on LC H3 Story cast cards
ANGLES = ("three_quarter", "headshot", "full_body", "front", "side", "back", "face")
PREVIEW_SUB = "lc_h3_refs/_refmods"  # decoded member pictures, in input/ (thumbnails + what the text encoder sees)


def refmod_path(name) -> str:
    """A RefMod picked on a card ("bench/outfit/tee.safetensors") as its full path in models/refmods, or ""."""
    return _find(name)


def angle_of(member_name: str) -> str:
    """The view a member shows, from its Maker name ("tee_three_quarter" -> three_quarter, "head_head_side" -> head_side)."""
    n = str(member_name or "").lower()
    for a in ANGLES:
        if n == a or n.endswith("_" + a):
            head = re.search(r"(^|_)head_" + re.escape(a) + r"$", n) is not None
            return ("head_" + a) if head and a in ("front", "three_quarter", "side", "back") else a
    return ""


def close_angle(angle: str) -> bool:
    """Members a close-up gets: the face and the near-front views (full-body angles pulled close-ups wide)."""
    return angle in ("face", "headshot", "three_quarter") or angle.startswith("head_")


_SHOWS_BACK = re.compile(
    r"\b(from behind|turn(s|ed|ing)? (a)?round|turn(s|ed|ing)? away|walk(s|ed|ing)? (away|off|out)|storm(s|ed|ing)? (off|out)"
    r"|exits?|(her|his|their) back|back to(ward)? (the )?camera|over[- ](the[- ])?(\w+'s )?shoulder|spin(s|ning)?|twirl(s|ing)?)\b", re.I)


def outfit_angles(angles: list, action: str) -> set:
    """Which angles of an outfit RefMod a shot gets (positions in the list): the front, plus the back when the action
    shows it. Every angle of two people's outfits put 15 pictures in one shot; H3 is built for 9."""
    if len(angles) < 2:
        return set(range(len(angles)))
    front = next((angles.index(a) for a in ("front", "full_body", "three_quarter") if a in angles), 0)
    keep = {front}
    if "back" in angles and _SHOWS_BACK.search(action or ""):
        keep.add(angles.index("back"))
    return keep


def fit_angles(pictures: list, action: str, limit: int) -> set:
    """Positions to leave out so a shot fits H3's limit: RefMod angles of people only, one at a time, from whoever has
    the most. Their back goes first (it stays when the shot shows it), then the side, then the in-between views. A face,
    one view of the body, outfits, places and props always stay. (2026-12-24: two RefMods of 5 and 4 angles + a place = 10)"""
    ang = lambda k: (pictures[k].get("refmod") or {}).get("angle", "")  # noqa: E731
    out, back = set(), bool(_SHOWS_BACK.search(action or ""))
    rank = ["side", "head_side", "head_back", "head_front", "head_three_quarter", "three_quarter", "back"]
    rank = rank if back else ["back"] + rank[:-1]
    people = {}
    for k, p in enumerate(pictures):
        if p.get("refmod") and p.get("role") in ("face", "full body"):
            people.setdefault(p.get("name"), []).append(k)
    while len(pictures) - len(out) > limit:
        best = None
        for ks in people.values():
            left = [k for k in ks if k not in out]
            body = [k for k in left if ang(k) not in ("face", "headshot") and not ang(k).startswith("head_")]
            can = [k for k in left if ang(k) in rank and (k not in body or len(body) > 1)]
            if can and (best is None or len(left) > best[0]):
                best = (len(left), min(can, key=lambda k: rank.index(ang(k))))
        if best is None:
            break
        out.add(best[1])
    return out


def members(name) -> list:
    """[{i, name, kind, angle}] of a RefMod, from its header only (no tensors read)."""
    from safetensors import safe_open

    p = refmod_path(name)
    if not p:
        return []
    try:
        with safe_open(p, framework="pt", device="cpu") as f:
            header = f.metadata() or {}
        meta = json.loads(header.get("refmod_meta") or header.get("audio_refmod_meta") or "{}")
    except Exception:
        return []
    ms = meta.get("members") if meta.get("kind") == "bundle" else ([meta] if meta else [])
    return [{"i": i, "name": str(m.get("name") or f"member_{i}"), "kind": m.get("kind"), "angle": angle_of(str(m.get("name") or ""))}
            for i, m in enumerate(ms or []) if m.get("kind") in LABEL]


_LAT_CACHE: dict = {}


def member_latent(name, i: int):
    """The stored member i ({name, kind, latent}), cached per file + mtime."""
    p = refmod_path(name)
    if not p:
        raise ValueError(f"[LC H3] RefMod {name} isn't in models/refmods.")
    key = (p, os.path.getmtime(p))
    if key not in _LAT_CACHE:
        if len(_LAT_CACHE) > 8:
            _LAT_CACHE.clear()
        _LAT_CACHE[key] = read_refmod(p)
    return _LAT_CACHE[key][int(i)]


def preview_rel(name, i: int) -> str:
    """input-relative path of member i's decoded picture (the cache key follows the file's mtime)."""
    p = refmod_path(name)
    stem = re.sub(r"[^\w.-]+", "_", os.path.splitext(str(name).replace("\\", "/"))[0])
    mt = int(os.path.getmtime(p)) if p else 0
    return f"{PREVIEW_SUB}/{stem}_{mt}/{int(i)}.png"


def preview_image(name, i: int, vae=None):
    """Member i as pixels [1,H,W,3]: the cached decode, else decoded now with vae (H3 video VAE) and cached; None
    when it isn't cached and no vae was given."""
    import numpy as np
    from PIL import Image

    full = os.path.join(folder_paths.get_input_directory(), preview_rel(name, i))
    if os.path.exists(full):
        with Image.open(full) as im:
            return torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0)[None]
    if vae is None:
        return None
    m = member_latent(name, i)
    if m["kind"] != "image":
        return None
    img = vae.decode(m["latent"])
    if img.ndim == 5:
        img = img.reshape(-1, *img.shape[-3:])
    img = img[:1, ..., :3].float().clamp(0, 1).cpu()
    os.makedirs(os.path.dirname(full), exist_ok=True)
    Image.fromarray((img[0].numpy() * 255).round().astype(np.uint8)).save(full)
    return img


def _soften(z, kind, strength):
    """Weaker reference = mixed toward a blurred copy of itself (stays a real latent; zeros read as grey)."""
    if strength >= 1.0:
        return z
    if kind == "audio":
        t = z.shape[-1]
        flat = z.float().reshape(1, -1, t)
        blur = F.interpolate(F.avg_pool1d(flat, 8, 8, ceil_mode=True), size=t, mode="linear", align_corners=False)
        blur = blur.reshape(z.shape)
    else:
        t, h, w = z.shape[2:]
        small = F.adaptive_avg_pool3d(z.float(), (t, max(1, h // 8), max(1, w // 8)))
        blur = F.interpolate(small, size=(t, h, w), mode="trilinear", align_corners=False)
    return (strength * z.float() + (1.0 - strength) * blur).to(z.dtype)


def _block(item, strength):
    z = _soften(item["latent"], item["kind"], strength)
    if item["kind"] == "audio":
        return {"kind": "audio", "ref_audio_t": z.shape[-1], "audio_latent": z}
    block = {"kind": item["kind"], "latent_h": z.shape[3], "latent_w": z.shape[4], "latent": z}
    if item["kind"] == "video":
        block.update(latent_t=z.shape[2], ref_audio_t=0, audio_latent=None)
    return block


def _counts(refs):
    """References already numbered, per label (a video with its soundtrack takes a Video and an Audio)."""
    n = {"Picture": 0, "Video": 0, "Audio": 0}
    for r in refs or []:
        k = r.get("kind")
        if k == "image":
            n["Picture"] += 1
        elif k in ("video", "video_audio"):
            n["Video"] += 1
            if r.get("audio_latent") is not None:
                n["Audio"] += 1
        elif k == "audio":
            n["Audio"] += 1
    return n


def _voice_item(audio, audio_vae, seconds):
    wave = audio["waveform"][:1]
    sr = int(audio["sample_rate"])
    vae_sr = int(getattr(audio_vae, "audio_sample_rate", 32000))
    if sr != vae_sr:
        import comfy.audio
        wave = comfy.audio.resample(wave, sr, vae_sr)
    wave = wave[..., :int(seconds * vae_sr)]
    z = audio_vae.encode(wave.movedim(1, -1))
    return {"name": "voice", "kind": "audio", "latent": z}


class LCH3RefModLoad:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "refmod": (_files() or ["(none in models/refmods)"], {
                    "tooltip": "A RefMod file from ComfyUI/models/refmods (bundle or single)."}),
                "use": (USE, {"default": USE[0], "tooltip": "everything: every member. pictures: pictures and "
                              "videos only. voice: audio members only. face: the face picture only (Character Swap)."}),
            },
            "optional": {
                "vae": ("VAE", {"tooltip": "H3 video VAE. Turns the RefMod's face picture back into an image for the "
                                "picture output (LC Vision Moviemaker, previews). Decoded once, then reused."}),
            },
        }

    RETURN_TYPES = (REFMOD_TYPE, "STRING", "IMAGE")
    RETURN_NAMES = ("refmod", "info", "picture")
    OUTPUT_TOOLTIPS = ("Plug into LC H3 RefMod Apply.", "The members loaded and the kind of each.",
                       "The RefMod's face picture as an image, so LC Vision Moviemaker can see who the RefMod is. "
                       "Needs the vae input the first time.")
    FUNCTION = "load"
    CATEGORY = "LC AV/H3 Long Video"
    DESCRIPTION = ("Loads a RefMod (H3 references saved as latents) from models/refmods. Plug it into LC H3 RefMod "
                   "Apply.")

    @classmethod
    def VALIDATE_INPUTS(cls, refmod):
        # a RefMod saved under its old place (moved into the library) still loads by its file name
        return True if _find(refmod) else f"RefMod not found: {refmod} (models/refmods or input/LC Showrunner Library)"

    def load(self, refmod, use=USE[0], vae=None):
        path = _find(refmod)
        if not path:
            raise FileNotFoundError(f"RefMod not found: {refmod} (put RefMods in ComfyUI/models/refmods)")
        items = read_refmod(path, "pictures" if use == "face" else use)
        if use == "face":
            pics = [it for it in items if it["kind"] == "image"]
            pics.sort(key=lambda it: FACE_ORDER.index(angle_of(it["name"])) if angle_of(it["name"]) in FACE_ORDER else len(FACE_ORDER))
            items = pics[:1]
        if not items:
            raise ValueError(f"{refmod} has no {use} members.")
        info = f"{refmod}: " + ", ".join(f"{it['name']} ({it['kind']})" for it in items)
        pic = _face_picture(refmod, vae)
        if pic is None:
            info += "\npicture: none (plug in the vae)"
        return (items, info, pic)


def _face_picture(name, vae=None):
    """The RefMod's face (else its first picture) as [1,H,W,3]. None when it has no picture, or it isn't decoded yet
    and no vae is plugged in: the next node then runs as if nothing were wired (a grey stand-in would get described)."""
    pics = [m for m in members(name) if m["kind"] == "image"]
    pics.sort(key=lambda m: FACE_ORDER.index(m["angle"]) if m["angle"] in FACE_ORDER else len(FACE_ORDER))
    img = None
    if pics:
        try:
            img = preview_image(name, pics[0]["i"], vae)
        except Exception as e:
            print(f"[LC H3] RefMod picture: {e}")
    return img


class LCH3RefModApply:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING", {"tooltip": "H3 positive: FL2VA (Image To Video) or REF2VA."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                       "tooltip": "1.0 = full reference. Lower blurs it toward a loose hint. "
                                                  "0 adds nothing."}),
            },
            "optional": {
                "refmod": (REFMOD_TYPE, {"tooltip": "From LC H3 RefMod Loader."}),
                "voice": ("AUDIO", {"tooltip": "A voice clip to add as one more <Audio n> (needs audio_vae). "
                                               "Name it in the prompt: \"in the voice from <Audio n>\"."}),
                "audio_vae": ("VAE", {"tooltip": "H3 audio VAE, for the voice clip."}),
                "voice_seconds": ("FLOAT", {"default": 20.0, "min": 1.0, "max": 60.0, "step": 1.0,
                                            "tooltip": "The voice clip is cut to this length."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "info")
    OUTPUT_TOOLTIPS = ("The conditioning with the references added.",
                       "The labels this node added, one per line (<Picture n>, <Audio n> ...). Use them in the prompt.")
    FUNCTION = "apply"
    CATEGORY = "LC AV/H3 Long Video"
    DESCRIPTION = ("Adds RefMod references (and an optional voice clip) to H3 conditioning. Works on FL2VA and "
                   "REF2VA. Chain Apply nodes to stack RefMods. info lists the labels added, e.g. <Picture 1> to "
                   "<Picture 5>, for the prompt.")

    def apply(self, conditioning, strength=1.0, refmod=None, voice=None, audio_vae=None, voice_seconds=20.0):
        items = list(refmod or [])
        if voice is not None:
            if audio_vae is None:
                raise ValueError("LC H3 RefMod Apply: the voice clip needs audio_vae plugged in.")
            items.append(_voice_item(voice, audio_vae, float(voice_seconds)))
        if not items or strength <= 0:
            return (conditioning, "nothing added")
        blocks = [_block(it, float(strength)) for it in items]
        n = _counts(conditioning[0][1].get("minimax_refs") if conditioning else [])
        labels = []
        for it in items:
            lab = LABEL[it["kind"]]
            n[lab] += 1
            labels.append(f"<{lab} {n[lab]}> {it['name']}")
        out = []
        for t in conditioning:
            d = dict(t[1])
            d["minimax_refs"] = list(d.get("minimax_refs") or []) + blocks
            out.append([t[0], d])
        return (out, "\n".join(labels))


# ------------------------------------------------------------------ maker
NAMES = "face, three_quarter, side, back, full_body"
CANVAS = 32  # H3 picture sizes are multiples of 32 (16x VAE, 2x2 patches)


def _fit(img, short_edge):
    """[1,H,W,C] -> [1,h,w,3], short edge capped (never enlarged), both sides a multiple of 32."""
    import comfy.utils
    h, w = img.shape[1], img.shape[2]
    scale = min(1.0, float(short_edge) / min(h, w))
    tw = max(CANVAS, round(w * scale / CANVAS) * CANVAS)
    th = max(CANVAS, round(h * scale / CANVAS) * CANVAS)
    if (tw, th) == (w, h):
        return img[..., :3]
    return comfy.utils.common_upscale(img[..., :3].movedim(-1, 1), tw, th, "lanczos", "disabled").movedim(1, -1)


def _strip(pictures, height=256):
    import comfy.utils
    tiles = [comfy.utils.common_upscale(p.movedim(-1, 1), max(1, round(p.shape[2] * height / p.shape[1])), height,
                                        "bilinear", "disabled").movedim(1, -1) for p in pictures]
    gap = torch.full((1, height, 8, 3), 0.1)
    row = []
    for i, t in enumerate(tiles):
        row += ([gap] if i else []) + [t.cpu().float()]
    return torch.cat(row, dim=2)


def save_proof(path, pictures, labels, height=768, per_row=5):
    """One full-size sheet of every angle, captioned, next to the RefMod: <name>_proof.jpg."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    tiles = []
    for p, lab in zip(pictures, labels):
        a = (p[0].detach().cpu().float().clamp(0, 1).numpy() * 255).round().astype(np.uint8)
        im = Image.fromarray(a[..., :3])
        im = im.resize((max(1, round(im.width * height / im.height)), height), Image.LANCZOS)
        cap = Image.new("RGB", (im.width, height + 44), (24, 24, 24))
        cap.paste(im, (0, 0))
        d = ImageDraw.Draw(cap)
        try:
            font = ImageFont.truetype("arial.ttf", 28)
        except OSError:
            font = ImageFont.load_default()
        d.text((12, height + 8), lab, fill=(230, 230, 230), font=font)
        tiles.append(cap)
    if not tiles:
        return None
    gap = 12
    rows = [tiles[i:i + per_row] for i in range(0, len(tiles), per_row)]
    w = max(sum(t.width for t in r) + gap * (len(r) - 1) for r in rows)
    h = sum(r[0].height for r in rows) + gap * (len(rows) - 1)
    sheet = Image.new("RGB", (w, h), (12, 12, 12))
    y = 0
    for r in rows:
        x = 0
        for t in r:
            sheet.paste(t, (x, y))
            x += t.width + gap
        y += r[0].height + gap
    out = os.path.splitext(path)[0] + "_proof.jpg"
    sheet.save(out, quality=92)
    return out


def save_pictures(path, name, pictures, labels):
    """Every angle as its own full-size picture, as H3 gets it: <name>_pictures/<name>_face.png ... next to the RefMod.
    A remake replaces the ones from before."""
    import numpy as np
    from PIL import Image

    folder = os.path.splitext(path)[0] + "_pictures"
    os.makedirs(folder, exist_ok=True)
    for f in os.listdir(folder):
        if f.startswith(name + "_") and f.endswith(".png"):
            os.remove(os.path.join(folder, f))
    for i, (p, lab) in enumerate(zip(pictures, labels)):
        lab = f"{lab}_{i + 1}" if labels.count(lab) > 1 else lab
        a = (p[0].detach().cpu().float().clamp(0, 1).numpy() * 255).round().astype(np.uint8)
        Image.fromarray(a[..., :3]).save(os.path.join(folder, f"{name}_{lab}.png"))
    return folder


def _free_path(folder, name):
    os.makedirs(folder, exist_ok=True)
    path, n = os.path.join(folder, name + ".safetensors"), 2
    while os.path.exists(path):
        path, n = os.path.join(folder, f"{name}_{n}.safetensors"), n + 1
    return path


def save_bundle(path, name, items, description=""):
    """Writes the v5 bundle ComfyUI-MiniMaxH3Mod reads: header refmod_meta + one ref_i tensor per member."""
    from safetensors.torch import save_file
    members, tensors = [], {}
    for i, it in enumerate(items):
        z = it["latent"].detach().cpu().contiguous()
        audio = it["kind"] == "audio"
        members.append({
            "name": it["name"], "kind": it["kind"], "_format_version": 4,
            "latent_h": 0 if audio else int(z.shape[3]), "latent_w": 0 if audio else int(z.shape[4]),
            "latent_t": int(z.shape[-1] if audio else z.shape[2]), "mode": "encode",
            "source": "audio" if audio else "image", "source_shape": "x".join(str(n) for n in z.shape[1:]),
            "pool": it.get("pool", ""), "optimize_steps": 0, "tags": [it.get("angle", "")] if it.get("angle") else [],
            "description": description, "concept_type": "voice" if audio else "identity", "sample_rate": 32000,
        })
        tensors[f"ref_{i}"] = z
    meta = {"_format_version": 5, "kind": "bundle", "name": name, "members": members}
    tmp = path + ".tmp"
    save_file(tensors, tmp, metadata={"refmod_meta": json.dumps(meta)})
    os.replace(tmp, path)
    return path


def _all_names(names) -> str:
    """The angle names as one comma list. They come as one text ('face, side, back'), or one per picture through LC Preview
    Gate, where a dropped picture takes its name with it."""
    if not isinstance(names, list):
        return str(names or "")
    texts = [str(n or "") for n in names]
    return texts[0] if len(set(texts)) == 1 else ",".join(texts)


class LCH3RefModMaker:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pictures": ("IMAGE", {"tooltip": "The angles, as a batch or a list: every picture becomes its own "
                                                  "reference. Sizes can differ in a list."}),
                "vae": ("VAE", {"tooltip": "H3 video VAE."}),
                "name": ("STRING", {"default": "my_character", "tooltip": "File name. overwrite on: a remake replaces it. Off: a taken name gets _2, _3 ..."}),
                "names": ("STRING", {"default": NAMES, "tooltip": "One name per picture, in order, split by commas. "
                                                                  "Pictures past the list get picture_6, picture_7 ..."}),
                "short_edge": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 32,
                                       "tooltip": "Pictures are shrunk to this short edge (never enlarged). "
                                                  "Each one costs about 1280 tokens at 1024."}),
                "save": ("BOOLEAN", {"default": True, "tooltip": "Save to models/refmods. Off = use it this run only."}),
            },
            "optional": {
                "voice": ("AUDIO", {"tooltip": "A clip of the voice, saved as the last member (<Audio n>)."}),
                "audio_vae": ("VAE", {"tooltip": "H3 audio VAE, for the voice clip."}),
                "voice_seconds": ("FLOAT", {"default": 20.0, "min": 1.0, "max": 60.0, "step": 1.0,
                                            "tooltip": "The voice clip is cut to this length."}),
                "subfolder": ("STRING", {"default": "", "tooltip": "Folder inside models/refmods."}),
                "overwrite": ("BOOLEAN", {"default": True, "tooltip": "On: a RefMod with the same name is replaced, so "
                                          "workflows that load it get the new one. Off: saves as name_2, name_3 ..."}),
                "project": ("STRING", {"default": "", "tooltip": "A Showrunner project name: saves into that project's folder "
                                       "(output/LC_H3/<project>/<subfolder>) instead of models/refmods. Its cards list it under "
                                       "In this project. Blank = models/refmods."}),
                "proof_sheet": ("BOOLEAN", {"default": True, "tooltip": "Also save every angle as its own picture (folder <name>_pictures) and on one captioned sheet, "
                                            "<name>_proof.jpg next to the RefMod, to check before you use it. Only when save is on."}),
            },
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"},
        }

    INPUT_IS_LIST = True
    RETURN_TYPES = (REFMOD_TYPE, "STRING", "IMAGE")
    RETURN_NAMES = ("refmod", "info", "pictures")
    OUTPUT_TOOLTIPS = ("Plug into LC H3 RefMod Apply (works without saving).",
                       "Members in order and where the file was saved.",
                       "The pictures as they were encoded.")
    FUNCTION = "make"
    OUTPUT_NODE = True
    CATEGORY = "LC AV/H3 Long Video"
    DESCRIPTION = ("Makes a RefMod: every picture in the batch becomes its own H3 reference (face, three-quarter, "
                   "side, back, full body ...), plus an optional voice. Saves to models/refmods in the format "
                   "ComfyUI-MiniMaxH3Mod reads too.")

    def make(self, pictures, vae, name, names, short_edge, save, voice=None, audio_vae=None, voice_seconds=None,
             subfolder=None, overwrite=None, project=None, proof_sheet=None, prompt=None, unique_id=None):
        one = lambda v, d=None: (v[0] if isinstance(v, list) and v else (d if isinstance(v, list) or v is None else v))
        vae, name, names, short_edge, save = one(vae), one(name, ""), _all_names(names), one(short_edge, 1024), one(save, True)
        voice, audio_vae, voice_seconds, subfolder = one(voice), one(audio_vae), one(voice_seconds, 20.0), one(subfolder, "")
        overwrite = one(overwrite, True)
        proof_sheet = one(proof_sheet, True)
        project = str(one(project, "") or "").strip()
        name = re.sub(r"[^\w\-. ]", "_", str(name or "").strip()).strip(". ") or "my_character"
        labels = [re.sub(r"[^\w\-]", "_", n.strip()) for n in str(names or "").split(",") if n.strip()]
        frames = [img[b:b + 1] for img in (pictures or []) if img is not None for b in range(img.shape[0])]
        items, shown, shown_labels = [], [], []
        for i, frame in enumerate(frames):
            fitted = _fit(frame, short_edge)
            z = vae.encode(fitted)
            if z.ndim == 4:
                z = z.unsqueeze(2)
            angle = labels[i] if i < len(labels) else f"picture_{i + 1}"
            items.append({"name": f"{name}_{angle}", "kind": "image", "latent": z, "angle": angle,
                          "pool": f"{fitted.shape[2]}x{fitted.shape[1]}px (short edge {short_edge})"})
            shown.append(fitted)
            shown_labels.append(angle)
        if voice is not None:
            if audio_vae is None:
                raise ValueError("LC H3 RefMod Maker: the voice clip needs audio_vae plugged in.")
            it = _voice_item(voice, audio_vae, float(voice_seconds))
            it["name"] = f"{name}_voice"
            items.append(it)
        if not items:
            raise ValueError("LC H3 RefMod Maker: plug in at least one picture or a voice clip.")
        count = {}
        lines = []
        for it in items:
            lab = LABEL[it["kind"]]
            count[lab] = count.get(lab, 0) + 1
            lines.append(f"<{lab} {count[lab]}> {it['name']}")
        tokens = sum((it["latent"].shape[3] // 2) * (it["latent"].shape[4] // 2) for it in items if it["kind"] == "image")
        lines.append(f"{tokens} picture tokens")
        if save:
            sub = re.sub(r"[^\w\-. /\\]", "_", str(subfolder or "")).strip("/\\ ")
            if ".." in sub.replace("\\", "/").split("/"):
                raise ValueError("subfolder can't leave models/refmods.")
            if project:  # a Showrunner project's own folder: the cards name it LC_H3/<project>/...
                from .lc_h3_segment import project_dir

                root = os.path.dirname(os.path.dirname(project_dir(project)))
                folder = os.path.join(project_dir(project), sub)
            elif _project_wired(one(prompt), one(unique_id)):  # 📁 Project on 📂 No project
                root = folder_paths.get_output_directory()
                folder = os.path.join(_no_project_dir(), sub)
            else:
                root = folder_paths.get_folder_paths(FOLDER)[0]
                folder = os.path.join(root, sub)
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, name + ".safetensors") if overwrite else _free_path(folder, name)
            path = save_bundle(path, name, items)
            lines.append("saved " + os.path.relpath(path, root).replace("\\", "/"))
            if proof_sheet and shown:
                proof = save_proof(path, shown, shown_labels)
                if proof:
                    lines.append("proof sheet " + os.path.relpath(proof, root).replace("\\", "/"))
                lines.append("pictures " + os.path.relpath(save_pictures(path, name, shown, shown_labels), root).replace("\\", "/"))
        preview = _strip(shown) if shown else torch.zeros(1, 64, 64, 3)
        return {"ui": {"text": ["\n".join(lines)]}, "result": (items, "\n".join(lines), preview)}


NODE_CLASS_MAPPINGS = {"LCH3RefModMaker": LCH3RefModMaker, "LCH3RefModLoad": LCH3RefModLoad,
                       "LCH3RefModApply": LCH3RefModApply}
NODE_DISPLAY_NAME_MAPPINGS = {"LCH3RefModMaker": "LC H3 RefMod Maker (BETA) 🎴",
                              "LCH3RefModLoad": "LC H3 RefMod Loader (BETA) 🎴",
                              "LCH3RefModApply": "LC H3 RefMod Apply (BETA) 🎴"}
