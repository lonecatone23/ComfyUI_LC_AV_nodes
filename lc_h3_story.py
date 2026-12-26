"""
LC H3 Story (BETA, working name): the whole movie on one node. Cast (name, picture, look, voice), places (name,
picture, description, anchors) and one card per shot. One shot = one segment (a shot longer than max_shot_seconds is
made in parts). No AI rewrites anything: the text a shot builds (Place / Camera lines and timed beats) is exactly what
LC H3 Segment gets, and the node shows it on the card ("H3 gets").

Outputs the same plan and refs LC H3 Segment already reads, and writes <project>/story.json (this node's own data) and
<project>/plan.json (what Segment, the board and the chain read).

  GET  /lc_h3/story/load?project=     -> story.json, or an old Shot List + Reference Assembler project imported
  POST /lc_h3/story/save {story}      -> writes story.json + plan.json
  POST /lc_h3/story/preview {story}   -> {"shots": [{"segments": [...], "seconds", "warnings"}], "warnings"}
  GET  /lc_h3/story/images?where=input|output -> pictures to pick from (newest first)
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import time

import folder_paths

from .lc_h3_refmod import members as _rm_members
from .lc_h3_refs import REFS_TYPE, build as _build_refs, frame_look, inside_comfy, outfit_name, strip_clothes
from .lc_h3_segment import FPS, PLAN_TYPE, _is_done, _seg_path, left_out_words, project_dir, project_size, take_used, work_dir

NODE_ID = "LCH3Story"
NODE_DISPLAY_NAME = "LC H3 Story (BETA) 🎬"

WORDS_PER_SECOND = 2.5
OVERLAP_FRAMES = 39  # 1.62 s carried over from the shot before on a keep-rolling shot (the tested default)
MIN_SECONDS = 3.0
LINE_LEAD = 0.6  # seconds before a line starts
LINE_TAIL = 0.7  # seconds after it ends
# talking while doing something with the mouth makes H3 lose the lips (Anika "drinking coffee" while she talks: no mouth movement)
_MOUTH_RE = re.compile(r"\b(drink(s|ing)?|drank|sip(s|ping)?|eat(s|ing)?|ate|bit(e|es|ing)|chew(s|ing)?|kiss(es|ing)?|smok(e|es|ing)|"
                       r"yawn(s|ing)?|lick(s|ing)?|blow(s|ing)?)\b", re.I)
DEFAULT_SECONDS = 5.0

FRAMINGS = ["wide shot", "side view", "two-shot", "medium shot", "close-up", "extreme close-up", "over the shoulder",
            "from behind", "custom"]
GROUP_FRAMINGS = {"wide shot", "side view", "two-shot"}
MOVES = {
    "still": "",
    "slow push-in": "Slow push-in on {who}.",
    "slow pull back": "Slow pull back from {who}.",
    "pan": "Slow pan with {who}.",
    "tracking": "Slow tracking shot alongside {who}.",
    "orbit": "Slow orbit around {who}.",
    "handheld": "Handheld camera, slight natural movement.",
}
WHO = ["woman", "man", "girl", "boy", "person", "cat", "dog"]
# "still" on a framed shot; left out when the action talks about the camera itself (BDZ 2026-12-22: it pushed in)
HOLD = "The camera stays locked on a tripod in one fixed frame."
# how tight each framing is: a keep-rolling shot pushes in or pulls back by this
SCALE = {"wide shot": 0, "side view": 1, "two-shot": 1, "from behind": 1, "over the shoulder": 2, "medium shot": 2,
         "close-up": 3, "extreme close-up": 4, "custom": 1}
# framings where a room picture pins H3 to the wide camera position: these get the Place words only
TIGHT = {"medium shot", "close-up", "extreme close-up", "over the shoulder"}

_AT_RE = re.compile(r"\bAt (\d+(?:\.\d+)?) seconds\b", re.I)
_SPEECH_IN_SOUND = re.compile(r"\b(?:speak\w*|talk\w*|voices?|says?|saying|spoken|dialogue|nobody|no one|quoted)\b", re.I)
_QUOTE_RE = re.compile(r"[\"“](.+?)[\"”]", re.DOTALL)

EXAMPLE = {
    "version": 1,
    "project": "parka_test",
    "look": "Cinematic, soft natural light, shallow depth of field.",
    "cast": [{"id": "c1", "name": "Lonecat", "who": "woman",
              "look": "in her twenties with long blonde hair and a parka with a big fur-lined hood", "picture": None, "voice": None}],
    "places": [{"id": "p1", "name": "the cafe", "description": "a small cafe with a big rainy window, warm lamps and wooden tables",
                "sound": "rain on the window, soft cafe chatter", "picture": None, "anchors": []}],
    "shots": [{"id": "s1", "framing": "medium shot", "subject": "Lonecat", "move": "still", "join": "cut", "where": "the cafe",
               "action": "Lonecat sits by the window and watches the raindrops run down the glass.",
               "speaker": "Lonecat", "line": "It never stops raining here.", "after": "She smiles and sips her coffee.", "seconds": ""}],
}


# ------------------------------------------------------------------ small helpers
def snap_frames(seconds: float, minimum: int = 22) -> int:
    """H3 frame counts sit on a 17k + 5 grid."""
    k = max(0, round((seconds * FPS - 5) / 17))
    return max(minimum, 17 * k + 5)


def _words(text) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", str(text or "")))


def _sentence(text) -> str:
    t = re.sub(r"\s+", " ", str(text or "")).strip()
    if not t:
        return ""
    t = t[:1].upper() + t[1:]
    return t if t[-1] in ".!?\"”" else t + "."


def _beat(text: str) -> str:
    """A sentence placed after "At 1.20 seconds, ": lower-case its first word unless it is a name."""
    t = _sentence(text)
    if t.split(" ", 1)[0] in ("He", "She", "They", "The", "A", "An", "His", "Her", "Their", "It", "Both"):
        t = t[:1].lower() + t[1:]
    return t


def _one_clause(text) -> str:
    """A look as one clause: sentence breaks and semicolons inside it become commas."""
    t = re.sub(r"\s*[.;!]+\s+(?=\S)", ", ", str(text or "").strip())
    return re.sub(r"\s+", " ", t).strip(" .;,")


def _clean_line(line) -> str:
    return re.sub(r"\s+", " ", str(line or "")).strip().strip('"“”').strip()


def _line_seconds(line) -> float:
    n = _words(line)
    return n / WORDS_PER_SECOND if n else 0.0


def _rec(shot) -> dict | None:
    """The shot's recorded line (🎙 on the shot card): a clip from Voice Studio that Make locks into the sound."""
    r = shot.get("line_audio") if isinstance(shot, dict) else None
    return r if isinstance(r, dict) and r.get("filename") else None


def _say_seconds(shot, line) -> float:
    """How long the line takes: the recorded clip's real length when there is one, else an estimate from the words."""
    r = _rec(shot)
    if r and line:
        try:
            sec = float(r.get("seconds") or 0)
            if sec > 0:
                return sec
        except (TypeError, ValueError):
            pass
    return _line_seconds(line)


VO = " (V.O.)"  # the speaker dropdown's voiceover pick: "Parka (V.O.)"
# the subject dropdown's empty pick: a shot with no people in it (an establishing shot of the place, a ship in space).
# No cast line, no faces, camera words say nobody is there; only a voiceover can speak (2026-11-07, "Uber run" shot 1)
NOBODY = "nobody"
# body words in a cast look (the look should stop at face and hair when an outfit picture shows the rest)
_BODY_RE = re.compile(r"\b(breasts?|boobs?|chest|cleavage|curv(?:y|es)|figure|body|hips|waist|butt|ass|legs|thighs|abs|"
                      r"busty|petite|athletic|muscular|slim|thin|skinny|chubby|toned|nipples?|naked|nude|topless)\b", re.I)


def _who_says(speaker) -> tuple:
    """(cast name, voiceover?) from the speaker field."""
    s = str(speaker or "").strip()
    return (s[:-len(VO)].strip(), True) if s.endswith(VO) else (s, False)


def _names(story: dict) -> list:
    return [str(c.get("name") or "").strip() for c in story.get("cast", []) if str(c.get("name") or "").strip()]


def _place(story: dict, name) -> dict | None:
    key = str(name or "").strip().lower()
    return next((p for p in story.get("places", []) if str(p.get("name") or "").strip().lower() == key), None) if key else None


def _pic_file(pic) -> str:
    """A picture slot as the path the Reference Assembler reads: input-relative, or absolute for output pictures."""
    if not isinstance(pic, dict):
        return ""
    sub, name = str(pic.get("subfolder") or "").strip("/\\"), str(pic.get("filename") or "")
    if not name:
        return ""
    rel = f"{sub}/{name}" if sub else name
    base = folder_paths.get_output_directory() if pic.get("type") == "output" else folder_paths.get_input_directory()
    if os.path.isabs(name) or not inside_comfy(os.path.join(base, rel)):  # never a file outside ComfyUI's folders
        return ""
    return os.path.join(base, rel) if pic.get("type") == "output" else rel


# ------------------------------------------------------------------ 360 views
VIEW_W, VIEW_H = 1280, 720  # the cut view (16:9, like the Segment's 960 x 544)


def _pic_abs(pic) -> str:
    f = _pic_file(pic)
    return f if not f or os.path.isabs(f) else os.path.join(folder_paths.get_input_directory(), f)


def _shot_view(shot: dict, place: dict | None) -> dict | None:
    """The shot's own camera angle in its place's 360 panorama: {yaw, pitch, fov, behind}, or None. The card's yaw
    counts from the place's `front` (where the wide shot faces in the panorama): 90 = the right side of the room."""
    v = shot.get("view")
    if not (isinstance(v, dict) and v.get("on") and place and _pic_file(place.get("panorama"))):
        return None
    def num(k, d, lo, hi):
        try:
            x = float(v.get(k) if v.get(k) not in (None, "") else d)
        except (TypeError, ValueError):  # text typed in a number box: the default
            x = float(d)
        return max(lo, min(hi, x))

    try:
        front = float((place.get("front") or {}).get("yaw") or 0)
    except (TypeError, ValueError):
        front = 0.0
    yaw = (num("yaw", 0, -360, 360) + front + 180) % 360 - 180
    return {"yaw": round(yaw, 1), "pitch": round(num("pitch", -5, -85, 85), 1),
            "fov": round(num("fov", 60, 10, 150), 1), "behind": str(v.get("behind") or "").strip()}


def cut_view(pano_path: str, yaw: float, pitch: float, fov: float, w: int = VIEW_W, h: int = VIEW_H):
    """A flat view out of an equirectangular panorama (same projection as LC 360 View in MaskMaker)."""
    import numpy as np
    from PIL import Image

    src = np.asarray(Image.open(pano_path).convert("RGB"), dtype=np.float32)
    H, W = src.shape[:2]
    f = (w / 2) / math.tan(math.radians(fov) / 2)
    x, y = np.meshgrid(np.arange(w) - w / 2 + 0.5, np.arange(h) - h / 2 + 0.5)
    d = np.stack([x, -y, np.full_like(x, f)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    p, t = math.radians(pitch), math.radians(yaw)
    rx = np.array([[1, 0, 0], [0, math.cos(p), math.sin(p)], [0, -math.sin(p), math.cos(p)]])  # + pitch looks up
    ry = np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]])
    d = d @ (ry @ rx).T
    u = (np.arctan2(d[..., 0], d[..., 2]) / (2 * np.pi) + 0.5) * W - 0.5
    v = (0.5 - np.arcsin(np.clip(d[..., 1], -1, 1)) / np.pi) * H - 0.5
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = (u - u0)[..., None], (v - v0)[..., None]
    v0c, v1c = np.clip(v0, 0, H - 1), np.clip(v0 + 1, 0, H - 1)
    u0w, u1w = u0 % W, (u0 + 1) % W  # wraps around the seam
    out = (src[v0c, u0w] * (1 - fu) * (1 - fv) + src[v0c, u1w] * fu * (1 - fv)
           + src[v1c, u0w] * (1 - fu) * fv + src[v1c, u1w] * fu * fv)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def _view_path(story: dict, shot: dict, place: dict, v: dict) -> str:
    """The shot's view as a file in <project>/views/, cut once per angle."""
    pano = _pic_abs(place.get("panorama"))
    folder = os.path.join(project_dir(str(story.get("project") or "untitled").strip() or "untitled"), "views")
    sid = re.sub(r"[^A-Za-z0-9_-]", "_", str(shot.get("id") or "shot"))
    out = os.path.join(folder, f"{sid}_{v['yaw']:g}_{v['pitch']:g}_{v['fov']:g}.png")
    if not os.path.exists(out) or (os.path.exists(pano) and os.path.getmtime(pano) > os.path.getmtime(out)):
        os.makedirs(folder, exist_ok=True)
        for old in os.listdir(folder):  # the shot's earlier angles
            if old.startswith(sid + "_"):
                try:
                    os.remove(os.path.join(folder, old))
                except OSError:
                    pass
        cut_view(pano, v["yaw"], v["pitch"], v["fov"]).save(out)
    return out


def room_views_from_360(project: str, place: dict) -> list:
    """🧭 The three other sides of the room, cut from the place's 360 (90, 180 and 270 degrees from where the wide shot
    faces), saved as pictures in input/lc_h3_refs/<project>/ -> picture slots for the place's room_views."""
    pano = _pic_abs(place.get("panorama"))
    if not pano or not os.path.isfile(pano):
        raise ValueError("Add the place's 🌐 360 first.")
    fr = place.get("front") or {}
    try:
        yaw0 = float(fr.get("yaw") or 0)
        pitch = float(fr.get("pitch") if fr.get("pitch") not in (None, "") else -1)
        fov = min(90.0, float(fr.get("fov") or 80))
    except (TypeError, ValueError):
        yaw0, pitch, fov = 0.0, -1.0, 80.0
    safe = re.sub(r"[^A-Za-z0-9 _.-]", "_", str(project or "story"))
    sub = "lc_h3_refs/" + (safe if safe.replace(" ", "").replace(".", "") else "story")
    folder = os.path.join(folder_paths.get_input_directory(), sub)
    os.makedirs(folder, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_-]", "_", str(place.get("name") or "place").strip()) or "place"
    out = []
    for turn in (90, 180, 270):
        name = f"{stem}_angle_{turn}.png"
        cut_view(pano, (yaw0 + turn + 180) % 360 - 180, pitch, fov).save(os.path.join(folder, name))
        out.append({"type": "input", "subfolder": sub, "filename": name})
    return out


def _is_pano_pic(place: dict) -> bool:
    """The place's own picture is a 360 panorama (no picture, the panorama file itself, or a 2:1 image)."""
    pic = place.get("picture")
    f = _pic_file(pic)
    if not f:
        return True
    if f == _pic_file(place.get("panorama")):
        return True
    try:
        from PIL import Image

        with Image.open(_pic_abs(pic)) as im:
            w, h = im.size
        return h > 0 and abs(w / h - 2.0) < 0.05
    except Exception:
        return False


def checked_people(shot: dict, names: list) -> list | None:
    """The cast checked on the shot card, in cast order ([] = an empty shot). None: a card from before the checks, where
    the subject and the names in the action decide."""
    raw = shot.get("people")
    if not isinstance(raw, list) or isinstance(shot.get("listen"), dict):
        return None
    here = [n for n in names if n in raw]
    return here if here or not raw else None  # everyone checked has left the cast: the old way


def with_people(story: dict) -> dict:
    """The checks written as the subject everything else reads: nobody, one person, or everyone (= the ones checked). An
    over-the-shoulder shot of two keeps one: who faces the camera."""
    names = _names(story)
    shots = []
    for s in story.get("shots") or []:
        here = checked_people(s, names) if isinstance(s, dict) else None
        if here is not None:
            if len(here) < 2:
                subject = here[0] if here else NOBODY
            elif s.get("framing") == "over the shoulder":
                said = " ".join(str(s.get(k) or "") for k in ("action", "after"))
                talks = _who_says(s.get("speaker"))[0]
                subject = (s.get("subject") if s.get("subject") in here else talks if talks in here
                           else next((n for n in here if re.search(rf"\b{re.escape(n)}\b", said, re.I)), here[0]))
            else:
                subject = "everyone"
            s = {**s, "people": here, "subject": subject}
        shots.append(s)
    return {**story, "shots": shots}


def _with_auto_views(story: dict) -> dict:
    """Every cut gets a background: a close cut with no 🌐 angle of its own, in a place with a 360 panorama, gets one.
    Across from a person who already has an angle (two people at a table) it is the reverse angle (+180), else the way
    the wide shot faces. Coffee Date 2026-10-29: Nova's close-up had a background and held the café; Anika's had none
    and H3 put her in a room it made up."""
    shots = [s for s in story.get("shots", []) if isinstance(s, dict)]
    if not shots:
        return story
    story = {**story, "shots": [dict(s) for s in story.get("shots", [])]}
    shots = [s for s in story["shots"] if isinstance(s, dict)]
    where_now = ""
    wheres = []
    for s in shots:
        where_now = str(s.get("where") or "").strip() or where_now or (story.get("places") or [{}])[0].get("name", "")
        wheres.append(where_now)
    for i, s in enumerate(shots):
        place = _place(story, wheres[i])
        if _shot_view(s, place) or not (place and _pic_file(place.get("panorama"))) or any(_pic_file(x) for x in place.get("room_views") or []):
            continue
        if (s.get("framing") or "wide shot") not in TIGHT:
            # a wide cut whose place picture is itself a 360 panorama gets the front view, flat: H3 copied the panorama's
            # curve and only the feel of the place ("parka girl street fight" 2026-11-16, fisheye street)
            if _is_pano_pic(place) and not (i > 0 and s.get("join") == "roll" and _same_camera(shots[i - 1], s)):
                fr = place.get("front") or {}
                try:
                    fov = min(90.0, float(fr.get("fov") or 80))
                    pitch = float(fr.get("pitch") if fr.get("pitch") not in (None, "") else -1)
                except (TypeError, ValueError):
                    fov, pitch = 80.0, -1.0
                s["view"] = {"yaw": 0, "pitch": pitch, "fov": fov, "on": True, "behind": "", "auto": True, "wide": True}
            continue
        if i > 0 and s.get("join") == "roll" and _same_camera(shots[i - 1], s):
            continue  # a roll carries on from the frames before it
        other = next((o for k, o in enumerate(shots) if wheres[k] == wheres[i] and (o.get("subject") or "everyone") != (s.get("subject") or "everyone")
                      and isinstance(o.get("view"), dict) and o["view"].get("on") and not o["view"].get("wide")), None)
        if other:
            v = other["view"]
            try:
                yaw0 = float(v.get("yaw") or 0)
            except (TypeError, ValueError):
                yaw0 = 0.0
            s["view"] = {"yaw": (yaw0 + 360) % 360 - 180, "pitch": v.get("pitch", -1), "fov": v.get("fov", 55),
                         "on": True, "behind": "", "auto": True}
        else:
            s["view"] = {"yaw": 0, "pitch": -1, "fov": 55, "on": True, "behind": "", "auto": True}
    return story


ROLL_LOCKED = ("framing", "where", "view", "start", "boxes", "outfit", "loras")  # greyed out on a keep-rolling card (who it is on stays open: people can walk in)


def inherit_rolls(story: dict) -> dict:
    """Keep rolling carries the camera straight on from the shot before: the framing, the place, the 🌐 angle and the
    clothes come from the cut that started the run (who it is on stays the card's own: someone can walk in), and there is no start frame or blocking of its own
    (the opening frames are the shot before's last 1.6 s). Only the action, the line, the camera move, the length and
    the end frame are the card's own. Before this, a roll into a new framing was quietly made as a cut, and the story
    writer kept writing them ("Uber run" shot 2: wide -> medium + tracking, 2026-11-07)."""
    out, src = [], None
    for k, s in enumerate(story.get("shots") or []):
        if isinstance(s, dict) and k and s.get("join") == "roll" and src is not None:
            s = {**s, "framing": src.get("framing"), "view": src.get("view"),
                 "where": "", "start": None, "boxes": [], "outfit": {},  # where "" = the place of the shot before
                 "loras": src.get("loras") or []}  # the cut's LoRAs: a new LoRA mid-roll would jump at the join
        elif isinstance(s, dict):
            src = s
        out.append(s)
    return {**story, "shots": out}


def shot_label(shots: list, i: int) -> str:
    """The number shot i (from 1) goes by on screen: a listener's shot is 13a, so the shots after it keep theirs."""
    ear = [k > 0 and isinstance(s, dict) and bool(s.get("listen")) for k, s in enumerate(shots[:i])]
    return f"{ear.count(False)}{'a' if ear and ear[-1] else ''}"


def inherit_listens(story: dict, max_s: float = 20.0) -> dict:
    """👂 A listener's card follows its speaker's shot: the same recorded line at the same second (heard, not said by
    them), the same place and length, so the movie can cut to them in the middle of the line. shot["listen"] = {"of":
    the speaker's shot id, "cut": seconds into the line ("" = auto), "side": where the speaker sits in the picture}.
    A card that lost its speaker's shot keeps "_listen_lost" for the warning."""
    out, names = [], _names(story)
    shots = [dict(s) if isinstance(s, dict) else s for s in story.get("shots") or []]
    for k, s in enumerate(shots):
        li = s.get("listen") if isinstance(s, dict) else None
        if not isinstance(li, dict):
            out.append(s)
            continue
        up = shots[k - 1] if k and isinstance(shots[k - 1], dict) else {}
        who, vo = _who_says(up.get("speaker"))
        if up.get("id") != li.get("of") or isinstance(up.get("listen"), dict) or not _rec(up) or not _clean_line(up.get("line")) or vo \
                or who not in names or s.get("subject") not in names or s.get("subject") == who:
            out.append({**s, "_listen_lost": True})
            continue
        sec = _say_seconds(up, _clean_line(up.get("line")))
        try:
            cut = float(li.get("cut"))
        except (TypeError, ValueError):
            cut = 0.4 * sec
        edge = min(1.0, sec / 2)  # under a second on either side reads as a glitch
        out.append({**s, "join": "cut", "where": "", "speaker": who + VO, "line": up.get("line"), "line_audio": up.get("line_audio"),
                    "seconds": f"{_shot_seconds(up, max_s)[0]:g}", "_listen": {"cut": round(min(max(cut, edge), sec - edge), 2), "who": who},
                    "sides": {who: li["side"], s["subject"]: "left" if li["side"] == "right" else "right"} if li.get("side") in ("left", "right") else {}})
    return {**story, "shots": out}


def speaker_side(project: str, shot_id: str) -> str:
    """"left" or "right": where the person who talks is in the speaker's finished shot, or "" (not made, or nobody to tell
    apart). With two faces the talking one is whose mouth moves most."""
    import numpy as np

    from . import lc_h3_segment as seg

    folder = seg.project_dir(project)
    try:
        with open(os.path.join(folder, "plan.json"), encoding="utf-8") as f:
            shots = json.load(f).get("shots") or []
    except (OSError, ValueError):
        return ""
    k = next((int(s["index"]) for s in shots if s.get("shot_id") == shot_id), 0)
    if not k or not seg._is_done(folder, k):
        return ""
    meta = _take_meta(folder, k)
    if meta.get("shot_id") != shot_id:
        return ""
    fr = (seg._read_mp4_frames(seg._seg_path(folder, k, ".mp4"), meta["width"], meta["height"]) * 255).round().byte().numpy()
    w, seen, was = fr.shape[2], {"left": [], "right": []}, {}
    for j in range(len(fr) // 5, len(fr) * 4 // 5, 3):
        for x0, y0, x1, y1 in seg._any_faces(fr[j]):
            side = "left" if (x0 + x1) / 2 < w / 2 else "right"
            a, b, c, d = [int(max(0, v)) for v in (y0 + 0.62 * (y1 - y0), y1, x0 + 0.2 * (x1 - x0), x1 - 0.2 * (x1 - x0))]
            mouth = fr[j, a:b, c:d].astype(np.float32).mean(-1)
            if mouth.size < 40:
                continue
            m = mouth[np.linspace(0, mouth.shape[0] - 1, 12).astype(int)][:, np.linspace(0, mouth.shape[1] - 1, 16).astype(int)]
            seen[side].append(float(np.abs(m - was[side]).mean()) if side in was else 0.0)
            was[side] = m
    left, right = seen["left"], seen["right"]
    if len(left) < 4 and len(right) < 4:
        return ""
    if len(left) < 4 or len(right) < 4:
        return "right" if len(right) > len(left) else "left"
    a, b = float(np.median(left[1:])), float(np.median(right[1:]))
    return "" if max(a, b) < 1.25 * min(a, b) else "left" if a > b else "right"


def shot_loras(shot: dict) -> list:
    """The shot's own LoRAs ([{lora, strength}]), on top of the base LoRAs the pipe's model already has. Only for that
    shot: the next cut starts from the base model again. Any LoRA (style, motion, character, adult)."""
    out = []
    for x in (shot.get("loras") if isinstance(shot, dict) else None) or []:
        name = str((x or {}).get("lora") or "").strip()
        try:
            st = float((x or {}).get("strength", 1.0))
        except (TypeError, ValueError):
            st = 1.0
        if name and st:
            out.append({"lora": name, "strength": round(st, 3)})
    return out


def _has_lora(name: str) -> bool:
    from .lc_h3_project_io import _has_lora as has

    return has(name)


def cut_views(story: dict) -> list:
    """[(shot, place, view, file)] for every shot with a 🌐 angle; the files land in <project>/views/ (ready for any
    image workflow that makes the shot's start frame)."""
    story = _with_auto_views(inherit_rolls(story))
    out, where_now = [], ""
    for shot in story.get("shots", []):
        if not isinstance(shot, dict):
            continue
        where_now = str(shot.get("where") or "").strip() or where_now or (story.get("places") or [{}])[0].get("name", "")
        place = _place(story, where_now)
        v = _shot_view(shot, place)
        if not v:
            continue
        try:
            out.append((shot, place, v, _view_path(story, shot, place, v)))
        except Exception as exc:
            print(f"[LC H3] Story: could not cut the 360 view for shot {shot.get('id')} ({exc}).")
    return out


def _view_name(place: dict, shot: dict) -> str:
    return f"{str(place.get('name') or 'place').strip()} view {shot.get('id')}"


# ------------------------------------------------------------------ one shot -> its text
def _across(shot: dict, names: list, who: str) -> str:
    """The other person of a two-shot or an over-the-shoulder shot: who speaks to them, else who the shot names, else the
    next cast card. The next card alone put Parka's back in a shot of Nova talking to Daniel (2026-12-24, 2 of 2)."""
    speaker = _who_says(shot.get("speaker"))[0]
    said = " ".join(str(shot.get(k) or "") for k in ("action", "after", "line"))
    here = checked_people(shot, names)
    if here is not None:
        names = here
        if speaker not in here:
            speaker = ""
    if speaker in names and speaker != who:
        return speaker
    rest = [n for n in names if n != who]
    return next((n for n in rest if re.search(rf"\b{re.escape(n)}\b", said, re.I)), rest[0] if rest else "")


def _framing(shot: dict, names: list) -> tuple:
    """(camera words, who the shot is on): 'a close-up of Nova's face and shoulders, ...'."""
    kind = shot.get("framing") or "wide shot"
    if shot.get("subject") == NOBODY:
        if kind == "custom":
            return "", "the scene"
        size = {"two-shot": "wide shot", "over the shoulder": "wide shot", "from behind": "wide shot"}.get(kind, kind)
        return f"{'an' if size[:1] in 'aeiou' else 'a'} {size} of the scene, with no people in it", "the scene"
    who = shot.get("subject") if shot.get("subject") in names else "everyone"
    if who == "everyone" and len(names) == 1:
        who = names[0]
    checked = checked_people(shot, names) or []
    text = " ".join(str(shot.get(k) or "") for k in ("action", "speaker", "after"))
    here = [n for n in names if re.search(rf"\b{re.escape(n)}\b", text, re.I)] or names
    group = "both of them" if len(here) == 2 else "all of them" if len(here) > 2 else (here[0] if here else "the scene")
    if who == "everyone":
        subj, focus = group, group
        if len(checked) > 1:  # by name: "all of them" says nothing about who
            subj = focus = ", ".join(checked[:-1]) + " and " + checked[-1]
    else:
        subj, focus = who, who
    other = _across(shot, names, who) or "the other person"
    words = {
        "wide shot": f"a wide shot of {subj}",
        "side view": f"a side view of {subj}",
        "two-shot": f"a two-shot of {subj}" + ("" if who == "everyone" else f" and {other}") + ", framed from the waist up",
        "medium shot": f"a medium shot of {subj}, framed from the waist up",
        "close-up": f"a close-up of {subj}'s head and shoulders, both shoulders in the frame and clear space above the head",  # "from the chest up" framed her chest (Coffee Date)
        "extreme close-up": f"an extreme close-up of {subj}'s face",
        "over the shoulder": f"an over-the-shoulder shot from behind {other}, looking at {subj}",
        "from behind": f"a shot from behind {subj}",
        "custom": "",
    }.get(kind, f"a wide shot of {subj}")
    if len(checked) > 1 and who == "everyone":
        words = {"close-up": f"a close-up of {subj}, their heads and shoulders in the frame and clear space above their heads",
                 "extreme close-up": f"an extreme close-up of the faces of {subj}"}.get(kind, words)
    elif len(checked) == 1 and kind == "two-shot":
        words = f"a medium shot of {subj}, framed from the waist up"  # nobody else is checked
    return words, focus


def _auto_beats(shot: dict, span: float, names: list) -> list:
    """(time, text) beats from the plain fields: the action spread over the time before the line, the line, then
    what happens after it."""
    action = []
    for s in re.split(r"(?<=[.!?])\s+", str(shot.get("action") or "").strip()):
        if not s.strip():
            continue
        if action and s[:1].islower():  # "Anika, still seated. leans forward": one beat, or "leans forward" had no one doing it
            action[-1] = action[-1].rstrip(".!? ") + ", " + s
        else:
            action.append(s)
    line = _clean_line(shot.get("line"))
    after = str(shot.get("after") or "").strip()
    speaker, vo = _who_says(shot.get("speaker"))
    speaker = speaker or (names[0] if len(names) == 1 else "")
    say_s = _say_seconds(shot, line)
    beats = []
    if line and not vo:  # a voiceover comes from off screen: the lips stay closed, so a drink can go on
        # mouth actions (drinking, eating ...) and a line in one shot: H3 had her drink right through the line even with
        # the drinking moved after it (Coffee Date take 4), so the drinks stay down for the whole shot
        mouth = [a for a in action if _MOUTH_RE.search(a)]
        if mouth:
            # an action H3 can do, not a "don't": "nobody drinks" still had her drinking (the place anchor shows a raised cup)
            who = [n for n in names if any(re.search(rf"\b{re.escape(n)}\b", a, re.I) for a in mouth)] or ([speaker] if speaker else [])
            who_s = " and ".join(who) if who else "Everyone"
            food = re.search(r"\b(eat|ate|bite|chew)", " ".join(mouth), re.I)
            action = [f"{who_s} {'put' if len(who) != 1 else 'puts'} {'the food' if food else ('their cups' if len(who) != 1 else 'the cup')} "
                      "down on the table and rest their hands."] + [a for a in action if a not in mouth]
    t_line = min(LINE_LEAD, span * 0.25) if action else 0.3
    if not line:
        t_line = span  # no line: the action fills the shot
    if action:
        step = max(0.6, (t_line if line else span - 0.6) / len(action))
        for k, a in enumerate(action):
            beats.append((round(k * step, 2), _beat(a)))
    if shot.get("_hearers"):
        beats[:1] = [(0.0, shot["_hearers"] + (" " + beats[0][1][:1].upper() + beats[0][1][1:] if beats else ""))]
    if line:
        t_line = max(t_line, beats[-1][0] + 0.6) if action else t_line
        kind = f", in a {shot['_vo_kind']}'s voice" if shot.get("_vo_kind") else ""
        # MiniMax's guide: "says in an off-screen voiceover", then the lips stay closed (Segment adds that sentence)
        beats.append((round(t_line, 2), f"{speaker or 'Someone'} says{' in an off-screen voiceover' + kind if vo else ''}: \"{line}\""))
    if after:
        t_after = (t_line + say_s + 0.3) if line else (beats[-1][0] + 0.8 if beats else 0.0)
        beats.append((round(min(t_after, max(0.0, span - 0.4)), 2), _beat(after)))
    elif line and t_line + say_s + 0.3 < span - 0.3:
        # time left after the line: H3 filled it by saying the line again (Coffee Date 2026-10-29, Nova)
        # said as closed lips: H3 spoke "Nobody says anything more" out loud (BDZ 2026-12-22, 2 of 4 shots)
        beats.append((round(t_line + say_s + 0.3, 2), "The voiceover ends and the moment holds in silence." if vo else
                      f"{speaker + chr(39) + 's' if speaker else 'Their'} lips close and stay closed, and the moment holds in silence."))
    if not beats:
        beats.append((0.0, "The moment holds: small natural movement only."))
    return beats


_VO_VOICE = re.compile(r", in a (?:woman|man|girl|boy)'s voice(?=:)")


def _vo_kind(shot: dict, style: str, cast: list) -> str:
    """Whose kind of voice a voiceover is, when the shot doesn't describe who speaks: H3 only had a name, and Parka's
    "Cut!" came out as a man (Oh Come On shot 22, 2026-12-25). A recorded line is heard as it is."""
    who, vo = _who_says(shot.get("speaker"))
    kind = next((c.get("who") for c in cast or [] if isinstance(c, dict) and str(c.get("name") or "").strip() == who), "")
    return kind if vo and not _rec(shot) and kind in ("woman", "man", "girl", "boy") and f"{who}: " not in str(style or "") else ""


_HEARS = r"[^.\n]*? listens?, (?:her|his|their) lips closed[^.\n]*\. "
_HEARS_ALONE = re.compile(r"At \d+\.\d+ seconds, " + _HEARS + r"(?=At \d)")
_HEARS_FIRST = re.compile(r"(?<= seconds, )" + _HEARS)


def _vo_plain(prompt) -> str:
    """A shot's text without what a voiceover adds by itself: a take made before that was added is not "changed"."""
    text = _HEARS_FIRST.sub("", _HEARS_ALONE.sub("", _VO_VOICE.sub("", str(prompt or ""))))
    return re.sub(r"(?<= seconds, )[a-z]", lambda m: m.group(0).upper(), text)  # the beat after it got a capital


def _hearers(shot: dict, here, names: list, cast: list) -> str:
    """Someone off screen talks: the people in the picture listen with their lips closed. H3 gave Parka's recorded line to
    Nova, who turned around and mouthed it (Oh Come On shot 22, 2026-12-25); the 👂 card always said it and held."""
    who, vo = _who_says(shot.get("speaker"))
    said = " ".join(str(shot.get(k) or "") for k in ("action", "after"))
    if not vo or not _clean_line(shot.get("line")) or shot.get("subject") == NOBODY or shot.get("_listen") \
            or re.search(r"\blips\b|\blisten", said, re.I):
        return ""
    seen = list(here) if here else [shot["subject"]] if shot.get("subject") in names else \
        [n for n in names if re.search(rf"\b{re.escape(n)}\b", said, re.I)]
    if not seen or who in seen:  # their own voiceover: the guide's sentence about the speaker's lips covers it
        return ""
    if len(seen) == 1:
        kind = next((c.get("who") for c in cast or [] if isinstance(c, dict) and str(c.get("name") or "").strip() == seen[0]), "")
        their = "her" if kind in ("woman", "girl") else "his" if kind in ("man", "boy") else "their"
        return f"{seen[0]} listens, {their} lips closed."
    text = f"{', '.join(seen[:-1])} and {seen[-1]} listen, their lips closed"
    if shot.get("framing") == "over the shoulder" and shot.get("subject") in seen and len(seen) == 2:
        text += f", and {next(n for n in seen if n != shot['subject'])} stays turned to {shot['subject']}"
    return text + "."


def _typed_beats(text: str) -> list:
    """(time, text) beats from an action written as "At 0.00 seconds, ... At 2.10 seconds, ..."."""
    marks = list(_AT_RE.finditer(text))
    out = []
    for k, m in enumerate(marks):
        end = marks[k + 1].start() if k + 1 < len(marks) else len(text)
        body = text[m.end():end].strip().lstrip(",").strip()
        if body:
            out.append((float(m.group(1)), body))
    return out


def _shot_seconds(shot: dict, max_s: float) -> tuple:
    """(seconds, warnings) for one shot: the number you typed wins; auto fits the line and the action."""
    warn = []
    line_need = _say_seconds(shot, _clean_line(shot.get("line"))) + 1.2 if _clean_line(shot.get("line")) else 0.0
    typed = _typed_beats(str(shot.get("action") or ""))
    raw = str(shot.get("seconds") or "").strip().lower().rstrip("s").strip()
    if raw and raw != "auto":
        try:
            sec = float(raw)
        except ValueError:
            warn.append(f"⚠️ \"{shot.get('seconds')}\" is not a length, using auto.")
            sec = None
    else:
        sec = None
    if sec is None:
        acts = _words(shot.get("action")) + _words(shot.get("after"))
        if line_need:
            # a talking shot is as long as the line plus a breath either side: the old padding (1.2 s before, 1.2 s
            # after and more per word of action) left long silences between lines (Coffee Date: 34 s for a 25 s scene)
            say = _say_seconds(shot, _clean_line(shot.get("line")))
            sec = max(MIN_SECONDS, LINE_LEAD + say + LINE_TAIL + (1.2 if str(shot.get("after") or "").strip() else 0.0))
        else:
            sec = max(DEFAULT_SECONDS, 0.08 * acts + 1.2)
        if typed:
            sec = max(sec, max(t for t, _ in typed) + 1.0)
        # a line longer than one part is said over several parts (build_plan), never cut off at max_shot_seconds
        sec = max(min(sec, max_s), LINE_LEAD + _say_seconds(shot, _clean_line(shot.get("line"))) + LINE_TAIL) if line_need and not _rec(shot) \
            else min(sec, max_s)
    else:
        if sec < MIN_SECONDS:
            warn.append(f"⚠️ {sec:g} s is too short for H3, made at {MIN_SECONDS:g} s.")
            sec = MIN_SECONDS
        if line_need and sec < line_need:
            warn.append(f"⚠️ The line needs about {line_need:.1f} s, so the shot is stretched from {sec:g} s to fit it.")
            sec = line_need
    if _rec(shot) and line_need and LINE_LEAD + line_need - 1.2 > max_s + 0.05:
        rec_s = line_need - 1.2
        warn.append(f"🛑 The recorded line is {rec_s:.1f} s and a shot is {max_s:g} s at most: the end is cut off. "
                    + (f"Set max_shot_seconds to {math.ceil(rec_s + LINE_LEAD)}, or split" if rec_s + LINE_LEAD <= 60 else "Split")
                    + " the recording over two shots.")
    return round(sec, 2), warn


def _transition(prev: dict, shot: dict, names: list) -> tuple:
    """A keep-rolling shot that changes framing, with the card's move on still: a slow move spelled out from the old
    framing to the new one (a Camera line that only names the new framing left it on the wide shot: Coffee Date; "large
    amplitude" made it lunge, with exposure flashes). Returns (sentence, warning)."""
    a, fa = _framing(prev, names)
    b, fb = _framing(shot, names)
    if not a or not b or a == b or _same_camera(prev, shot):
        return "", ""
    sa, sb = SCALE.get(prev.get("framing") or "wide shot", 0), SCALE.get(shot.get("framing") or "wide shot", 0)
    if sb > sa or (sb == sa and fa not in names and fb in names):  # both of them -> one of them is tighter too
        verb = "Slow push-in"
    elif sb < sa:
        verb = "Slow pull back"
    else:
        verb = "Slow camera move"
    return f"{verb} from {a} to {b}.", KEEP_ROLLING_WARN


# Coffee Date 2026-10-28: every keep-rolling shot that changed framing broke (H3 cut by itself, into a room it made up)
KEEP_ROLLING_WARN = ("⚠️ Keeps rolling into a different framing: H3 usually makes its own cut here, into a room it invents. "
                     "A keep-rolling shot gets no pictures: no faces, no room picture and no anchor. Make this a ✂ cut "
                     "(it gets the faces and the room, plus the anchor when two or more people are in it), or keep the framing of the "
                     "shot before.")


_SIT_RE = re.compile(r"\b(sit|sits|sitting|sat|seated)\b", re.I)
_UP_RE = re.compile(r"\b(stand|stands|standing|stood|gets? up|got up|walks?|walking|rises?|leaves?)\b", re.I)


_SEAT_RE = re.compile(r"\b((?:in|on|at)\s+(?:a|an|the|her|his|their|its|one|this|that)\s+(?!(?:sound|sight|thought|news|mention|moment|end|same time)\b)[^.,;]*?)(?=\s+(?:and|while|as|with|who|then)\b|[.,;!?]|$)", re.I)


def _seat(sent: str) -> str:
    """'sit across from each other in a booth by the window' -> 'in a booth by the window'."""
    m = _SIT_RE.search(sent)
    m = _SEAT_RE.search(sent, m.end()) if m else None
    return m.group(1).strip() if m else ""


def _seated(shots: list, shot: dict, where: str, story: dict) -> str:
    """A close cut on one person who sits somewhere in this place's shots, and doesn't stand up in this one: a close-up
    gets no room picture, so without the word H3 stood her up (Coffee Date: Anika, take 5)."""
    who = shot.get("subject")
    if (shot.get("framing") or "wide shot") not in TIGHT or who not in _names(story):  # NOBODY is never a cast name
        return ""
    if _UP_RE.search(str(shot.get("action") or "")):
        return ""
    here = [s for s in shots if not str(s.get("where") or "").strip() or str(s.get("where")).strip() == where]
    # this shot's own seat first, then the other shots of the place
    text = " ".join(str(s.get(k) or "") for s in [shot] + here for k in ("action", "after"))
    return next((q for sent in re.split(r"(?<=[.!?])\s+", text) if re.search(rf"\b{re.escape(who)}\b", sent, re.I) for q in [_seat(sent)] if q), "")


def _same_camera(prev: dict, shot: dict) -> bool:
    """A keep-rolling shot only rolls when the camera really carries on: the same framing, and on a tight framing the
    same person too. Anything else is made as a cut (Coffee Date 2026-10-28: every roll into a new framing made H3 cut
    by itself into a room it invented, right after the join)."""
    if (prev.get("framing") or "wide shot") != (shot.get("framing") or "wide shot"):
        return False
    if str(prev.get("where") or "").strip() and str(shot.get("where") or "").strip() and prev.get("where") != shot.get("where"):
        return False
    # who it is on may change (someone walks in): a keep-rolling card locks the framing and place, the people are yours
    return True


def _shot_text(story: dict, shot: dict, place: dict | None, span: float, offset: float, names: list,
               frame_shot: dict | None = None, prev: dict | None = None) -> tuple:
    """(action text for Segment, warnings) for one segment of a shot. span = the new seconds this segment adds,
    offset = where its own clock starts (the carried-over overlap on a keep-rolling segment), prev = the shot before
    when this one keeps rolling into it."""
    warn = []
    lines = []
    if place:
        desc = str(place.get("description") or "").strip()
        nm = str(place.get("name") or "").strip()
        lines.append(f"Place: {_sentence(desc or nm)[:-1] if (desc or nm) else ''}".rstrip() + ".")
    cam, focus = _framing(frame_shot or shot, names)  # a part of a long shot keeps the whole shot's framing
    behind = ""
    if cam and (frame_shot or shot).get("framing") == "over the shoulder":
        behind = _behind_words(story, {**(frame_shot or shot), "_worn": shot.get("_worn"), "_seated": shot.get("_seated")}, names)
        cam += behind
    if cam and shot.get("_seated") and not behind:
        cam += f", {focus} sitting {shot['_seated']}"
    two = focus == "both of them" or (len(checked_people(frame_shot or shot, names) or []) == 2 and focus not in names)
    if cam and two and (frame_shot or shot).get("framing") in ("side view", "two-shot") and not re.search(
            r"\b(look\w*|gaz\w+|star(?:e|es|ing)|watch\w*|glanc\w+|eyes?|fac(?:e|es|ing)|turn\w*|camera)\b", str(shot.get("action") or ""), re.I):
        cam += ", their eyes on each other"
    move = MOVES.get(shot.get("move") or "still", "").format(who=focus)
    # one camera move per shot: the card's own move wins; on still, a keep-rolling framing change is spelled out
    trans, tw = _transition(prev, frame_shot or shot, names) if prev else ("", "")
    if move:
        trans = ""
    if tw:
        warn.append(tw)
    if prev and not move and _same_camera(prev, frame_shot or shot):
        # a roll carries the camera on: naming a person here read as a push-in onto them
        lines.append(f"Camera: The camera holds the same {(frame_shot or shot).get('framing') or 'wide shot'} as the moment before, "
                     "with no camera move.")
    elif trans:
        lines.append("Camera: " + trans)
    elif cam or move:
        view = _shot_view(frame_shot or shot, place)
        if cam and view and view["behind"]:
            cam += f", with {_one_clause(view['behind'])} behind {focus}"
        elif cam and place and place.get("close_view") and str(place.get("description") or "").strip():
            # a close view's background said in words too: H3 follows words over pictures
            cam += f", with {_one_clause(place['description'])} behind {focus}"
        if cam and (shot.get("move") or "still") == "still" and not re.search(r"\bcamera\b", str(shot.get("action") or ""), re.I):
            move = HOLD
        lines.append(("Camera: " + (cam[:1].upper() + cam[1:] + "." if cam else "") + (" " + move if move else "")).strip())
    typed = _typed_beats(str(shot.get("action") or ""))
    beats = typed or _auto_beats(shot, span, names)
    if typed:
        last = max(t for t, _ in typed)
        if last > span - 0.3 and last > 0:
            warn.append(f"⚠️ The beats run to {last:.2f} s but the shot is {span:.2f} s: squeezed to fit.")
            k = (span - 0.3) / last
            beats = [(round(t * k, 2), b) for t, b in typed]
    body = " ".join(f"At {t + offset:.2f} seconds, {b}" for t, b in beats)
    has_line = bool(_QUOTE_RE.search(body))
    # Segment moves the Sound line into H3's overall_soundscape section
    ambience = str((place or {}).get("sound") or "").strip()
    # 2026-11-03 A/B, same seed: "nobody speaks except the quoted lines" in a place's sound made H3 talk in a silent shot (French,
    # then English); without it, silence. The H3 prompt box on the card shows what is sent, and can be edited.
    kept = [c for c in re.split(r"\s*,\s*", ambience) if c and not _SPEECH_IN_SOUND.search(c)]
    ambience = _sentence(", ".join(kept) or "quiet natural ambience")
    sound = f"Sound: {ambience} " + ("The only voice is the quoted line." if has_line else "Nobody speaks.")
    head = "\n".join(lines)
    return (f"{head}\n\n{body}\n{sound}" if head else f"{body}\n{sound}"), warn


def _quote_s(beat: str) -> float:
    """About how long the quoted words in a beat take to say."""
    return sum(_line_seconds(q) for q in _QUOTE_RE.findall(beat))


def _split_line(t: float, beat: str, room: float) -> list:
    """One beat whose line is too long for a part -> several, cut between sentences (else at a comma, else between
    words), each with the speaker's name so H3 knows who carries on."""
    m = _QUOTE_RE.search(beat)
    if not m:
        return [(t, beat)]
    bits = []
    for sentence in re.split(r"(?<=[.!?…])\s+", m.group(1).strip()):
        if _line_seconds(sentence) <= room:
            bits.append(sentence)
            continue
        for clause in re.split(r"(?<=[,;:])\s+", sentence):
            words = clause.split()
            n = math.ceil(len(words) / max(1, int(room * WORDS_PER_SECOND)))  # even pieces: no last word left on its own
            bits += [" ".join(words[k * len(words) // n:(k + 1) * len(words) // n]) for k in range(n)]
    says = []
    for b in bits:  # as much as fits in each
        if says and _line_seconds(says[-1] + " " + b) <= room:
            says[-1] += " " + b
        else:
            says.append(b)
    if len(says) < 2:
        return [(t, beat)]
    head = beat[:m.start()]
    who = re.search(r"([A-Z][\w'-]*(?: [a-z][\w'-]*)?) says( in an off-screen voiceover(?:, in a \w+'s voice(?=:))?)?\b", head)
    again = f"{who.group(1)} says{who.group(2) or ''}: " if who else head
    out = []
    for k, w in enumerate(says):
        out.append((round(t, 2), (head if k == 0 else again) + f'"{w}"' + (beat[m.end():] if k == len(says) - 1 else "")))
        t += _line_seconds(w) + 0.2
    return out


def _split_beats(beats: list, total: float, part_s: float, ovl_s: float, recorded: bool = False) -> list:
    """A shot longer than max_shot_seconds: [(start, end, beats)] parts. A line that would run over the end of a part
    starts the next one instead, and a line longer than a part is said over several. A recorded line stays whole."""
    beats, parts, start = list(beats), [], 0.0
    later = part_s - ovl_s  # what a part after the first adds
    room = max(later - MIN_SECONDS - LINE_TAIL, later * 0.5)

    def split(k):
        """Beat k said over several; the pauses between them push everything after it (and the end) back."""
        nonlocal beats, total
        t, b = beats[k]
        new = _split_line(t, b, room)
        more = new[-1][0] + _quote_s(new[-1][1]) - t - _quote_s(b)
        beats = beats[:k] + new + [(round(t2 + more, 2), b2) for t2, b2 in beats[k + 1:]]
        total = round(max(total + more, new[-1][0] + _quote_s(new[-1][1]) + LINE_TAIL), 2)
        return len(new) > 1

    if not recorded:
        for k in range(len(beats) - 1, -1, -1):
            if _quote_s(beats[k][1]) > later - LINE_TAIL - 0.3:
                split(k)
    while start < total - 0.05:
        end = min(total, start + (part_s if not parts else later))
        k = -1 if recorded else next((k for k, (t, b) in enumerate(beats) if start <= t < end and _quote_s(b) and t + _quote_s(b) > end + 0.05), -1)
        if k >= 0:
            at = beats[k][0] - 0.2
            if at - start + (ovl_s if parts else 0.0) >= MIN_SECONDS:  # a rolling part is longer by what it carries over
                end = round(at, 2)
            elif split(k):
                continue
        parts.append([start, end, []])
        start = end
    for t, b in beats:
        part = next((p for p in parts if p[0] <= t < p[1]), parts[-1])
        part[2].append((round(t - part[0], 2), b))
    return parts


def _namer(story: dict):
    """How a signature names a file: the project's own copies go by the name they were copied from."""
    from .lc_h3_project_files import origin

    folder = project_dir(str(story.get("project") or "untitled"))
    return lambda f: origin(folder, f)


def _sig(story: dict, seg: dict, shot: dict, place: dict | None, name=None) -> str:
    """What else goes into a take besides its prompt: the pictures and voices of the people it names, its 360 angle
    and its start / end frames. A take made from another signature is "changed since made"."""
    text = seg.get("action", "")
    bits = []
    name = name or _namer(story)

    def swapped(pic, what):
        """The room, clothes and props were never part of a signature (older takes don't have them). One you swapped for a
        newer file is."""
        f = name(_pic_file(pic))
        if "#" in f:
            bits.append(f"{what}:{f}")

    for c in story.get("cast", []):
        nm = str(c.get("name") or "").strip()
        if nm and re.search(rf"\b{re.escape(nm)}\b", text, re.I):
            crop = (c.get("picture") or {}).get("crop")
            rm = str(c.get("refmod") or "").strip()
            bits.append(f"{nm}:{name(_pic_file(c.get('picture')))}:{name(_pic_file(c.get('voice')))}" + (f":crop{crop}" if crop else "")
                        + (f":refmod:{name(rm)}" if rm.replace("\\", "/").startswith("LC_H3/") else f":refmod:{rm}" if rm else ""))
            swapped(c.get("outfit_picture"), "dress")
    for r in story.get("props", []) or []:
        nm = str(r.get("name") or "").strip()
        if nm and re.search(rf"\b{re.escape(nm)}\b", text, re.I):
            swapped(r.get("picture"), "prop")
    for pic in [(place or {}).get("picture"), *((place or {}).get("anchors") or [])]:
        swapped(pic, "room")
    for pic in ((place or {}).get("room_views") or [])[:3]:
        swapped(pic, "room")
    if _rec(shot):
        bits.append(f"line:{name(_pic_file(_rec(shot)))}")
    v = _shot_view(shot, place)
    if v:
        bits.append(f"view:{name(_pic_file(place.get('panorama')))}:{v['yaw']}:{v['pitch']}:{v['fov']}")
    if seg.get("part", 1) == 1 and _pic_file(shot.get("start")):
        bits.append(f"start:{name(_pic_file(shot.get('start')))}")
    if seg.get("part", 1) == seg.get("parts", 1) and _pic_file(shot.get("end")):
        bits.append(f"end:{name(_pic_file(shot.get('end')))}")
    return "|".join(bits)


def _shot_key(s: dict):
    """A shot's identity across plans: its Story card and part, or (a plan with no cards, e.g. LC H3 Lip Sync Plan)
    its segment number. Without the fallback every card-less shot shares (None, None) and is compared with the last."""
    if s.get("shot_id") is not None:
        return (s.get("shot_id"), s.get("part"))
    return ("#", int(s.get("index") or 0))


def _said_to_h3(prompt, names) -> str:
    """A shot's saved text without the people it doesn't name: with nobody ticked it describes the whole cast, and the
    Segment leaves those people out (_style_cast). An edit to Daniel is no change in a shot he isn't in (2026-12-25)."""
    # a voiceover take made before the voice was named is no change either: only ↻ makes it again
    style, gap, action = _vo_plain(prompt).partition("\n\n")
    here = {n for n in names if re.search(rf"\b{re.escape(n)}\b", action, re.I)}
    if not here:
        return str(prompt or "")  # nobody named: anyone could be in it, so everyone counts
    return "; ".join(x for x in style.split("; ") if not any(x.startswith(n + ": ") for n in names if n not in here)) + gap + action


def changed_since_made(folder: str, disk: dict, now: dict | None = None) -> set:
    """Segment numbers (of the saved plan) whose take was made from other text or pictures than the cards have now
    (`now`: a fresh plan of the cards on screen; else the saved plan itself). A take made after the plan was saved
    was made from that plan."""
    from . import lc_h3_takes as takes

    here = (now or disk).get("shots", [])
    cur = {_shot_key(s): s for s in here}
    before = {_shot_key(s): takes.shot_key(here[k - 1], k) for k, s in enumerate(here) if k}
    on_disk = {_shot_key(s): k for k, s in enumerate(disk.get("shots", []), start=1)}
    try:
        plan_t = os.path.getmtime(os.path.join(folder, "plan.json"))
    except OSError:
        plan_t = 0
    from .lc_h3_segment import _cast_names

    names = set(_cast_names(disk)) | set(_cast_names(now or disk))
    out = set()
    size = project_size(folder)
    for k, s in enumerate(disk.get("shots", []), start=1):
        if not _is_done(folder, k):
            continue
        # made at another size than the project is set to now (LC H3 Make writes the pipe's size before it looks):
        # a mixed-size movie distorts the joins and breaks the anchors, so it is made again
        meta = _take_meta(folder, k)
        if size and meta.get("width") and (int(meta["width"]), int(meta.get("height") or 0)) != size:
            out.add(k)
            continue
        made = s.get("made")
        if os.path.getmtime(_seg_path(folder, k, ".json")) >= plan_t:
            made = {"prompt": s.get("prompt"), "sig": s.get("sig")}  # made again since: the snapshot is old
        if not made:  # made before snapshots existed: the take's own record of the text it got
            meta = _take_meta(folder, k)
            if "action" in meta:
                made = {"action": meta["action"], "start_frame": meta.get("start_frame") or None}
        made = meta.get("made_from") or made  # the take says it itself
        c = cur.get(_shot_key(s))
        if c and meta.get("mode") == "CONTINUE":  # it opens on the shot before: another shot sits there now, or it's a cut
            if c.get("mode") != "CONTINUE" or (meta.get("from_shot") and meta["from_shot"] != before.get(_shot_key(s))):
                out.add(k)
                continue
        # a new length is a change too: the same text in a shorter take cuts the line off (Coffee Date shot 1: typed
        # 7 s, back on auto = 9.4 s, the 7.3 s take was never flagged)
        took = _take_meta(folder, k).get("frames")
        if c and took and c.get("frames") and int(took) != int(c["frames"]):
            out.add(k)
            continue
        if not (made and c):
            continue
        if "action" in made:
            differs = made["action"] != c.get("action") or made["start_frame"] != (c.get("start_frame") or None)
        else:
            differs = _vo_plain(made.get("prompt")) != _vo_plain(c.get("prompt"))
            if differs and c.get("mode") != "CONTINUE":  # a keep-rolling shot also carries whoever was in the shots before it
                differs = _said_to_h3(made.get("prompt"), names) != _said_to_h3(c.get("prompt"), names)
            differs = differs or (made.get("sig") is not None and made["sig"] != c.get("sig", ""))
        if differs:
            out.add(k)
    # a cut back to an earlier setup opens on that shot's first frame: when that shot was made again since, so is this
    for s in here:
        rt = int(s.get("return_to") or 0)
        if not rt or rt > len(here):
            continue
        k, rt = on_disk.get(_shot_key(s)), on_disk.get(_shot_key(here[rt - 1]))  # takes sit where the saved list has them
        if not k or not rt or not _is_done(folder, k) or not _is_done(folder, rt):
            continue
        want, have = _take_meta(folder, k).get("return_take"), _take_meta(folder, rt).get("take_id")
        if want != have if want and have else os.path.getmtime(_seg_path(folder, rt, ".mp4")) > os.path.getmtime(_seg_path(folder, k, ".mp4")):
            out.add(k)
    return out


def _take_meta(folder: str, k: int) -> dict:
    try:
        with open(_seg_path(folder, k, ".json"), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


# ------------------------------------------------------------------ the whole story -> plan + refs
def _one_person(shot: dict, names: list) -> dict:
    """A tight shot left on "everyone" whose text names one person is on that person: the seated words, her own
    pictures and the background all hang on the subject (Coffee Date shot 3: Anika's close-up on "everyone" lost
    "seated at the table" and stood up, the Nova cut set to Nova never did)."""
    if (shot.get("framing") or "wide shot") not in TIGHT or shot.get("subject") in names or shot.get("subject") == NOBODY:
        return shot
    if checked_people(shot, names) is not None:
        return shot
    text = " ".join(str(shot.get(k) or "") for k in ("action", "speaker", "after"))
    here = [n for n in names if re.search(rf"\b{re.escape(n)}\b", text, re.I)]
    return {**shot, "subject": here[0]} if len(here) == 1 else shot


_UNDRESS = re.compile(r"\b(naked|nude|topless|bottomless|bare[- ]?(chested|breasted|skinned)?|undressed|unclothed|"
                      r"wearing nothing|nothing on|in (her|his|their) (underwear|bra and panties|lingerie))\b", re.I)


def worn_words(notes: str) -> str:
    """An outfit's words for the cast line: a state of dress is said as it is ("naked", "topless"), only real clothes get
    "wearing" ("topless, wearing black jeans"). Before, a "Naked" outfit card read "wearing naked, wearing nothing" and
    one with a picture "wearing the Naked"."""
    state, clothes = [], []
    for part in re.split(r"[,;]", str(notes or "")):
        p = part.strip().rstrip(".")
        if not p:
            continue
        if re.search(r"\b(wearing nothing|nothing on)\b", p, re.I):
            state.append("naked")
        elif _UNDRESS.search(p) or re.match(r"(wrapped|draped|covered|dressed|clad|in)\b", p, re.I):
            # "wrapped in a white towel", "dressed in black": said as it is, never "wearing wrapped in ..."
            state.append(re.sub(r"^\s*wearing\s+", "", p, flags=re.I))
        else:
            clothes.append(re.sub(r"^\s*wearing\s+", "", p, flags=re.I))
    state = list(dict.fromkeys(state))
    return ", ".join(state + (["wearing " + ", ".join(clothes)] if clothes else []))


ANYONE = "*"  # an outfit card anyone in the cast can wear (who = "*"): clothes only, the body comes from each person's own card


def _wearers(story: dict, o: dict) -> list:
    """[(name, item id)] for an outfit card: its one wearer, or everyone when anyone can wear it."""
    who = str(o.get("who") or "").strip()
    if who == ANYONE:
        return [(str(c.get("name") or "").strip(), f"{o.get('id')}_{c.get('id')}_outfit") for c in story.get("cast", []) or []
                if isinstance(c, dict) and str(c.get("name") or "").strip()]
    return [(who, f"{o.get('id')}_outfit")] if who else []


def wardrobe(story: dict) -> dict:
    """{person: [outfit]}: the cast card's own 👗 outfit picture is outfit 1, then the person's outfit cards in order.
    An outfit is {"id" (its reference), "label", "picture", "card", "notes"}. With a picture, the label is all H3 reads
    about it. A name that contradicts the picture wins ("the red dress" over a white-sweater picture); one that agrees
    held it 8 of 8, where "outfit 2" held 4 of 8 against the headshot's own clothes (2026-11-02)."""
    out = {}
    for c in story.get("cast", []) or []:
        nm = str(c.get("name") or "").strip()
        if not nm:
            continue
        items = out.setdefault(nm, [])
        orm = str(c.get("outfit_refmod") or "").strip()
        if _pic_file(c.get("outfit_picture")) or orm:
            # 🎴👗 an outfit RefMod is outfit 1 as well: the clothes come from its angles (face + outfit RefMods, 12-20)
            items.append({"id": f"{c.get('id')}_dress", "label": outfit_name(c.get("outfit_notes")),
                          "picture": c["outfit_picture"] if _pic_file(c.get("outfit_picture")) else None,
                          "card": None, "notes": "", **({"refmod": True, "rm": orm} if orm else {})})
        elif str(c.get("refmod") or "").strip() and outfit_name(c.get("outfit_notes"), ""):
            # 🎴 the RefMod's angles show the clothes, but with no name H3 drifted off them; "wearing the red sundress"
            # held it (outfit bench 2026-12-06)
            items.append({"id": f"{c.get('id')}_rmdress", "label": outfit_name(c.get("outfit_notes")), "picture": None,
                          "card": None, "notes": "", "refmod": True})
    for o in story.get("outfits", []) or []:
        if not isinstance(o, dict) or not str(o.get("name") or "").strip():
            continue
        for who, oid in _wearers(story, o):
            if who not in out:
                continue
            items = out[who]
            name = re.sub(r"^(the|a|an)\s+", "", str(o.get("name")).strip(), flags=re.I).rstrip(".")
            orm = str(o.get("refmod") or "").strip()
            items.append({"id": oid, "label": f"the {name}" if name else f"outfit {len(items) + 1}",
                          "picture": o.get("picture") if _pic_file(o.get("picture")) else None, "card": o,
                          "notes": _one_clause(o.get("description") or o.get("name")), **({"refmod": True, "rm": orm} if orm else {})})
    return out


_HAIR_RE = re.compile(r"\b(hair(ed|cut)?|bob|ponytails?|pigtails?|braids?|braided|cornrows|dreadlocks|dreads|locs|curls|afro|bun|pixie( cut)?|"
                      r"mohawk|mullet|buzz ?cut|crew ?cut|bald(ing)?|shaved head|blonde?|brunette|redhead|hijab|headscarf|turban)\b", re.I)


def hair_of(look: str) -> str:
    """The hair in a look, as it shows from behind: "short black bob", "bald head"; "" when it says nothing."""
    hair = next((p.strip() for p in re.split(r"[,;.]", str(look or "")) if _HAIR_RE.search(p)), "")
    hair = re.sub(r"^((with|and|has|an?|wearing|(her|his|their)) )+", "", hair, flags=re.I)
    if re.search(r"\bbald(ing)?$", hair, re.I):
        return hair + " head"
    return hair + " hair" if re.search(r"\b(blonde?|brunette)$", hair, re.I) else hair


def _behind_words(story: dict, shot: dict, names: list) -> str:
    """". Marco has his back to the camera, his short dark hair and the back of his outfit toward us. Nova sits alone
    across from Marco": the person an over-the-shoulder shot shows from behind, and where the other one is. Clothes with
    no picture are said in words (without them Marco wore her parka: Parka night cafe v5); a picture says it better."""
    who = shot.get("subject") if shot.get("subject") in names else ""
    other = _across(shot, names, who)
    if not who or not other:
        return ""
    card = next((c for c in story.get("cast", []) or [] if str(c.get("name") or "").strip() == other), {})
    worn = (shot.get("_worn") or {}).get(other)
    notes = ""
    if not worn:
        notes = str(card.get("outfit_notes") or "").strip() or next(
            (str(o.get("description") or o.get("name") or "").strip() for o in story.get("outfits", []) or []
             if isinstance(o, dict) and str(o.get("who") or "").strip() == other), "")
    elif not (worn["picture"] or worn.get("rm")):
        notes = worn.get("notes") or worn["label"]
    notes = frame_look(_one_clause(notes), True) if notes else ""
    hair = hair_of(card.get("look"))  # BDZ 2026-12-22: the hair length changed on the person seen from behind
    sex = str(card.get("who") or "").strip().lower()
    their = "her" if sex in ("woman", "girl", "lady") else "his" if sex in ("man", "boy", "guy") else "their"
    text = (f". {other} has {their} back to the camera, " + (f"{their} {hair} and " if hair else "")
            + f"the back of {their} outfit" + (f" ({notes})" if notes else "") + " toward us")
    sides = shot.get("sides") if isinstance(shot.get("sides"), dict) else {}  # {"Daniel": "right", "Nova": "left"}
    if sides.get(other) and sides.get(who):
        text += f", on the {sides[other]} side of the frame, and {who} is on the {sides[who]} side"
    said = str(shot.get("action") or "")
    if not any(re.search(rf"\b{re.escape(n)}\b", said, re.I) for n in names if n not in (who, other)):
        # "on the far side of the table" only fits a table
        mine = " ".join(x for x in re.split(r"(?<=[.!?])\s+", said) if re.search(rf"\b{re.escape(who)}\b", x, re.I)) or said
        verb = "sits" if _SIT_RE.search(mine) or shot.get("_seated") else "stands" if re.search(r"\bst(and\w*|ood)\b", mine, re.I) else "is"
        text += f". {who} {verb} alone across from {other}"
    return text


def _count_pictures(story: dict, plan: dict, previews: list) -> None:
    """How many reference pictures each shot sends, on the card before anything runs: picked by the same code that
    picks them for the render, from the cards alone (no file is opened). A keep-rolling part sends none."""
    from .lc_h3_refs import MAX_PICTURES
    from .lc_h3_segment import _cast_names, _place_groups, _shot_refs

    try:
        items = [{**x, "n": k + 1} for k, x in enumerate(ref_items(story))]
        refs = {"pictures": [x for x in items if x["kind"] == "image"], "audios": [x for x in items if x["kind"] == "audio"]}
        names = _cast_names(plan)
        one_place = len({g for g in _place_groups(plan) if g is not None}) <= 1
        most, left_out = {}, {}
        for seg in plan["shots"]:
            if seg["mode"] == "CONTINUE":
                continue
            sub = _shot_refs(refs, seg, seg.get("style") or plan.get("style", ""), names, one_place)
            most[seg["shot"]] = max(most.get(seg["shot"], 0), len((sub or {}).get("pictures", [])))
            left_out[seg["shot"]] = max(left_out.get(seg["shot"], 0), (sub or {}).get("left_out", 0))
    except Exception as e:  # a count is never worth stopping a save
        print(f"[LC H3] Story: the picture count was skipped ({type(e).__name__}: {e})")
        return
    for p in previews:
        n = most.get(p["shot"])
        if n is None:
            continue
        p["pictures"], p["pictures_max"] = n, MAX_PICTURES
        if left_out.get(p["shot"]):
            p["pictures_left_out"] = left_out[p["shot"]]
        if n > MAX_PICTURES:
            w = (f"⚠️ {n} reference pictures go into this shot. H3 is built for {MAX_PICTURES}: fewer people "
                 "or props in the shot hold better.")
            p["warnings"].append(w)
            plan["warnings"].append(f"Shot {p.get('label', p['shot'])}: {w}")


def build_plan(story: dict, max_s: float = 20.0) -> tuple:
    """story -> (plan for LC H3 Segment, per-shot preview list, warnings)."""
    story = with_people(story)
    story = inherit_listens(story, max(5.0, float(max_s)))  # 👂 before the rolls: a shot can keep rolling out of the listener's
    story = inherit_rolls(story)  # a keep-rolling card takes the framing and place of the cut before it
    story = {**story, "shots": [_one_person(s, _names(story)) if isinstance(s, dict) else s for s in story.get("shots") or []]}
    story = _with_auto_views(story)
    max_s = max(5.0, float(max_s))  # the node's minimum: a part shorter than the overlap never moves on (endless loop)
    names = _names(story)
    cast = [c for c in story.get("cast", []) if str(c.get("name") or "").strip()]
    warnings = []
    for c in cast:
        if not re.match(r"[A-Z]", c["name"].strip()):
            warnings.append(f"🔠 Start the name \"{c['name']}\" with a capital letter: H3 reads it as a name (and who speaks) by the capital. In the shots you can write it any way.")
    warnings += missing_refmods(story)
    # a look is one clause: "...curvy body. wearing a white sweater..." split at the period, and when the Segment
    # dropped Anika's clause from Nova's close-up, "wearing a white sweater and black pleated skirt" stayed and Nova
    # wore it (Coffee Date)
    # body words make the cast card picture (upper body, white tank top, 12-20); H3 gets the body from that picture.
    # In H3's words next to a bare-shouldered card they left the clothes off ("Uber run", 2026-11-07), so they stay out
    look_of = {c["name"]: _one_clause(", ".join(p for p in re.split(r",", str(c.get("look") or "")) if not _BODY_RE.search(p))
                                      if _pic_file(c.get("picture")) or str(c.get("refmod") or "").strip() else c.get("look"))
               for c in cast}

    def style_for(worn: dict, tight: bool = False, nobody: bool = False, only: list | None = None) -> str:
        """The cast line; a person in an outfit gets "wearing <outfit>" after their look. tight: a close-up or medium
        shot, so the clothes that can't be in frame are left out. nobody: an empty shot, the visual style only (the
        cast's looks would put them in the frame)."""
        # never empty for an empty shot: Segment falls back to the story's whole cast line when a shot's style is blank
        bits = ["No people are in this shot"] if nobody else []
        for c in ([] if nobody else cast):
            nm = c["name"].strip()
            if only is not None and nm not in only:  # not checked on this shot: their look would put them in it
                continue
            o = worn.get(nm)
            if o and (o["picture"] or o.get("refmod")):
                # the outfit picture shows the clothes: no clothing words (they beat the picture and pull close-ups wide)
                look = strip_clothes(look_of[c["name"]])
                state = _UNDRESS.search(o["label"] + " " + (o.get("notes") or ""))
                # a state of dress ("Topless") is said as it is, never "wearing the Topless"
                extra = ([look] if look else []) + [worn_words(o.get("notes") or o["label"]) if state else "wearing " + o["label"]]
            else:
                look = frame_look(look_of[c["name"]], tight)
                extra = [look] if look else []
                if o:  # an outfit card with no picture: its words are all there is
                    worn_look = frame_look(o["notes"], tight) or (o["notes"] if _UNDRESS.search(o["notes"] or "") else "")
                    if worn_look:
                        extra.append(worn_words(worn_look))
            bits.append(f"{nm}: a {c.get('who') or 'person'}" + (", " + ", ".join(extra) if extra else ""))
        if str(story.get("look") or "").strip():
            bits.append("Visual style: " + str(story["look"]).strip().rstrip("."))
        return "; ".join(bits) + ("." if bits else "")

    outfits = [o for o in story.get("outfits", []) or [] if isinstance(o, dict) and str(o.get("name") or "").strip()]
    for o in outfits:
        if str(o.get("who") or "").strip() not in names + [ANYONE]:
            warnings.append(f"👗 Pick who wears \"{o['name']}\".")
    robe = wardrobe(story)
    pictured = {nm for nm, items in robe.items() if any(o["picture"] or o.get("rm") for o in items)}
    for c in cast:
        nm = c["name"].strip()
        clothes_said = strip_clothes(str(c.get("look") or "")) != str(c.get("look") or "")
        if nm in pictured and clothes_said:
            warnings.append(f"👗 {nm}'s look names clothes: they are left out, the outfit picture shows them. Keep the look to face and hair.")
        if nm not in pictured and clothes_said:
            warnings.append(f"💡 {nm}: put the clothes in a 👗 outfit picture on the cast card. Clothing words beat the picture "
                            "and pull close-ups wide.")
        elif nm not in pictured and not robe.get(nm) and str(c.get("refmod") or "").strip():
            warnings.append(f"💡 {nm}: name the clothes in the 👗 outfit box (red sundress first). The 🎴 RefMod shows them, "
                            "the name keeps them on.")
        elif nm not in pictured and not robe.get(nm):
            # headshot cards carry no clothes: with no outfit either, H3 and Krea dressed her differently every shot (test)
            warnings.append(f"👗 {nm} has no outfit picture: the clothes will change from shot to shot. Add a 👗 outfit picture "
                            "on the cast card.")
    for o in story.get("outfits", []) or []:
        # a simple name ("gym clothes"): a list of pieces is read as words, and shoes and pants pull close-ups wide
        on = str((o or {}).get("name") or "").strip()
        if on and len(re.split(r",|\band\b|\bwith\b", on)) > 2:
            warnings.append(f"👗 Outfit \"{on}\": give it a simple name (gym clothes, red cocktail dress). The pieces go in "
                            "its description, which only makes the picture.")
    # person -> the outfit they are in now: the cast card's own outfit from the start, then the shot that picks or names one
    worn = {nm: items[0] for nm, items in robe.items() if items and items[0]["card"] is None}
    style = style_for(dict(worn))
    # Segment finds the cast and their sex in the story text ("Nova, a woman ...")
    cast_story = " ".join(f"{c['name'].strip()}, a {c.get('who') or 'person'} {look_of[c['name']]}".strip() + "." for c in cast)

    ovl_s = OVERLAP_FRAMES / FPS
    plan_shots, previews = [], []
    end = 0.0
    where_now = ""
    shots = [s for s in story.get("shots", []) if isinstance(s, dict)]
    if not shots:
        warnings.append("🛑 Add at least one shot.")
    first_seg = {}  # setup (place, framing, subject) -> the first segment that opened on it with a cut
    seen = {}  # segment -> what its frames show: {"shot", "place", "wide", "people", "props", "worn"}
    prop_names = [str(r.get("name") or "").strip() for r in story.get("props", []) or [] if str(r.get("name") or "").strip()]

    def _mismatch(old, now, people=True):
        """What an earlier segment's frame shows that this shot doesn't: other clothes, people, props."""
        out = []
        for nm in sorted(old["people"] & now["people"]):
            a, b = old["worn"].get(nm), now["worn"].get(nm)
            if a and b and a["id"] != b["id"]:
                out.append(f"{nm} in {a['label']}")
        if people:
            out += [f"{nm} (not in this shot)" for nm in sorted(old["people"] - now["people"])]
            out += [f"no {nm}" for nm in sorted(now["people"] - old["people"])]
            out += [f"the {p} (not in this shot)" for p in sorted(old["props"] - now["props"])]
        return out

    for i, shot in enumerate(shots, start=1):
        sw = []
        roll = i > 1 and shot.get("join") == "roll" and _same_camera(shots[i - 2], shot)
        where = str(shot.get("where") or "").strip() or where_now or (story.get("places") or [{}])[0].get("name", "")
        place = _place(story, where)
        where_now = where
        said = " ".join(str(shot.get(k) or "") for k in ("action", "after"))
        for nm, items in robe.items():  # a shot that names an outfit (its card name, or "Anika ... outfit 1") puts it on, from here on
            for o in items:
                named = o["card"] and re.search(rf"\b{re.escape(o['card']['name'].strip())}\b", said, re.I)
                labelled = re.search(rf"\b{re.escape(o['label'])}\b", said, re.I) and re.search(rf"\b{re.escape(nm)}\b", said, re.I)
                if named or labelled:
                    worn[nm] = o
        for nm, oid in (shot.get("outfit") or {}).items():  # the shot card's 👗 dropdown
            o = next((o for o in robe.get(nm, []) if o["id"] == oid), None)
            if o:
                worn[nm] = o
        empty = shot.get("subject") == NOBODY
        here = checked_people(shot, names)
        shot_style = style_for(worn, (shot.get("framing") or "wide shot") in TIGHT, empty, here or None)
        if shot.get("_listen") and shot.get("framing") != "over the shoulder":
            # described, the speaker's face showed up at the edge of the listener's close-up (4 of 4, gone 4 of 4 without)
            shot_style = "; ".join(b for b in shot_style.split("; ") if not b.startswith(shot["_listen"]["who"] + ": "))
        heard = (shots[i - 2].get("_listen") or {}).get("who") if roll else ""
        if heard and shot.get("framing") != "over the shoulder" and heard not in (here or []) and shot.get("speaker") != heard \
                and not re.search(rf"\b{re.escape(heard)}\b", said, re.I):  # rolling on from the listener: the same words stay out
            shot_style = "; ".join(b for b in shot_style.split("; ") if not b.startswith(heard + ": "))
        if shot.get("_listen_lost"):
            sw.append("🛑 👂 This listener's shot has to come right after a shot with a recorded line 🎙 that someone else says on camera. "
                      "Move it back, or remove it.")
        line = _clean_line(shot.get("line"))
        if empty:
            if line and not _who_says(shot.get("speaker"))[1]:
                sw.append("🛑 Nobody is in this shot: its line can only be a voiceover. Pick the speaker's (V.O.).")
            named = [n for n in names if re.search(rf"\b{re.escape(n)}\b", said, re.I)]
            if named:
                sw.append(f"⚠️ Nobody is in this shot, but it names {', '.join(named)}: H3 may put them in. Leave them out of the action.")
        if here:
            out = [n for n in names if n not in here and re.search(rf"\b{re.escape(n)}\b", said, re.I)]
            if out:
                sw.append(f"⚠️ The action names {', '.join(out)}, not checked in this shot: H3 gets no picture of them and may make "
                          "somebody up. Check them, or leave them out of the action.")
            talks, vo = _who_says(shot.get("speaker"))
            if line and not vo and talks in names and talks not in here:
                sw.append(f"🛑 {talks} says the line but isn't checked in this shot. Check them, or pick {talks} (V.O.).")
            if len(here) < 2 and (shot.get("framing") or "") in ("two-shot", "over the shoulder"):
                sw.append(f"⚠️ A {shot['framing']} needs two people: only {here[0]} is checked.".replace("A over", "An over"))
        if _rec(shot) and not line:
            sw.append("🛑 This shot has a recorded line 🎙 but no words in the line box: type what the clip says.")
        if line and not (shot.get("speaker") or len(names) == 1):
            sw.append("🛑 Pick who says the line.")
        elif line and shot.get("speaker") and _who_says(shot.get("speaker"))[0] not in names:
            sw.append(f"🛑 {_who_says(shot.get('speaker'))[0]} is not in the cast.")
        if (shot.get("framing") or "wide shot") in TIGHT and (shot.get("framing") or "") != "over the shoulder" and shot.get("subject") in names:
            others = [n for n in names if n != shot["subject"] and re.search(rf"\b{re.escape(n)}\b", said, re.I)]
            if others:
                # "Anika stares at Nova": H3 cut to Nova inside Anika's close-up, even with only Anika's pictures sent (test)
                sw.append(f"⚠️ This close-up names {', '.join(others)}: H3 may cut to them halfway through. Write \"looks across the "
                          "table\" (or \"at the person across from her\") instead.")
        sec, lw = _shot_seconds(shot, max_s)
        sw += lw
        shot = {**shot, "_vo_kind": _vo_kind(shot, shot_style, story.get("cast")),
                "_hearers": _hearers(shot, here, names, story.get("cast"))}
        typed = _typed_beats(str(shot.get("action") or ""))
        beats_all = typed or _auto_beats(shot, sec, names)
        if sec > max_s + 0.01:
            sw.append(f"⚠️ {sec:g} s is longer than max_shot_seconds ({max_s:g} s): made in parts, each carrying on from the one before.")
            parts = _split_beats(beats_all, sec, max_s, ovl_s, bool(_rec(shot)))
        else:
            parts = [[0.0, sec, None]]
        segs = []
        for k, (p0, p1, pbeats) in enumerate(parts):
            cont = roll if k == 0 else True
            span = p1 - p0
            part_shot = dict(shot)
            if pbeats is not None:  # the part's own beats, written back as typed beats
                part_shot["action"] = " ".join(f"At {t:.2f} seconds, {b}" for t, b in pbeats) or "At 0.00 seconds, the moment carries on."
            elif not typed:
                part_shot["action"] = " ".join(f"At {t:.2f} seconds, {b}" for t, b in beats_all)
            # only the first part of a keep-rolling shot moves the camera from the shot before
            prev = shots[i - 2] if roll and k == 0 else None
            seat = "" if cont else _seated(shots, shot, where, story)
            if seat:
                part_shot["_seated"] = seat
            part_shot["_worn"] = dict(worn)
            text, tw = _shot_text(story, part_shot, place, span, ovl_s if cont else 0.0, names, shot, prev)
            sw += tw
            auto_text = text
            hand = shot.get("prompt_edit") if isinstance(shot.get("prompt_edit"), dict) else {}
            edited = str(hand.get(str(k + 1)) or "").strip()
            if edited:  # the user's own words: exactly what H3 gets for this part, whatever the cards say
                text = edited
            frames = snap_frames(span + (ovl_s if cont else 0.0))
            start = round(end - ovl_s, 3) if cont else round(end, 3)
            end = start + frames / FPS
            seg = {"index": len(plan_shots) + 1, "mode": "CONTINUE" if cont else "CUT", "action": text, "start_s": start,
                   "frames": frames, "prompt": f"{shot_style}\n\n{text}".strip(), "place_name": str(place.get("name")) if place else "",
                   "shot_id": shot.get("id") or f"s{i}", "shot": i, "part": k + 1, "parts": len(parts),
                   # a place whose picture is already a close view (cut from a 360 panorama) goes to tight shots too
                   "room": (shot.get("framing") or "wide shot") not in TIGHT or bool((place or {}).get("close_view"))}
            if (shot.get("framing") or "wide shot") in TIGHT:
                seg["tight"] = True  # Segment leaves the clothes out of frame out of the picture notes too
            if (shot.get("framing") or "wide shot") in TIGHT and shot.get("subject") in names:
                seg["subject"] = shot["subject"]  # Segment sends this one person's pictures only (others named stay words)
            if here and not ((shot.get("framing") or "wide shot") in TIGHT and shot.get("subject") in names):
                seg["people"] = list(here)  # Segment sends exactly the people checked, whatever the action names
            if empty:
                seg["subject"] = NOBODY  # Segment sends no faces, voices or memory of the cast
            if _shot_view(shot, place):  # the shot's own angle out of the place's 360 panorama replaces the room picture
                seg["view_name"] = _view_name(place, shot)
            name_of = _namer(story)
            seg["sig"] = _sig(story, seg, shot, place, name_of)
            if seg.get("people"):
                seg["sig"] += "|people:" + ",".join(seg["people"])
            loras = shot_loras(shot)
            for x in loras:
                if not _has_lora(x["lora"]):
                    sw.append(f"⚠️ LoRA {x['lora']} isn't in models/loras: this shot would be made without it.")
            if loras:  # LC H3 Make adds them to the model for this shot only; a new LoRA or strength makes the take again
                seg["loras"] = loras
                seg["sig"] += "|loras:" + ",".join(f"{x['lora']}@{x['strength']:g}" for x in loras)
            if any(robe.values()):  # only the outfits worn now go to this shot (none = their look)
                seg["outfits"] = [o["id"] for o in worn.values() if o["picture"] or o.get("rm")]
                seg["sig"] += "".join(f"|outfit:{name_of(_pic_file(o['picture']))}:{(o['picture'] or {}).get('crop')}" for o in worn.values() if o["picture"] and not o.get("rm"))
                # 🎴👗 an outfit RefMod: a project copy goes by its original name, like the pictures
                seg["sig"] += "".join(f"|outfit:refmod:{name_of(o['rm']) if o['rm'].replace(chr(92), '/').startswith('LC_H3/') else o['rm']}" for o in worn.values() if o.get("rm"))
            if shot_style != style:
                seg["style"] = shot_style
            setup = (str(place.get("name")) if place else "", shot.get("framing") or "wide shot", shot.get("subject") or "everyone")
            subj = shot.get("subject") or "everyone"
            if here and len(here) > 1 and len(here) < len(names) and subj == "everyone":
                setup = (*setup[:2], "+".join(here))
            if subj in names and setup[1] in ("over the shoulder", "two-shot"):
                # the other person is in that frame too: Nova over Daniel's shoulder opened on Nova over Twin's, and Twin
                # turned into Daniel in the first second (Oh Come On shot 14, 2026-12-24)
                setup = (*setup, _across(shot, names, subj))
            who = set() if subj == NOBODY else set(names) if subj not in names else {subj}
            if here is not None:
                who = set(here)
            elif subj in names and (shot.get("framing") or "wide shot") not in TIGHT:
                who |= {n for n in names if re.search(rf"\b{re.escape(n)}\b", said, re.I)}
            now = {"shot": i, "place": setup[0], "wide": (shot.get("framing") or "wide shot") not in TIGHT, "people": who,
                   "props": {p for p in prop_names if re.search(rf"\b{re.escape(p)}\b", said, re.I)},
                   "worn": {nm: o for nm, o in worn.items() if nm in who}}
            if k == 0 and _pic_file(shot.get("start")):
                if cont:
                    sw.append("⚠️ A keep-rolling shot starts from the shot before: its start frame is not used. Make it a cut to use it.")
                else:  # pinned as frame 0: the one way H3 keeps a background exactly
                    seg["start_frame"] = _pic_file(shot.get("start"))
            elif k == 0 and not cont and setup in first_seg:
                # a cut back to a setup already shown opens on that shot's first frame: the same camera, room and people.
                # It changes with that shot: remade when its anchor is remade
                seg["return_to"] = first_seg[setup]
                seg["sig"] += "|return:" + plan_shots[first_seg[setup] - 1]["sig"]
                diff = _mismatch(seen[first_seg[setup]], now)
                if diff:
                    sw.append(f"⚠️ Mismatched reference: this shot opens on shot {shot_label(shots, seen[first_seg[setup]]['shot'])}'s first frame, "
                              f"which shows {', '.join(diff)}. H3 copies that frame. Pin a start frame, or change the camera.")
            elif k == 0 and not cont and now["wide"]:
                # a wide cut keeps the room from the place's first wide shot (its frame shows who wore what there)
                room = next((s for s in seen.values() if s["place"] == now["place"] and s["wide"]), None)
                diff = _mismatch(room, now, people=False) if room and room["shot"] != i else []
                if diff:
                    sw.append(f"⚠️ Mismatched reference: the room comes from shot {shot_label(shots, room['shot'])}, which shows {', '.join(diff)}. "
                              "The clothes can carry over. Pin a start frame, or give this scene its own place card.")
            if k == len(parts) - 1 and _pic_file(shot.get("end")):  # the shot lands on its end frame (storyboard)
                seg["end_frame"] = _pic_file(shot.get("end"))
            if k == 0 and not cont and not shot.get("_listen"):  # adding a 👂 listener never changes a later shot
                first_seg.setdefault(setup, seg["index"])
            if not shot.get("_listen"):
                seen[seg["index"]] = now
            if shot_label(shots, i) != str(i):
                seg["label"] = shot_label(shots, i)
            plan_shots.append(seg)
            segs.append({"index": seg["index"], "mode": seg["mode"], "seconds": round(frames / FPS, 2), "text": text,
                         "edited": bool(edited), "auto": auto_text if edited else ""})
        if shot.get("_listen"):  # the join cuts to this shot in the middle of the line (not in the sig: a new second only joins again)
            before = [p for p in plan_shots if p["shot"] == i - 1]
            if len(before) == 1 and len(segs) == 1:
                plan_shots[-1]["listen"] = {"cut": shot["_listen"]["cut"]}
            else:
                sw.append("🛑 👂 The line's shot is made in parts, so the movie can't cut to the listener: make both shots shorter.")
        previews.append({"shot": i, "seconds": sec, "segments": segs, "warnings": list(dict.fromkeys(sw)),
                         **({"label": shot_label(shots, i)} if shot_label(shots, i) != str(i) else {}),
                         **({"listen": shot["_listen"]} if shot.get("_listen") else {})})
        warnings += [f"Shot {shot_label(shots, i)}: {w}" for w in dict.fromkeys(sw)]
    plan = {"version": 1, "source": "story", "project": str(story.get("project") or "untitled").strip() or "untitled",
            "story": cast_story, "style": style, "fps": FPS, "segment_s": round(snap_frames(DEFAULT_SECONDS) / FPS, 3),
            "overlap_s": round(ovl_s, 3), "segment_frames": snap_frames(DEFAULT_SECONDS), "overlap_frames": OVERLAP_FRAMES,
            "cast": [{"name": str(c["name"]).strip(), "who": str(c.get("who") or "person")} for c in cast],
            "segments": len(plan_shots), "shots": plan_shots, "warnings": warnings, "missing_refmods": missing_refmods(story),
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    _count_pictures(story, plan, previews)  # plan["warnings"] is this same list
    return plan, previews, warnings


def missing_refmods(story: dict) -> list:
    """One 🛑 line per cast card whose 🎴 RefMod can't be read. Without it that person would quietly be made from the
    headshot, or from nothing: somebody else. LC H3 Make stops on these."""
    from .lc_h3_refmod import refmod_path

    out = []

    def check(rm, whose, card):
        rm = str(rm or "").strip()
        if rm and whose and not _rm_members(rm):
            own = rm.replace("\\", "/").startswith("LC_H3/")
            why = "can't be read as a RefMod" if refmod_path(rm) else "is gone from the project folder" if own else "isn't in models/refmods"
            out.append(f"🛑 {whose} {rm} {why}. Put the file back, or pick another (or none) on the {card}.")

    for c in story.get("cast", []) or []:
        nm = str((c or {}).get("name") or "").strip()
        check((c or {}).get("refmod"), f"{nm}'s 🎴 RefMod", "cast card")
        check((c or {}).get("outfit_refmod"), f"{nm}'s 👗 outfit RefMod", "cast card")
    for o in story.get("outfits", []) or []:
        on = str((o or {}).get("name") or "").strip()
        check((o or {}).get("refmod"), f"The outfit \"{on}\"'s 🎴 RefMod", "outfit card")
    return out


def ref_items(story: dict) -> list:
    """The cast and place cards as the Reference Assembler's items, built the same way it builds them."""
    items = []
    robe = wardrobe(story)

    def outfit_rm(rm, oid, who, label):
        """🎴👗 an outfit RefMod: every angle is an outfit picture of that outfit (one id, so a shot wears all of it)."""
        for m in _rm_members(rm):
            if m["kind"] == "image":
                items.append({"id": oid, "kind": "image", "refmod": {"file": rm, "member": m["i"], "angle": m["angle"]},
                              "role": "outfit", "name": who, "note": label})

    for c in story.get("cast", []):
        nm = str(c.get("name") or "").strip()
        if not nm:
            continue
        pictured = any(o["picture"] or o.get("rm") for o in robe.get(nm, []))
        orm = str(c.get("outfit_refmod") or "").strip()
        rm = str(c.get("refmod") or "").strip()
        rm_members = _rm_members(rm) if rm else []
        if rm_members:
            # 🎴 a RefMod on the card is this person (in their outfit 1): its angles replace the headshot and outfit
            # pictures for H3, its voice the card's voice unless the card has its own clip. The look still goes in.
            look = str(c.get("look") or "")
            own_voice = bool(_pic_file(c.get("voice")))
            for m in rm_members:
                ref = {"file": rm, "member": m["i"], "angle": m["angle"]}
                if m["kind"] == "image":
                    face = m["angle"] in ("face", "headshot") or m["angle"].startswith("head_")
                    items.append({"id": f"{c.get('id')}_rm{m['i']}", "kind": "image", "refmod": ref, "role": "face" if face else "full body",
                                  "name": nm, "note": strip_clothes(look) if pictured else look})
                elif m["kind"] == "audio" and not own_voice:
                    items.append({"id": f"{c.get('id')}_rm{m['i']}", "kind": "audio", "refmod": ref, "role": "voice", "name": nm})
            if orm:
                outfit_rm(orm, f"{c.get('id')}_dress", nm, outfit_name(c.get("outfit_notes")))
            elif _pic_file(c.get("outfit_picture")) and all(m["angle"] in ("face", "headshot") or m["angle"].startswith("head_")
                                                            for m in rm_members if m["kind"] == "image"):
                # a RefMod of the head only shows no clothes: the card's outfit picture still goes along
                items.append({"id": f"{c.get('id')}_dress", "kind": "image", "file": _pic_file(c.get("outfit_picture")), "role": "outfit",
                              "name": nm, "note": outfit_name(c.get("outfit_notes")), "crop": (c.get("outfit_picture") or {}).get("crop")})
            v = _pic_file(c.get("voice"))
            if v:
                items.append({"id": f"{c.get('id')}_voice", "kind": "audio", "file": v, "role": "voice", "name": nm,
                              "trim": (c.get("voice") or {}).get("trim")})
            continue
        f = _pic_file(c.get("picture"))
        if f:
            look = str(c.get("look") or "")
            items.append({"id": f"{c.get('id')}_face", "kind": "image", "file": f, "role": "face", "name": nm,
                          "note": strip_clothes(look) if pictured else look, "crop": (c.get("picture") or {}).get("crop")})
        wf = _pic_file(c.get("outfit_picture"))
        if orm:  # 🎴👗 its outfit RefMod wins over the outfit picture, like the 🎴 RefMod over the headshot
            outfit_rm(orm, f"{c.get('id')}_dress", nm, outfit_name(c.get("outfit_notes")))
        elif wf:  # the cast card's own outfit, named from its notes ("dark blue jumpsuit"; else "outfit 1")
            items.append({"id": f"{c.get('id')}_dress", "kind": "image", "file": wf, "role": "outfit", "name": nm,
                          "note": outfit_name(c.get("outfit_notes")), "crop": (c.get("outfit_picture") or {}).get("crop")})
        v = _pic_file(c.get("voice"))
        if v:
            items.append({"id": f"{c.get('id')}_voice", "kind": "audio", "file": v, "role": "voice", "name": nm,
                          "trim": (c.get("voice") or {}).get("trim")})
    names_now = _names(story)
    for sh in inherit_listens(story)["shots"]:  # a 👂 listener hears the line of the shot before
        if not isinstance(sh, dict):
            continue
        f = _pic_file(_rec(sh))
        line = _clean_line(sh.get("line"))
        who = _who_says(sh.get("speaker"))[0] or (names_now[0] if len(names_now) == 1 else "")
        if f and line and who:
            items.append({"id": f"{sh.get('id')}_line", "kind": "audio", "file": f, "role": "line", "name": who, "text": line})
    for p in story.get("places", []):
        nm = str(p.get("name") or "").strip()
        f = _pic_file(p.get("picture"))
        if f:
            items.append({"id": f"{p.get('id')}_room", "kind": "image", "file": f, "role": "view" if p.get("close_view") else "setting", "name": nm,
                          "note": str(p.get("description") or ""), "crop": (p.get("picture") or {}).get("crop")})
        for k, rv in enumerate((p.get("room_views") or [])[:3]):  # 🧭 more angles of the same room, one picture each
            rf = _pic_file(rv)
            if rf:
                items.append({"id": f"{p.get('id')}_room{k + 2}", "kind": "image", "file": rf, "role": "setting", "name": nm,
                              "note": str(p.get("description") or ""), "crop": (rv or {}).get("crop")})
        for k, a in enumerate(p.get("anchors") or []):
            af = _pic_file(a)
            if af:
                items.append({"id": f"{p.get('id')}_anchor{k}", "kind": "image", "file": af, "role": "layout", "name": nm,
                              "note": "anchor"})
    names = set(_names(story))
    for o in story.get("outfits", []) or []:  # worn by one person, or anyone; the plan says which shots
        f = _pic_file(o.get("picture"))
        orm = str(o.get("refmod") or "").strip()
        for who, oid in _wearers(story, o):
            if who not in names:
                continue
            label = next((x["label"] for x in robe.get(who, []) if x["card"] is o), "outfit")
            if orm:
                outfit_rm(orm, oid, who, label)
            elif f:
                items.append({"id": oid, "kind": "image", "file": f, "role": "outfit", "name": who,
                              "note": label, "crop": (o.get("picture") or {}).get("crop")})
    for r in story.get("props", []) or []:  # a shot gets a prop's picture when its text names the prop
        nm = str(r.get("name") or "").strip()
        f = _pic_file(r.get("picture"))
        if nm and f:
            items.append({"id": f"{r.get('id')}_prop", "kind": "image", "file": f, "role": "prop", "name": nm,
                          "note": str(r.get("description") or ""), "crop": (r.get("picture") or {}).get("crop")})
    for shot, place, v, f in cut_views(story):
        items.append({"id": f"{shot.get('id')}_view", "kind": "image", "file": f, "role": "view",
                      "name": _view_name(place, shot), "note": v["behind"] or str(place.get("description") or "")})
    return items


def build_refs(story: dict):
    items = ref_items(story)
    if not items:
        return None, ""
    refs, warn = _build_refs(json.dumps({"items": items}))
    return refs, warn


# ------------------------------------------------------------------ the project folder
def _story_path(project: str) -> str:
    return os.path.join(project_dir(project), "story.json")


def _write_json(path: str, data: dict) -> None:
    """Write to a temp file, then swap it in: a reader (or a crash) never sees half a file."""
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _set_aside(folder: str, indices: list) -> list:
    """Segments whose shot moved, was removed or was replaced: their files go to takes/moved_<time>/ (never deleted),
    so a different shot's take is never counted as done."""
    moved = []
    dest = os.path.join(work_dir(folder), "moved_" + time.strftime("%Y%m%d_%H%M%S"))
    for i in indices:
        if not _is_done(folder, i):
            continue
        prefix = os.path.basename(_seg_path(folder, i, ""))
        d = os.path.dirname(_seg_path(folder, i, ""))
        for f in os.listdir(d):
            if f.startswith(prefix):
                os.makedirs(dest, exist_ok=True)
                try:
                    shutil.move(os.path.join(d, f), os.path.join(dest, f))
                except OSError as exc:  # open in a player: a plan saved now would put this take under another shot
                    raise ValueError(f"[LC H3] Story: not saved, {f} is in use ({exc}). Close the player and save again.")
        moved.append(i)
    return moved


def _read_old_plan(path: str) -> tuple:
    """(the saved plan, "") or (None, where the damaged one was put). A plan that can't be opened at all (held by another
    program) stops the save: writing over it would lose the locks and which take belongs to which shot."""
    for wait in (0.2, 0.5, 0):
        try:
            with open(path, "rb") as f:
                raw = f.read()
            break
        except OSError as exc:
            if not wait:
                raise ValueError(f"[LC H3] Story: not saved, plan.json can't be opened ({exc}). Close whatever is using it and save again.")
            time.sleep(wait)
    try:
        old = json.loads(raw.decode("utf-8-sig"))
        if isinstance(old, dict) and isinstance(old.get("shots"), list) and all(isinstance(s, dict) for s in old["shots"]):
            return old, ""
    except ValueError:
        pass
    k, bad = 2, os.path.join(os.path.dirname(path), "plan.bad.json")
    while os.path.exists(bad):  # an earlier damaged one stays too
        bad, k = os.path.join(os.path.dirname(path), f"plan.bad{k}.json"), k + 1
    shutil.copy2(path, bad)
    return None, bad


def save_project(story: dict, max_s: float = 20.0) -> dict:
    """story.json + plan.json. A take follows its shot to its new place; a removed shot's take is parked and comes back
    with the shot; an edited shot keeps its take (the card offers ↻)."""
    from .lc_h3_project_files import take_in

    folder = project_dir(str(story.get("project") or "untitled").strip() or "untitled")
    os.makedirs(folder, exist_ok=True)
    files = take_in(story, folder)  # the project keeps its own copy of every picture, voice and RefMod
    plan, previews, warnings = build_plan(story, max_s)
    path = os.path.join(folder, "plan.json")
    moved = []
    if os.path.exists(path):
        old, bad = _read_old_plan(path)
        if old is None:
            kept = [k for k in range(1, len(plan["shots"]) + 1) if _is_done(folder, k)]
            for k in kept:  # the locks were in the damaged file: lock what is made, so no Run makes it again by itself
                plan["shots"][k - 1]["locked"] = True
            say = (f"🛑 The saved plan.json was damaged. It is kept as {os.path.basename(bad)} and a new one was written."
                   + (f" Every made shot is now locked 🔒 ({len(kept)}), so nothing is made over: unlock the ones you want to change."
                      if kept else ""))
            warnings.insert(0, say)
            print(f"[LC H3] Story: {say}")
        else:
            old_t = os.path.getmtime(path)
            if old.get("source") != "story":
                # a Showrunner project opened in Story for the first time: its renders were made from other text
                moved = _set_aside(folder, list(range(1, len(old.get("shots", [])) + 1)))
            else:  # every take goes with its shot
                from . import lc_h3_takes as takes

                takes.stamp(folder, old, old_t)
                went = takes.follow(folder, old["shots"], plan["shots"])
                moved = went["parked"]
                if went["back"]:
                    print(f"[LC H3] Story: segments {', '.join(map(str, went['back']))} are back with the take they had.")
            for k, s in enumerate(plan["shots"], start=1):  # locks stay with their shot
                o = next((x for x in old.get("shots", []) if x.get("shot_id") == s["shot_id"] and x.get("part") == s["part"]), None)
                if o and o.get("locked"):
                    s["locked"] = o["locked"]
    _write_json(path, plan)
    story["saved"] = time.time()
    _write_json(_story_path(plan["project"]), story)
    cut_views(story)
    if moved:
        print(f"[LC H3] Story: the takes of segments {', '.join(map(str, moved))} are kept in takes/ (their shot was taken out).")
    return {"plan": plan, "previews": previews, "warnings": warnings, "moved": moved, "saved": story["saved"], "files": files}


def _import_old(project: str) -> dict | None:
    """An old Shot List + Reference Assembler project (project.json) as a story."""
    p = os.path.join(project_dir(project), "project.json")
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as f:
        old = json.load(f)
    sl = old.get("shot_list") or {}
    items = ((old.get("references") or {}).get("items") or [])

    def pic(file):
        file = str(file or "").replace("\\", "/")
        sub, _, name = file.rpartition("/")
        return {"type": "input", "subfolder": sub, "filename": name} if name else None

    cast = []
    for k, c in enumerate(sl.get("cast") or []):
        nm = str(c.get("name") or "").strip()
        face = next((it for it in items if it.get("name") == nm and it.get("role") in ("face", "full body") and it.get("on", True)), None)
        voice = next((it for it in items if it.get("name") == nm and it.get("role") == "voice" and it.get("on", True)), None)
        cast.append({"id": f"c{k + 1}", "name": nm, "who": c.get("who") or "person",
                     "look": (face or {}).get("note") or c.get("look") or "", "picture": pic(face["file"]) if face else None,
                     "voice": pic(voice["file"]) if voice else None})
    places = []
    for it in items:
        if it.get("role") == "setting" and it.get("on", True):
            places.append({"id": f"p{len(places) + 1}", "name": it.get("name") or f"place {len(places) + 1}",
                           "description": it.get("note") or "", "picture": pic(it.get("file")), "anchors": []})
    if not places:
        places.append({"id": "p1", "name": "the place", "description": str(sl.get("place") or ""), "picture": None, "anchors": []})
    for it in items:
        if it.get("role") == "layout" and it.get("on", True):
            target = _place({"places": places}, it.get("name")) or places[0]
            target["anchors"].append(pic(it.get("file")))
    shots = []
    for k, s in enumerate(sl.get("shots") or []):
        shots.append({"id": f"s{k + 1}", "framing": s.get("framing") or "wide shot", "subject": s.get("subject") or "everyone",
                      "move": s.get("move") or "still", "join": s.get("join") or "cut",
                      "where": s.get("where") or places[0]["name"], "action": s.get("action") or "", "speaker": s.get("speaker") or "",
                      "line": _clean_line(s.get("line")), "after": s.get("after") or "", "seconds": ""})
    return {"version": 1, "project": project, "look": "", "cast": cast, "places": places, "shots": shots, "imported": True}


def load_project(project: str) -> dict | None:
    p = _story_path(project)
    if os.path.exists(p):
        from .lc_h3_project_files import heal

        with open(p, "r", encoding="utf-8") as f:
            story = json.load(f)
        heal(story, project_dir(project))  # the folder was renamed or copied by hand
        return story
    return _import_old(project)


def list_images(where: str, limit: int = 240) -> list:
    root = folder_paths.get_output_directory() if where == "output" else folder_paths.get_input_directory()
    out = []
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if not x.startswith((".", "_")) and x not in ("takes", "temp")]
        for f in files:
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                full = os.path.join(d, f)
                try:
                    out.append((os.path.getmtime(full), os.path.relpath(d, root).replace("\\", "/"), f))
                except OSError:
                    pass
    out.sort(reverse=True)
    return [{"type": "output" if where == "output" else "input", "subfolder": "" if s == "." else s, "filename": f}
            for _, s, f in out[:limit]]


# ------------------------------------------------------------------ the board (what is made)
def _rel_view(p: str) -> dict:
    """A file in the output folder, as /view wants it."""
    return {"type": "output", "subfolder": os.path.relpath(os.path.dirname(p), folder_paths.get_output_directory()).replace("\\", "/"),
            "filename": os.path.basename(p), "t": int(os.path.getmtime(p))}


def _thumb(folder: str, index: int) -> str | None:
    """takes/seg_###_part_thumb.jpg, from the part the movie uses: a keep-rolling take opens on the shot before's tail,
    which isn't this shot."""
    return _make_thumb(_seg_path(folder, index, "_part.mp4"), _seg_path(folder, index, "_part_thumb.jpg"))


def _make_thumb(src: str, out: str) -> str | None:
    """A frame from 1 s in, made again when the take is newer."""
    if not os.path.exists(src):
        return None
    if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(src):
        import subprocess

        from .lc_save_video import _ffmpeg_bin

        try:  # runs inside the board route: a stuck ffmpeg must not hang the server
            subprocess.run([_ffmpeg_bin(), "-v", "error", "-y", "-ss", "1.0", "-i", src, "-frames:v", "1", "-vf", "scale=320:-2", out],
                           capture_output=True, timeout=60)
        except subprocess.TimeoutExpired:
            print(f"[LC H3] Story: no thumbnail for {os.path.basename(src)} (ffmpeg timed out).")
    return out if os.path.exists(out) else None


def board(project: str, now: dict | None = None) -> dict:
    """Per shot: its segments, made or not, changed since made (the text H3 gets now, from the cards as they are on
    screen when `now` (a fresh plan) is given, differs from what it got), locked, and the thumbnail / video as /view
    paths. Which take belongs to which shot comes from the saved plan.json."""
    folder = project_dir(project)
    cur = {_shot_key(s): s for s in (now or {}).get("shots", [])}
    try:
        with open(os.path.join(folder, "plan.json"), encoding="utf-8") as f:
            plan = json.load(f)
    except Exception:
        return {"shots": []}
    rel = _rel_view
    from . import lc_h3_takes as takes

    shots = {}
    takes.migrate(folder, plan.get("shots", []))
    older = takes.counts(folder, plan.get("shots", []))
    edited = changed_since_made(folder, plan, now)
    cuts = takes.trims(folder, len(plan.get("shots", [])))
    for k, s in enumerate(plan.get("shots", []), start=1):
        made = _is_done(folder, k)
        changed = k in edited
        if now is not None and _shot_key(s) not in cur:
            continue  # a shot taken out on screen, not saved yet
        th = _thumb(folder, k) if made else None
        # a made keep-rolling take whose opening came from an older ending of the segment before (that one was remade
        # since): the join jumps until this one is remade too. The take records the tail it started from.
        broken = False
        if made and s.get("mode") == "CONTINUE" and k > 1:
            try:
                broken = not takes.joins(_take_meta(folder, k - 1), _seg_path(folder, k - 1, "_tail.mp4"), _take_meta(folder, k))
            except (OSError, ValueError, TypeError):
                broken = False
        used, left_out = take_used(_take_meta(folder, k)) if made else ([], [])
        seg = {"index": k, "takes": older.get(k, 0) + (1 if made else 0), "used": used, "left_out": left_out, "left_out_text": left_out_words(left_out), "part": s.get("part", 1), "made": made, "changed": changed, "locked": bool(s.get("locked")),
               "mode": s.get("mode"), "broken": broken, "opens_on": 0 if s.get("start_frame") else int(s.get("return_to") or 0),
               "seconds": round(s.get("frames", 0) / FPS, 2), "thumb": rel(th) if th else None,
               # the part the movie uses: a keep-rolling take's file opens on the shot before's last 1.6 s
               "video": rel(_seg_path(folder, k, "_part.mp4")) if made else None}
        if made:
            seg["trim"], seg["cant_cut"] = cuts.get(k), takes.trim_blocks(folder, plan["shots"], k)
        shots.setdefault(s.get("shot_id") or f"s{k}", {"shot_id": s.get("shot_id"), "shot": s.get("shot", k), "segments": []})["segments"].append(seg)
    full = os.path.join(folder, f"{os.path.basename(folder)}.mp4")
    from .lc_h3_segment import MAKING

    making = dict(MAKING) if MAKING.get("project") == project else None
    return {"shots": list(shots.values()), "movie": rel(full) if os.path.exists(full) else None, "making": making}


def set_lock(project: str, shot_id: str, locked: bool) -> None:
    path = os.path.join(project_dir(project), "plan.json")
    with open(path, encoding="utf-8") as f:
        plan = json.load(f)
    for s in plan.get("shots", []):
        if s.get("shot_id") == shot_id:
            s["locked"] = bool(locked)
    t = os.path.getmtime(path)
    _write_json(path, plan)
    os.utime(path, (t, t))  # a lock is not a new plan: "changed since made" compares takes with the plan's time


def _parse(story_json) -> dict:
    try:
        d = json.loads(story_json or "{}") if isinstance(story_json, str) else (story_json or {})
    except ValueError:
        raise ValueError("[LC H3] Story: the story is not valid. Undo the last change, or 📂 Load the project again.")
    return d if isinstance(d, dict) else {}


# ------------------------------------------------------------------ the node
class LCH3Story:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "story": ("STRING", {"default": json.dumps(EXAMPLE), "tooltip": "The cast, places and shots as JSON. Fill it in on the node."}),
                "max_shot_seconds": ("FLOAT", {"default": 20.0, "min": 5.0, "max": 60.0, "step": 0.5,
                                               "tooltip": "The longest shot this machine renders in one go. A longer shot is made in parts, each carrying on from the one before."}),
            },
        }

    RETURN_TYPES = (PLAN_TYPE, REFS_TYPE, "STRING", "STRING")
    RETURN_NAMES = ("plan", "refs", "project_name", "warnings")
    OUTPUT_TOOLTIPS = ("For LC H3 Make: one segment per shot.", "The cast and place pictures, voices and recorded lines, for LC H3 Make's refs.",
                       "The project folder name.", "What to fix. Empty when it all looks good.")
    FUNCTION = "run"
    CATEGORY = "LC AV/H3 Long Video"
    DESCRIPTION = ("The whole movie on one node: cast, places and shots. Each shot shows its lines to read and edit; LC H3 Make "
                   "wraps the people, pictures and sound around them when the shot is made. Saves story.json and plan.json in "
                   "output/LC_H3/<project>/. A shot's 🎙 button locks a recorded line (Voice Studio) into its sound.")

    @classmethod
    def IS_CHANGED(cls, story=None, max_shot_seconds=20.0, **kwargs):
        # only the 🎴 RefMod files: one put back, moved or made again reruns the Story, nothing else does
        from .lc_h3_refmod import refmod_path

        try:
            names = sorted({str(c.get("refmod") or "").strip() for c in _parse(story).get("cast", [])} - {""}) if story else []
            paths = [(n, refmod_path(n)) for n in names]
            return json.dumps([(n, p, os.path.getmtime(p) if p else 0) for n, p in paths])
        except Exception:
            return ""

    def run(self, story, max_shot_seconds=20.0):
        data = _parse(story)
        from .lc_h3_library import ensure_pics

        ensure_pics(data)  # library pictures a sample or shared story uses: downloaded once, before anything reads them
        res = save_project(data, float(max_shot_seconds))
        refs, rwarn = build_refs(data)
        warn = "\n".join(res["warnings"] + ([rwarn] if rwarn else []))
        if warn:
            print("[LC H3] Story: " + " | ".join(warn.splitlines()))
        return {"ui": {"text": [warn or "✅ Ready."], "lc_saved": [res["saved"]], "lc_files": [res["files"]]}, "result": (res["plan"], refs, res["plan"]["project"], warn)}


class LCH3StorySuite(LCH3Story):
    """LC H3 Story for the Showrunner Suite: no project bar. The project comes from LC H3 Project 📁, like every other
    Suite workflow; picking one there loads its story here, and the board saves into it by itself."""

    @classmethod
    def INPUT_TYPES(cls):
        t = LCH3Story.INPUT_TYPES()
        t["required"]["project"] = ("STRING", {"forceInput": True, "tooltip": "From LC H3 Project 📁. Picking a project there "
                                               "loads its story here; ➕ new project starts a blank board."})
        return t

    DESCRIPTION = ("LC H3 Story for the Showrunner Suite. The project comes from LC H3 Project 📁: pick one there and its "
                   "story loads here. The board saves into output/LC_H3/<project>/ by itself, and the folder holds a copy of "
                   "everything the story uses, so the folder is the whole project. A project from the old Story node is "
                   "converted the first time it opens (its old story.json is kept as story_before_suite.json).")

    @classmethod
    def IS_CHANGED(cls, story=None, max_shot_seconds=20.0, project="", **kwargs):
        return LCH3Story.IS_CHANGED(story=story, max_shot_seconds=max_shot_seconds)

    def run(self, story, max_shot_seconds=20.0, project=""):
        name = str(project or "").strip()
        if not name:
            raise ValueError("LC H3 Story (Suite): pick a project in 📁 Project. A movie needs one (📂 No project can't hold a story).")
        data = _parse(story)
        data["project"] = name  # the 📁 Project node decides, never a name left in the board
        return super().run(json.dumps(data), max_shot_seconds)


def convert_project(project: str) -> dict:
    """One way: an old project made with the old Story node (or the Shot List before it) gets its own copy of every file
    it uses, so the folder is complete. Nothing is made again and no take moves. Done once: files.json marks it."""
    from .lc_h3_project_files import take_in

    name = str(project or "").strip()
    folder = project_dir(name) if name else ""
    if not folder or not os.path.isdir(folder) or os.path.isfile(os.path.join(folder, "files.json")):
        return {"converted": False}
    story = load_project(name)
    if not story:
        return {"converted": False}
    old = _story_path(name)
    if os.path.exists(old):
        keep = os.path.join(folder, "story_before_suite.json")
        if not os.path.exists(keep):
            shutil.copy2(old, keep)
    story["project"] = name
    story.pop("imported", None)
    files = take_in(story, folder)
    if not os.path.isfile(os.path.join(folder, "files.json")):  # nothing to copy: still marks it done
        with open(os.path.join(folder, "files.json"), "w", encoding="utf-8") as f:
            json.dump({}, f)
    story["saved"] = time.time()
    _write_json(old, story)
    copied = len({json.dumps(x[1]) for x in (files.get("pics") or []) + (files.get("refmods") or [])})
    print(f"[LC H3] Story (Suite): converted '{name}': {copied} files copied into the project.")
    return {"converted": True, "copied": copied, "story": story}


def project_sizes(project: str) -> dict:
    """The size the project is made at (size.json: LC H3 Make / Segment write the size they run at), and the size of
    each made shot (from its seg_NNN.json)."""
    folder = project_dir(project)
    takes = os.path.join(folder, "takes")
    made = []
    if os.path.isdir(takes):
        for name in sorted(os.listdir(takes)):
            m = re.fullmatch(r"seg_(\d{3})\.json", name)
            if not m:
                continue
            path = os.path.join(takes, name)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    j = json.load(f)
                made.append({"index": int(m.group(1)), "width": int(j["width"]), "height": int(j["height"]), "mtime": os.path.getmtime(path)})
            except (OSError, ValueError, KeyError, TypeError):  # a shot still being written
                continue
    first = None
    try:
        with open(os.path.join(folder, "size.json"), "r", encoding="utf-8") as f:
            j = json.load(f)
        first = {"width": int(j["width"]), "height": int(j["height"])}
    except (OSError, ValueError, KeyError, TypeError):
        if made:  # an older project: the oldest shot on disk is the best guess
            old = min(made, key=lambda s: s["mtime"])
            first = {"width": old["width"], "height": old["height"], "guess": True}
    return {"first": first, "shots": [{k: v for k, v in s.items() if k != "mtime"} for s in made]}


LINE_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a")
_TRANSCRIPT_RE = re.compile(r"^\s*\d+:\d+(?:\.\d+)?\s*-\s*\d+:\d+(?:\.\d+)?\s+(.*)$")


def _transcript_of(audio_path: str) -> tuple:
    """(speaker, words) from the .txt LC Save Audio writes next to a clip: "0:01.20 - 0:03.40  Luna: words" lines
    (LC Dialogue) or "0:01.20 - 0:03.40  words" (LC Transcribe). ("", "") when there is none."""
    txt = os.path.splitext(audio_path)[0] + ".txt"
    if not os.path.isfile(txt):
        return "", ""
    who, parts = "", []
    with open(txt, encoding="utf-8", errors="replace") as f:
        for raw in f:
            m = _TRANSCRIPT_RE.match(raw.rstrip())
            t = (m.group(1) if m else raw).strip()
            if not t:
                continue
            sp = re.match(r"^([^:\"]{1,40}):\s+(.*)$", t)
            if sp and m:
                who = who or sp.group(1).strip()
                t = sp.group(2).strip()
            parts.append(t)
    return who, " ".join(parts).strip()


def _line_stem(name: str) -> str:
    """The name pick_line gives its copy of a clip: "Oh Come On_cue_00012.flac" -> "line_Oh_Come_On_cue_00012"."""
    return "line_" + re.sub(r"[^A-Za-z0-9_-]", "_", os.path.splitext(os.path.basename(name))[0])[:60]


def _clip_seconds(path: str) -> float:
    import av

    try:
        with av.open(path) as c:
            return float(c.duration or 0) / av.time_base
    except Exception:
        return 0.0


def _cue_sheet_lines(folder: str) -> dict:
    """{cue file: {"speaker", "text", "seconds", "order"}} from the cue sheets Voice Studio saves (<name>_scene_00001.cues.json
    next to cues/<name>_cue_00001.flac). The files count on over the scenes, so a number alone can't tell the cue: a
    sheet is laid on the run of files whose lengths all match its own. No match = no label, never a wrong one."""
    out = {}
    cues = os.path.join(folder, "cues")
    if not os.path.isdir(cues):
        return out
    files = {}
    for n in os.listdir(cues):
        m = re.match(r"^(.*)_cue_(\d+)_?\.\w+$", n)
        if m and n.lower().endswith(LINE_EXTS):
            files.setdefault(m.group(1), []).append((int(m.group(2)), os.path.join(cues, n)))
    sheets = [n for n in os.listdir(folder) if n.endswith(".cues.json")]
    for base, got in files.items():
        got = [(p, _clip_seconds(p)) for _, p in sorted(got)]
        for n in sorted(x for x in sheets if re.match(re.escape(base) + r"_scene_\d+", x)):
            try:
                with open(os.path.join(folder, n), encoding="utf-8") as f:
                    rows = json.load(f).get("cues") or []
                want = [float(r["seconds"]) for r in rows]
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
            hits = [a for a in range(len(got) - len(rows) + 1)
                    if all(abs(got[a + k][1] - w) < 0.06 for k, w in enumerate(want))] if rows else []
            hits = [a for a in hits if got[a][0] not in out] or hits
            if not hits:
                continue
            for k, r in enumerate(rows):
                out[os.path.normcase(os.path.abspath(got[hits[0] + k][0]))] = {
                    "speaker": str(r.get("name") or ""), "text": str(r.get("words") or ""), "seconds": want[k], "order": (n, k)}
    return out


def list_line_files(project: str = "") -> list:
    """Clips you saved, newest first, with their transcript, for the 🎙 picker: the project's own folder first
    (SR Voice Studio saves there; renders in takes/ left out), then output/audio and below."""
    out_dir = folder_paths.get_output_directory()

    def walk(base, mine):
        found = []
        for root, dirs, files in os.walk(base) if os.path.isdir(base) else []:
            if mine:
                dirs[:] = [x for x in dirs if not (root == base and x.lower() == "takes")]
            for n in files:
                if n.lower().endswith(LINE_EXTS):
                    p = os.path.join(root, n)
                    who, words = _transcript_of(p)
                    found.append({"path": os.path.relpath(p, out_dir).replace("\\", "/"), "name": n, "speaker": who,
                                  "text": words, "mtime": os.path.getmtime(p), "mine": mine})
        found.sort(key=lambda x: -x["mtime"])
        return found

    own = walk(project_dir(project), True) if str(project or "").strip() else []
    seen = {x["path"] for x in own}
    # a cue goes by who says it and the words, in the order of the scene; the copies the shots use (shots/line_...) stay
    # out of the list when the clip they came from is in it
    known = _cue_sheet_lines(os.path.join(project_dir(project), "lines")) if own else {}
    for x in own:
        c = known.get(os.path.normcase(os.path.abspath(os.path.join(out_dir, x["path"]))))
        if c:
            x.update(speaker=x["speaker"] or c["speaker"], text=x["text"] or c["text"], seconds=c["seconds"], order=c["order"])
    copy_of = {_line_stem(x["name"]): x for x in own if not x["name"].startswith("line_")}
    keep = []
    for x in own:
        stem = re.sub(r"^(line_)+", "line_", os.path.splitext(x["name"])[0])  # line_line_...: a copy that was picked again
        src = copy_of.get(stem) or copy_of.get(re.sub(r"_\d$", "", stem))
        if x["name"].startswith("line_") and src:
            src.setdefault("copies", []).append(x["name"])
        else:
            keep.append(x)
    for x in keep:
        x.setdefault("copies", []).append(_line_stem(x["name"]) + ".wav")
    cues = sorted((x for x in keep if x.get("order")), key=lambda x: x["order"][1])
    cues.sort(key=lambda x: x["order"][0], reverse=True)  # the newest scene first
    own = cues + [x for x in keep if not x.get("order")]
    return (own + [x for x in walk(os.path.join(out_dir, "audio"), False) if x["path"] not in seen])[:500]


def list_pack_voices() -> list:
    """The voices that come with the pack, for the cast card's 🎤 menu."""
    from .lc_load_audio import VOICES

    out = []
    for n in sorted(os.listdir(VOICES), key=str.lower) if os.path.isdir(VOICES) else []:
        if n.lower().endswith(LINE_EXTS):
            try:
                with open(os.path.join(VOICES, os.path.splitext(n)[0] + ".json"), encoding="utf-8") as f:
                    about = str(json.load(f).get("speaker") or "")
            except (OSError, ValueError, AttributeError):
                about = ""
            out.append({"file": n, "name": os.path.splitext(n)[0], "about": about})
    return out


def pick_pack_voice(project: str, name: str) -> dict:
    """Copy a pack voice into the project's folder, so Export takes it along. -> the cast card's voice slot."""
    import shutil

    from .lc_load_audio import _voice_path

    src = _voice_path("voices/" + str(name or ""))
    if not src:
        raise ValueError("That voice isn't in the pack.")
    safe = re.sub(r"[^A-Za-z0-9 _.-]", "_", str(project or "story"))
    sub = "lc_h3_refs/" + (safe if safe.replace(" ", "").replace(".", "") else "story")
    dest = os.path.join(folder_paths.get_input_directory(), sub, "LC voice " + os.path.basename(src))
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if not os.path.isfile(dest) or os.path.getsize(dest) != os.path.getsize(src):
        shutil.copyfile(src, dest)
    return {"type": "input", "subfolder": sub, "filename": os.path.basename(dest)}


def _trim_silence(wave, sr, pad_s=0.05):
    """Quiet lead-in and tail off a clip, so the voice starts the moment the shot says the line."""
    import numpy as np

    mono = np.abs(wave).max(axis=0) if wave.ndim == 2 else np.abs(wave)
    hop = max(1, int(sr * 0.02))
    n = len(mono) // hop
    if n < 2:
        return wave
    env = mono[:n * hop].reshape(n, hop).max(axis=1)
    thr = max(float(env.max()) * 0.05, 10 ** (-50 / 20))
    loud = np.nonzero(env >= thr)[0]
    if not len(loud):
        return wave
    a = max(0, loud[0] * hop - int(pad_s * sr))
    b = min(wave.shape[-1], (loud[-1] + 1) * hop + int(pad_s * sr))
    return wave[..., a:b]


def pick_line(project: str, where: str, path: str) -> dict:
    """Copy a clip into the project's picture folder (input/lc_h3_refs/<project>/), silence trimmed, as a WAV.
    -> the shot's line_audio slot plus the clip's length and transcript."""
    from .lc_av_media import read_audio, write_wav

    base = folder_paths.get_output_directory() if where == "output" else folder_paths.get_input_directory()
    src = os.path.normpath(os.path.join(base, str(path or "")))
    if not path or not inside_comfy(src) or not os.path.isfile(src) or not src.lower().endswith(LINE_EXTS):
        raise ValueError("That clip can't be read.")
    wave, sr = read_audio(src)
    wave = _trim_silence(wave, sr)
    safe = re.sub(r"[^A-Za-z0-9 _.-]", "_", str(project or "story"))
    sub = "lc_h3_refs/" + (safe if safe.replace(" ", "").replace(".", "") else "story")
    folder = os.path.join(folder_paths.get_input_directory(), sub)
    os.makedirs(folder, exist_ok=True)
    stem = "line_" + re.sub(r"[^A-Za-z0-9_-]", "_", os.path.splitext(os.path.basename(src))[0])[:60]
    name, k = stem + ".wav", 1
    while os.path.exists(os.path.join(folder, name)):
        k += 1
        name = f"{stem}_{k}.wav"
    write_wav(os.path.join(folder, name), wave, sr)
    who, words = _transcript_of(src)
    if not words and os.path.basename(os.path.dirname(src)).lower() == "cues":  # Voice Studio's cue sheet knows it
        c = _cue_sheet_lines(os.path.dirname(os.path.dirname(src))).get(os.path.normcase(os.path.abspath(src))) or {}
        who, words = c.get("speaker", ""), c.get("text", "")
    return {"slot": {"type": "input", "subfolder": sub, "filename": name, "seconds": round(wave.shape[-1] / sr, 2)},
            "speaker": who, "text": words}


try:
    from aiohttp import web
    from server import PromptServer

    @PromptServer.instance.routes.get("/lc_h3/story/size")
    async def _size_route(request):
        try:
            return web.json_response(project_sizes(request.query.get("project", "")))
        except Exception as exc:
            return web.json_response({"error": str(exc), "first": None, "shots": []}, status=400)

    @PromptServer.instance.routes.get("/lc_h3/story/load")
    async def _load_route(request):
        try:
            return web.json_response({"story": load_project(request.query.get("project", ""))})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @PromptServer.instance.routes.post("/lc_h3/story/save")
    async def _save_route(request):
        try:
            body = await request.json()
            res = save_project(_parse(body.get("story")), float(body.get("max_shot_seconds") or 20.0))
            return web.json_response({"project": res["plan"]["project"], "moved": res["moved"], "warnings": res["warnings"], "saved": res["saved"],
                                      "files": res["files"]})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @PromptServer.instance.routes.post("/lc_h3/story/convert")
    async def _convert_route(request):
        try:
            body = await request.json()
            return web.json_response(convert_project(body.get("project", "")))
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @PromptServer.instance.routes.post("/lc_h3/story/save_as")
    async def _save_as_route(request):
        """A variant: the whole project folder (made shots, takes, views) copied under a new name, then the story
        saved there. The original is left as it was."""
        try:
            import asyncio

            body = await request.json()
            story = _parse(body.get("story"))
            name = str(body.get("name") or "").strip()
            if not name:
                raise ValueError("Give the copy a name.")
            src, dst = project_dir(story.get("project", "")), project_dir(name)
            if os.path.normcase(os.path.abspath(src)) == os.path.normcase(os.path.abspath(dst)):
                raise ValueError("That is this project's own name: pick a new one.")
            if os.path.exists(dst):
                raise ValueError(f'"{os.path.basename(dst)}" already exists: pick another name.')
            if os.path.isdir(src):
                await asyncio.get_running_loop().run_in_executor(None, shutil.copytree, src, dst)
                movie = os.path.join(dst, f"{os.path.basename(src)}.mp4")  # the finished movie is named after its folder
                if os.path.exists(movie):
                    os.replace(movie, os.path.join(dst, f"{os.path.basename(dst)}.mp4"))
            from .lc_h3_project_files import heal

            story["project"] = name
            heal(story, dst, os.path.basename(src))
            res = save_project(story, float(body.get("max_shot_seconds") or 20.0))
            return web.json_response({"project": res["plan"]["project"], "saved": res["saved"], "copied": os.path.isdir(src), "story": story})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @PromptServer.instance.routes.post("/lc_h3/story/room_views")
    async def _room_views_route(request):
        try:
            body = await request.json()
            return web.json_response({"views": room_views_from_360(body.get("project", ""), body.get("place") or {})})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @PromptServer.instance.routes.post("/lc_h3/story/preview")
    async def _preview_route(request):
        try:
            body = await request.json()
            _, previews, warnings = build_plan(_parse(body.get("story")), float(body.get("max_shot_seconds") or 20.0))
            return web.json_response({"shots": previews, "warnings": warnings})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @PromptServer.instance.routes.get("/lc_h3/story/line_files")
    async def _line_files_route(request):
        try:
            return web.json_response({"files": list_line_files(request.query.get("project", ""))})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @PromptServer.instance.routes.get("/lc_h3/story/pack_voices")
    async def _pack_voices_route(request):
        return web.json_response({"voices": list_pack_voices()})

    @PromptServer.instance.routes.post("/lc_h3/story/pack_voice")
    async def _pack_voice_route(request):
        try:
            body = await request.json()
            return web.json_response({"slot": pick_pack_voice(body.get("project", ""), body.get("name", ""))})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @PromptServer.instance.routes.post("/lc_h3/story/line_pick")
    async def _line_pick_route(request):
        try:
            body = await request.json()
            return web.json_response(pick_line(body.get("project", ""), body.get("where", "output"),
                                               body.get("path", "")))
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @PromptServer.instance.routes.get("/lc_h3/story/refmods")
    async def _refmods_route(request):
        """Every RefMod in models/refmods for the cast card's 🎴 slot: its angles, whether it has a voice, and the
        decoded thumbnail of its front-most angle when a Make has cached one (input/lc_h3_refs/_refmods)."""
        try:
            from .lc_h3_project_files import own_refmods
            from .lc_h3_refmod import _files, members as rm_members, preview_rel
            out = []
            for f in own_refmods(request.query.get("project") or "") + _files():
                ms = rm_members(f)
                pics = [m for m in ms if m["kind"] == "image"]
                if not pics:
                    continue
                order = ["face", "headshot", "head_front", "front", "three_quarter"]
                best = min(pics, key=lambda m: order.index(m["angle"]) if m["angle"] in order else 99)
                rel = preview_rel(f, best["i"])
                thumb = rel if os.path.exists(os.path.join(folder_paths.get_input_directory(), rel)) else ""
                out.append({"file": f.replace("\\", "/"), "pictures": len(pics), "voice": any(m["kind"] == "audio" for m in ms),
                            "angles": [m["angle"] or m["name"] for m in pics], "thumb": thumb})
            return web.json_response({"refmods": out})
        except Exception as exc:
            return web.json_response({"error": str(exc), "refmods": []}, status=400)

    @PromptServer.instance.routes.get("/lc_h3/story/images")
    async def _images_route(request):
        try:
            return web.json_response({"images": list_images(request.query.get("where", "input"))})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @PromptServer.instance.routes.post("/lc_h3/story/board")
    async def _board_route(request):
        try:
            body = await request.json()
            story = _parse(body.get("story"))
            now, _, _ = build_plan(story, float(body.get("max_shot_seconds") or 20.0))
            return web.json_response(board(now["project"], now))
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @PromptServer.instance.routes.get("/lc_h3/story/speaker_side")
    async def _speaker_side_route(request):
        import asyncio

        try:
            side = await asyncio.get_running_loop().run_in_executor(None, speaker_side, request.query.get("project", ""), request.query.get("shot", ""))
            return web.json_response({"side": side})
        except Exception as exc:
            return web.json_response({"side": "", "error": str(exc)})

    @PromptServer.instance.routes.post("/lc_h3/story/lock")
    async def _lock_route(request):
        try:
            body = await request.json()
            set_lock(body.get("project", ""), body.get("shot_id", ""), bool(body.get("locked")))
            return web.json_response({"ok": True})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    def _making() -> bool:
        """Is a shot being made right now? Its take lands when it's done: swapping takes under it would mix them up."""
        try:
            running = PromptServer.instance.prompt_queue.get_current_queue()[0]
            kinds = {str(n.get("class_type")) for job in running for n in (job[2] or {}).values() if isinstance(n, dict)}
            return bool(kinds & {"LCH3Make", "LCH3Segment", "LCH3SegmentSave", "LCH3Upscale", "LCH3Assemble"})
        except Exception:
            return False

    def _join_later(folder: str, wf=None) -> bool:
        """Join the movie again in the background and tell the board when it's done: a long film takes minutes, the page
        gives up on a request after one. False = nothing to join (a shot isn't made yet, or the movie is up to date)."""
        import threading

        from . import lc_h3_segment as seg, lc_h3_takes as takes

        plan = takes._read(os.path.join(folder, "plan.json"))
        n = len(plan.get("shots") or [])
        if not n or not all(_is_done(folder, k) for k in range(1, n + 1)) or takes.movie_is_current(folder, plan):
            return False

        def work():
            seg.JOIN_THREAD.background = True
            problem = ""
            try:
                with seg._ONE_JOIN:
                    if not takes.movie_is_current(folder, plan):  # the join before this one may have had it already
                        takes.join_movie(folder, extra_pnginfo={"workflow": wf} if isinstance(wf, dict) else None)
            except Exception as exc:
                problem = str(exc)
                print(f"[LC H3] The movie was not joined again: {exc}")
            PromptServer.instance.send_sync("lc_h3_joined", {"project": os.path.basename(folder), "problem": problem})

        threading.Thread(target=work, daemon=True).start()
        return True

    @PromptServer.instance.routes.post("/lc_h3/story/join")
    async def _join_route(request):
        try:
            body = await request.json()
            if _making():  # the shot being made joins the movie when it's done
                return web.json_response({"joining": False, "later": True})
            return web.json_response({"joining": _join_later(project_dir(body.get("project", "")), body.get("workflow"))})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @PromptServer.instance.routes.get("/lc_h3/story/takes")
    async def _takes_route(request):
        try:
            import asyncio

            from . import lc_h3_takes as takes

            folder = project_dir(request.query.get("project", ""))
            parts = await asyncio.get_running_loop().run_in_executor(
                None, takes.list_takes, folder, request.query.get("shot_id", ""), _rel_view, _make_thumb)
            return web.json_response({"parts": parts})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @PromptServer.instance.routes.post("/lc_h3/story/take_use")
    async def _take_use_route(request):
        """Put an older take back on its shot, then join the movie again (no GPU)."""
        try:
            import asyncio

            from . import lc_h3_takes as takes

            body = await request.json()
            if _making():
                raise ValueError("A shot is being made right now. Put the take back when it's done.")
            folder = project_dir(body.get("project", ""))
            wf = body.get("workflow")

            k = await asyncio.get_running_loop().run_in_executor(
                None, takes.use_take, folder, body.get("shot_id", ""), int(body.get("part") or 1), int(body.get("take") or 0))
            return web.json_response({"index": k, "joining": _join_later(folder, wf)})
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @PromptServer.instance.routes.post("/lc_h3/story/trim")
    async def _trim_route(request):
        """✂ Start scene here / End scene here: where the movie cuts into and out of a take. The player asks for the join when it closes."""
        try:
            from . import lc_h3_takes as takes

            body = await request.json()
            folder = project_dir(body.get("project", ""))
            return web.json_response(takes.set_trim(folder, int(body.get("index") or 0), body.get("first"), body.get("end"), bool(body.get("whole"))))
        except Exception as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @PromptServer.instance.routes.get("/lc_h3/story/projects")
    async def _projects_route(request):
        try:
            root = os.path.join(folder_paths.get_output_directory(), "LC_H3")
            names = sorted((d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)) and not d.startswith("_")),
                           key=lambda d: -os.path.getmtime(os.path.join(root, d))) if os.path.isdir(root) else []
            return web.json_response({"projects": names})
        except Exception as exc:  # a folder removed while listing
            return web.json_response({"error": str(exc), "projects": []}, status=400)
except Exception as e:  # outside ComfyUI
    print(f"[LC AV] story routes not registered: {e}")


NODE_CLASS_MAPPINGS = {NODE_ID: LCH3Story, "LCH3StorySuite": LCH3StorySuite}
NODE_DISPLAY_NAME_MAPPINGS = {NODE_ID: NODE_DISPLAY_NAME, "LCH3StorySuite": "LC H3 Story (Suite) 🎬"}
