"""Takes that belong to a shot, for the LC H3 Story board.

The take in use keeps its place in the list (takes/seg_003.mp4, _part, _tail, _latent ...): every node reads it there.
The older ones live with their shot, one folder each, everything of that take together:

    takes/shots/<shot id>_p<part>/take_002/take.mp4, take.json, take_latent.safetensors ...

A shot that moves in the list takes its files with it. A shot that is removed has its take parked, and gets it back when
the shot comes back.
"""
import json
import os
import re
import shutil
import time
import uuid

from . import lc_h3_background as _background

FILES = (".mp4", "_part.mp4", "_tail.mp4", "_tail.wav", ".json", "_latent.safetensors", "_up.mp4", "_part_thumb.jpg")
# the cast memory sits under segment 1's name but belongs to the project: it never moves with a shot
_PROJECT_FILES = re.compile(r"seg_001_(memory|face_ref)")
_LEGACY = re.compile(r"seg_(\d{3})_take(\d+)(\..+|_.+)")


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def _seg():
    from . import lc_h3_segment

    return lc_h3_segment


def _read(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(path: str, data: dict, keep_date: bool = True) -> None:
    t = os.path.getmtime(path) if keep_date and os.path.exists(path) else None
    _seg()._save_json(path, data, indent=1, ensure_ascii=False)
    if t is not None:  # the board dates a take by its json
        os.utime(path, (t, t))


def shot_key(shot: dict, index: int) -> str:
    """The folder name of a shot's older takes. A plan with no cards (LC H3 Lip Sync Plan): its segment number."""
    sid = (shot or {}).get("shot_id")
    if sid is None:
        return f"seg{index:03d}"
    return f"{re.sub(r'[^A-Za-z0-9-]', '_', str(sid))}_p{int((shot or {}).get('part') or 1)}"


def _shots(folder: str) -> list:
    s = _read(os.path.join(folder, "plan.json")).get("shots")
    return [x for x in s if isinstance(x, dict)] if isinstance(s, list) else []


def _home(folder: str, key: str) -> str:
    return os.path.join(folder, "takes", "shots", key)


def _numbers(folder: str, key: str) -> list:
    home = _home(folder, key)
    if not os.path.isdir(home):
        return []
    return sorted(int(m.group(1)) for m in (re.fullmatch(r"take_(\d+)", d) for d in os.listdir(home)) if m)


def live_meta(folder: str, i: int) -> dict:
    return _read(_seg()._seg_path(folder, i, ".json"))


def next_number(folder: str, key: str, i: int = 0) -> int:
    """The next free take number of a shot (i: its place, so the take in use counts too)."""
    live = int(live_meta(folder, i).get("take") or 0) if i else 0
    return max(_numbers(folder, key) + [live]) + 1


def _live_files(folder: str, i: int) -> list:
    """Every file of the take in use at place i (its loose extras too, never an older take or the cast memory)."""
    d, pre = _seg().work_dir(folder), f"seg_{i:03d}"
    if not os.path.isdir(d):
        return []
    return [f for f in os.listdir(d) if re.match(re.escape(pre) + r"[._]", f) and not _LEGACY.fullmatch(f) and not _PROJECT_FILES.match(f)
            and not f.endswith((".tmp", "_latent_new.safetensors"))]


def _move_all(pairs: list) -> None:
    """Move every (from, to) or none: a file open in a player puts back the ones already moved."""
    done = []
    try:
        for a, b in pairs:
            os.replace(a, b)
            done.append((a, b))
    except OSError as exc:
        for a, b in reversed(done):
            os.replace(b, a)
        raise ValueError(f"[LC H3] {os.path.basename(exc.filename or a)} is in use. Close the player and try again.")


def migrate(folder: str, shots: list | None = None) -> None:
    """Older takes from before (takes/seg_003_take2...) go to their shot's folder, same number, same dates. They belong
    to the shot at that place now: a shot that moved away always took its older takes with it."""
    d = os.path.join(folder, "takes")
    if not os.path.isdir(d):
        return
    old = [(f, m) for f in os.listdir(d) for m in [_LEGACY.fullmatch(f)] if m]
    if not old:
        return
    shots = _shots(folder) if shots is None else shots
    groups = {}
    for f, m in old:
        groups.setdefault((int(m.group(1)), int(m.group(2))), []).append((f, m.group(3)))
    n = 0
    for (i, k), files in sorted(groups.items()):
        if i > len(shots):
            continue
        key = shot_key(shots[i - 1], i)
        no = k if k not in _numbers(folder, key) else next_number(folder, key)
        dest = os.path.join(_home(folder, key), f"take_{no:03d}")
        os.makedirs(dest, exist_ok=True)
        try:
            _move_all([(os.path.join(d, f), os.path.join(dest, "take" + suf)) for f, suf in files])
        except ValueError:  # open somewhere: next time
            if not os.listdir(dest):
                os.rmdir(dest)
            continue
        n += 1
    if n:
        print(f"[LC H3] {os.path.basename(folder)}: {n} older takes moved to their shots (takes/shots/).")


def put_away(folder: str, i: int, shot: dict, move: bool = False, parked: bool = False) -> int:
    """Keep the take in use as an older take of its shot: copied, or moved so the shot counts as not made yet.
    Returns its number."""
    migrate(folder)
    key, d = shot_key(shot, i), _seg().work_dir(folder)
    meta = live_meta(folder, i)
    no = int(meta.get("take") or 0)
    if not no or no in _numbers(folder, key):  # made before takes had numbers
        no = next_number(folder, key)
    home = _home(folder, key)
    dest, tmp = os.path.join(home, f"take_{no:03d}"), os.path.join(home, f"tmp_{new_id()}")
    os.makedirs(tmp)
    pre = f"seg_{i:03d}"
    pairs = [(os.path.join(d, f), os.path.join(tmp, "take" + f[len(pre):])) for f in _live_files(folder, i)
             if f[len(pre):] in FILES]
    try:
        if move:
            _move_all(pairs)
        else:
            for a, b in pairs:
                shutil.copy2(a, b)
        os.replace(tmp, dest)
    except Exception:
        if move:
            for a, b in pairs:
                if os.path.exists(b) and not os.path.exists(a):
                    os.replace(b, a)
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    mp = os.path.join(dest, "take.json")
    if os.path.exists(mp):
        kept = {**_read(mp), "take": no}
        kept.pop("parked", None)
        _write(mp, {**kept, "parked": True} if parked else kept)
    return no


def _renumber(folder: str, i: int, shots: list) -> None:
    """The take at place i says its own place (the join reads it) and where its scene starts now."""
    path = _seg()._seg_path(folder, i, ".json")
    meta = _read(path)
    if not meta:
        return
    was = {k: meta.get(k) for k in ("index", "count", "scene_start", "parked")}
    meta.pop("parked", None)
    meta.update(index=i, count=len(shots), scene_start=_seg()._scene_start({"shots": shots}, i, folder))
    if was != {k: meta.get(k) for k in was}:
        _write(path, meta)


def bring_back(folder: str, i: int, shot: dict, no: int) -> None:
    """An older take becomes the one in use. The one in use now is put away first, so no take is ever lost."""
    migrate(folder)
    seg, key = _seg(), shot_key(shot, i)
    src = os.path.join(_home(folder, key), f"take_{no:03d}")
    if not os.path.exists(os.path.join(src, "take.json")) or not os.path.exists(os.path.join(src, "take_part.mp4")):
        raise ValueError(f"[LC H3] Take {no} of this shot isn't there any more.")
    had = put_away(folder, i, shot, move=True) if seg._is_done(folder, i) else 0
    for f in _live_files(folder, i):  # leftovers of an unfinished take would be mixed with this one
        os.remove(os.path.join(seg.work_dir(folder), f))
    try:
        _move_all([(os.path.join(src, f), seg._seg_path(folder, i, f[4:])) for f in os.listdir(src) if f.startswith("take")])
    except ValueError:
        if had:  # put the one that was in use back
            old = os.path.join(_home(folder, key), f"take_{had:03d}")
            _move_all([(os.path.join(old, f), seg._seg_path(folder, i, f[4:])) for f in os.listdir(old)])
            os.rmdir(old)
        raise
    if not os.listdir(src):
        os.rmdir(src)
    path = seg._seg_path(folder, i, ".json")
    meta = {**_read(path), "take": no}
    meta.pop("parked", None)
    _write(path, meta)


def stamp(folder: str, old: dict, plan_t: float) -> None:
    """Takes from before they recorded what they were made from: written into them now, from the plan they sat under.
    After this a take can move without losing it."""
    seg = _seg()
    shots = [s for s in old.get("shots", []) if isinstance(s, dict)]
    for i, s in enumerate(shots, start=1):
        if not seg._is_done(folder, i):
            continue
        path = seg._seg_path(folder, i, ".json")
        meta = _read(path)
        if not meta:
            continue
        new = dict(meta)
        if "made_from" not in meta:
            took = {"prompt": s.get("prompt"), "sig": s.get("sig")}
            if os.path.getmtime(path) >= plan_t:  # made after this plan was saved: made from it
                new["made_from"] = took
            elif s.get("made"):
                new["made_from"] = {k: v for k, v in s["made"].items() if k != "t"}
            elif "action" not in meta:  # no record of its own: the plan it sat under is the best guess
                new["made_from"] = took
        if meta.get("mode") == "CONTINUE" and i > 1 and "from_shot" not in meta:
            new["from_shot"] = shot_key(shots[i - 2], i - 1)
        if new != meta:
            _write(path, new)


def follow(folder: str, old_shots: list, new_shots: list) -> dict:
    """The list changed: every take goes where its shot went. {"moved": {old place: new place}, "parked": [old places],
    "back": [new places]}. Nothing is deleted, and nothing changes when a file is in use."""
    seg, d = _seg(), _seg().work_dir(folder)
    migrate(folder, old_shots)
    for f in os.listdir(d):  # a crash halfway through an earlier move: those go back to where the old list has them
        m = re.fullmatch(r"~mv_(\d{3})_\d{3}(.+)", f)
        if m and not os.path.exists(os.path.join(d, f"seg_{m.group(1)}{m.group(2)}")):
            os.replace(os.path.join(d, f), os.path.join(d, f"seg_{m.group(1)}{m.group(2)}"))
    at = {shot_key(s, k): k for k, s in enumerate(new_shots, start=1)}
    where = {i: at.get(shot_key(s, i)) for i, s in enumerate(old_shots, start=1)}
    done = [i for i in where if seg._is_done(folder, i)]
    moves = {i: where[i] for i in done if where[i] and where[i] != i}
    park = [i for i in done if not where[i]]
    # half-made leftovers (no json) of a place another take lands on are of nobody: they go out of the way
    stray = []
    for k in set(moves.values()) | set(moves):
        if k not in done:
            stray += [os.path.join(d, f) for f in _live_files(folder, k)]
    parked = {}
    try:
        for i in park:
            parked[i] = put_away(folder, i, old_shots[i - 1], move=True, parked=True)
        if moves:
            hold = [(os.path.join(d, f), os.path.join(d, f"~mv_{i:03d}_{j:03d}" + f[7:])) for i, j in moves.items() for f in _live_files(folder, i)]
            for f in stray:
                if os.path.exists(f) and f not in {a for a, _ in hold}:
                    os.remove(f)
            _move_all(hold)  # out of the way first: two shots can swap places
            land = [(b, os.path.join(d, "seg_" + os.path.basename(b)[8:])) for _, b in hold]
            try:
                _move_all(land)
            except ValueError:
                _move_all([(b, a) for a, b in hold])
                raise
    except ValueError:
        for i, no in parked.items():  # the save is refused: the parked ones go back too
            bring_back(folder, i, old_shots[i - 1], no)
        raise
    if moves or park:
        mem = seg._seg_path(folder, 1, "_memory.json")  # which place the cast memory was made at
        m = _read(mem)
        if m.get("from"):
            _write(mem, {**m, "from": where.get(int(m["from"])) or 1})
    back = []
    for k, s in enumerate(new_shots, start=1):  # a removed shot that came back (undo)
        if seg._is_done(folder, k):
            continue
        key = shot_key(s, k)
        for no in reversed(_numbers(folder, key)):
            if _read(os.path.join(_home(folder, key), f"take_{no:03d}", "take.json")).get("parked"):
                bring_back(folder, k, s, no)
                back.append(k)
                break
    if moves or park or back or len(old_shots) != len(new_shots):
        for k in range(1, len(new_shots) + 1):
            _renumber(folder, k, new_shots)
    return {"moved": moves, "parked": park, "back": back}


def place_now(folder: str, segment: dict) -> int:
    """Where a shot that was just made sits in the saved list: the list can change while it renders. 0 = taken out."""
    i, shots = int(segment["index"]), _shots(folder)
    if segment.get("shot_id") is None or not shots:
        return i
    key = shot_key(segment, i)
    if i <= len(shots) and shot_key(shots[i - 1], i) == key:
        return i
    return next((k for k, s in enumerate(shots, start=1) if shot_key(s, k) == key), 0)


def joins(prev: dict, prev_tail: str, meta: dict) -> bool:
    """Does this keep-rolling take start from the ending the shot before has now?"""
    if meta.get("from_tail_id") and prev.get("tail_id"):
        return meta["from_tail_id"] == prev["tail_id"]
    t = float(meta.get("from_tail_mtime") or 0)  # takes from before endings had a name: by date
    return not t or not os.path.exists(prev_tail) or abs(os.path.getmtime(prev_tail) - t) <= 1.0


def _card(meta: dict, files: str, rel, live: bool, no: int) -> dict:
    """One row of the 🎞 list."""
    seg = _seg()
    used, left = seg.take_used(meta)
    part, th = files + "_part.mp4", files + "_part_thumb.jpg"
    made = os.path.getmtime(files + ".json")
    frames = int(meta.get("part_frames") or meta.get("frames") or 0)
    return {"take": no, "live": live, "seed": str(meta.get("seed") if meta.get("seed") is not None else ""), "made": made,
            "when": time.strftime("%b %d, %H:%M", time.localtime(made)), "seconds": round(frames / seg.FPS, 1),
            "size": f"{meta.get('width')} x {meta.get('height')}" if meta.get("width") else "",
            "face": (meta.get("face") or {}).get("match"), "upscaled": os.path.exists(files + "_up.mp4"),
            "mode": meta.get("mode"), "used": used, "left_out_text": seg.left_out_words(left), "action": str(meta.get("action") or ""),
            "latent": os.path.exists(files + "_latent.safetensors"), "video": rel(part), "thumb": rel(th) if os.path.exists(th) else None}


def counts(folder: str, shots: list) -> dict:
    """{place: how many older takes}."""
    return {i: len(_numbers(folder, shot_key(s, i))) for i, s in enumerate(shots, start=1)}


def list_takes(folder: str, shot_id: str, rel, thumb) -> list:
    """Every take of a shot, per part, the one in use first, then the newest. thumb(video, jpg) makes a missing picture."""
    migrate(folder)
    seg, out = _seg(), []
    for i, s in enumerate(_shots(folder), start=1):
        if str(s.get("shot_id")) != str(shot_id):
            continue
        key, rows = shot_key(s, i), []
        if seg._is_done(folder, i):
            base = seg._seg_path(folder, i, "")
            m = _read(base + ".json")
            rows.append((base, m, True, int(m.get("take") or next_number(folder, key))))
        for no in reversed(_numbers(folder, key)):
            base = os.path.join(_home(folder, key), f"take_{no:03d}", "take")
            if os.path.exists(base + ".json") and os.path.exists(base + "_part.mp4"):
                rows.append((base, _read(base + ".json"), False, no))
        for base, *_ in rows:
            thumb(base + "_part.mp4", base + "_part_thumb.jpg")
        out.append({"index": i, "part": int(s.get("part") or 1), "locked": bool(s.get("locked")), "takes": [_card(m, b, rel, lv, no) for b, m, lv, no in rows]})
    return out


def use_take(folder: str, shot_id: str, part: int, no: int) -> int:
    """Put an older take back on its shot. Returns the shot's place."""
    shots = _shots(folder)
    for i, s in enumerate(shots, start=1):
        if str(s.get("shot_id")) == str(shot_id) and int(s.get("part") or 1) == int(part):
            if s.get("locked"):
                raise ValueError("This shot is locked 🔒. Unlock it first.")
            bring_back(folder, i, s, int(no))
            _renumber(folder, i, shots)
            return i
    raise ValueError("Could not find that shot in the saved plan. 💾 Save and try again.")


# ------------------------------------------------------------------ ✂ start scene here / end scene here
# trims.json: {take id: [first frame used, frame it stops before]}. The take's own files are never touched: another take
# starts whole, and an older one put back has its cuts again.
JOINED_WITH = {}  # {folder: the cuts the movie was just joined with}


def _take_key(folder: str, k: int) -> str:
    m = live_meta(folder, k)
    return str(m.get("take_id") or os.path.getsize(_seg()._seg_path(folder, k, ".mp4")))


def trims(folder: str, count: int) -> dict:
    """{segment: (first, end)} of the takes in use, in frames of the part the movie uses."""
    saved = _read(os.path.join(_seg().work_dir(folder), "trims.json"))
    out = {}
    for k in range(1, count + 1) if saved else ():
        v = saved.get(_take_key(folder, k)) if _seg()._is_done(folder, k) else None
        if v:
            out[k] = (int(v[0]), int(v[1]))
    return out


def trim_blocks(folder: str, shots: list, k: int) -> tuple:
    """(why this shot can't start later, why it can't end sooner), "" = it can. Only a real cut can move: a keep-rolling
    shot and the one before it are blended over the same moments, and the 👂 card has its own second to cut at."""
    def rolls(i):
        return (live_meta(folder, i).get("mode") or shots[i - 1].get("mode")) == "CONTINUE"

    if shots[k - 1].get("listen"):
        return ("The 👂 card sets where this shot starts.", "This shot ends when the line is over.")
    first = "This shot keeps rolling from the one before, so its start can't be cut." if k > 1 and rolls(k) else ""
    last = ""
    if k < len(shots):
        if shots[k].get("listen"):
            last = "The 👂 card after this shot sets where it ends."
        elif rolls(k + 1):
            last = "The next shot keeps rolling from this one, so its end can't be cut."
    return first, last


def set_trim(folder: str, k: int, first=None, end=None, whole: bool = False) -> dict:
    """One of the two cuts of the take in use (or both gone: whole). Returns {first, end, frames, note}."""
    shots = _shots(folder)
    if not 1 <= k <= len(shots) or not _seg()._is_done(folder, k):
        raise ValueError("This shot isn't made yet.")
    meta = live_meta(folder, k)
    n = int(meta.get("part_frames") or meta.get("frames") or 0)
    a, b = trims(folder, len(shots)).get(k, (0, n))
    no_first, no_end = trim_blocks(folder, shots, k)
    if whole:
        a, b = 0, n
    if first is not None:
        if no_first:
            raise ValueError(no_first)
        a = max(0, int(first))
    if end is not None:
        if no_end:
            raise ValueError(no_end)
        b = min(n, int(end))
    if b - a < 12:
        raise ValueError("That leaves less than half a second of this shot.")
    path = os.path.join(_seg().work_dir(folder), "trims.json")
    saved = _read(path)
    key = _take_key(folder, k)
    if (a, b) == (0, n):
        saved.pop(key, None)
    else:
        saved[key] = [a, b]
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(saved, f)
    os.replace(path + ".tmp", path)
    note, lead = "", int(meta.get("decoded_frames") or n) - n
    for s, e in _background.line_spans(folder, meta):
        s, e = s * _seg().FPS - lead, e * _seg().FPS - lead
        if (a and s < a) or (b < n and e > b):
            note = "Part of the spoken line is cut off."
    return {"first": a, "end": b, "frames": n, "note": note}


def _joined_now(folder: str, plan: dict, cut: dict | None = None) -> dict:
    """What the finished movie would be made of: the take of every shot in order."""
    seg = _seg()
    out = []
    for k in range(1, len(plan.get("shots") or []) + 1):
        m = live_meta(folder, k)
        out.append([m.get("take_id") or os.path.getsize(seg._seg_path(folder, k, ".mp4")), m.get("mode")])
    now = {"takes": out}
    background = _background.ids(folder)
    if background:
        now["background"] = background
    cuts = [[k, s["listen"]["cut"]] for k, s in enumerate(plan.get("shots") or [], start=1) if isinstance(s.get("listen"), dict)]
    if cuts:  # 👂 another second to cut at joins the movie again
        now["listen"] = cuts
    cut = trims(folder, len(out)) if cut is None else cut
    if cut:
        now["trims"] = [[k, *v] for k, v in sorted(cut.items())]
    return now


def note_joined(folder: str, plan: dict) -> None:
    """Called when the finished movie was written, so a later Run knows if it still matches the board."""
    try:
        with open(os.path.join(_seg().work_dir(folder), "joined.json"), "w", encoding="utf-8") as f:
            json.dump(_joined_now(folder, plan, JOINED_WITH.pop(os.path.realpath(folder), None)), f)
    except OSError as exc:
        print(f"[LC H3] joined.json not written: {exc}")


def movie_is_current(folder: str, plan: dict) -> bool:
    if not os.path.exists(os.path.join(folder, f"{os.path.basename(folder)}.mp4")):
        return False
    return _read(os.path.join(_seg().work_dir(folder), "joined.json")) == _joined_now(folder, plan)


def join_movie(folder: str, crf: int = 16, extra_pnginfo: dict | None = None) -> str:
    """The movie again with the takes in use now. "" when a shot isn't made yet."""
    seg = _seg()
    plan = _read(os.path.join(folder, "plan.json"))
    n = len(plan.get("shots") or [])
    if not n or not all(seg._is_done(folder, k) for k in range(1, n + 1)):
        return ""
    video = seg.LCH3Assemble().assemble(plan, 8, 15, crf, extra_pnginfo=extra_pnginfo)["result"][0]
    final = os.path.join(folder, f"{os.path.basename(folder)}.mp4")
    try:
        shutil.copy2(video, final)
    except OSError as exc:
        raise ValueError(f"The finished movie was not updated (is it open in a player?): {exc}")
    note_joined(folder, plan)
    return final
