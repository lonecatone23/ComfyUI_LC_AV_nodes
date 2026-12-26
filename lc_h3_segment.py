"""
LC H3 Segment / LC H3 Segment Save / LC H3 Assemble
---------------------------------------------------
Makes a long MiniMax H3 video one short segment per queue run, from an
LC Vision Showrunner plan (output/LC_H3/<project>/plan.json).

- Segment: builds the conditioning + empty AV latent for one segment. A
  CONTINUE segment anchors the previous segment's saved tail (last
  `overlap` frames, video and audio) at frame 0 as a MiniMax H3 guide, so the
  motion carries straight on. Wire its outputs into a normal sampler.
- Segment Save: decodes the sampled segment, saves a preview mp4, the part
  that goes into the final video (overlap cut off), and the new tail.
- Assemble: joins the saved parts into one mp4 with ffmpeg (nothing is held
  in RAM), with a tiny audio fade at every join.

Files per segment in the project folder: seg_001.mp4 (whole segment),
seg_001_part.mp4 (for the final video), seg_001_tail.mp4 + seg_001_tail.wav
(the handoff to the next segment) and seg_001.json (settings, seed, prompt).
"""

from __future__ import annotations

import threading
import functools
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np
import torch

import folder_paths
import comfy.model_management
import comfy.nested_tensor
import comfy.utils
import node_helpers
from comfy_extras.nodes_audio import vae_decode_audio
from comfy_extras.nodes_minimax_h3 import _empty_av_latent, _encode_ref_audio, _resize

from .lc_av_media import audio_parts
from . import lc_h3_background as _background
from . import lc_h3_seam_audio as _seam_audio
from . import lc_h3_takes as _takes
from .lc_h3_refs import REFS_TYPE, frame_look, strip_clothes, subset as _refs_subset
from .lc_save_video import BT709_TAGS, _ffmpeg_bin, _write_wav, bt709_vf, comfy_tags, metadata_args

PLAN_TYPE = "LC_H3_PLAN"
NL = chr(10)
SEGMENT_TYPE = "LC_H3_SEGMENT"
FPS = 24
TIME_PER_SECOND = 40.0  # H3 time axis: 5/3 per video frame at 24 fps = 1 per audio latent frame at 40 fps
_STAMP_RE = re.compile(r"(\d+(?:\.\d+)?)(\s*seconds)")


def _patch_ref_gap():
    """H3 lays references on its timeline right before frame 0, so the video reads them as "the moment just
    before" and opens on them. A reference block carrying "lc_time_gap" pushes the target (and its guide
    frames) that much later on the time axis, leaving a gap after the references. Blocks without the key
    are untouched, so stock H3 behaves exactly as before."""
    try:
        import comfy.ldm.minimax.model as mm
    except Exception:
        return
    if getattr(mm.PackedLayout, "_lc_gap", False):
        return
    orig = mm.PackedLayout.__init__

    def init(self, text_len, latent_t, latent_h, latent_w, audio_t, keyframes=None, refs=None):
        orig(self, text_len, latent_t, latent_h, latent_w, audio_t, keyframes=keyframes, refs=refs)
        gap = max((float(b.get("lc_time_gap", 0.0)) for b in (refs or ())), default=0.0)
        if gap > 0:
            for start, stop, kind in self.segments:
                if kind in ("cond", "cond_audio", "audio", "video"):
                    self.position_ids[start:stop, 0] += gap

    mm.PackedLayout.__init__ = init
    mm.PackedLayout._lc_gap = True


_patch_ref_gap()


def project_dir(project: str) -> str:
    """Same folder rule as LC Vision Showrunner."""
    safe = re.sub(r"[^A-Za-z0-9 _.-]", "_", (project or "").strip())
    if not safe.strip(" ."):  # "" / "." / ".." would be LC_H3 itself or the output folder
        safe = "untitled"
    return os.path.join(folder_paths.get_output_directory(), "LC_H3", safe)


_WORK_SEEN = set()


def work_dir(folder: str) -> str:
    """Everything a project makes along the way lives in <project>/takes/, so the top of the folder is only
    project.json, plan.json and the finished movie. An older project's loose files (and an earlier work/ folder) move
    in there the first time it is touched."""
    takes = os.path.join(folder, "takes")
    if folder not in _WORK_SEEN and os.path.isdir(folder):
        name = os.path.basename(folder)
        loose = [os.path.join(folder, f) for f in os.listdir(folder)
                 if os.path.isfile(os.path.join(folder, f)) and (re.match(r"seg_\d{3}", f) or f.startswith("cast_")
                                                                   or f == "seams.json" or f.startswith(name + "_full"))]
        old_work = os.path.join(folder, "work")
        if os.path.isdir(old_work):
            loose += [os.path.join(old_work, f) for f in os.listdir(old_work)]
        if loose:
            os.makedirs(takes, exist_ok=True)
            for f in loose:
                os.replace(f, os.path.join(takes, os.path.basename(f)))
            print(f"[LC H3] Tidied {os.path.basename(folder)}: {len(loose)} working files moved into takes/.")
        if os.path.isdir(old_work) and not os.listdir(old_work):
            os.rmdir(old_work)
        _WORK_SEEN.add(folder)
    if os.path.isdir(folder):
        os.makedirs(takes, exist_ok=True)
    return takes


def project_size(folder: str):
    """(width, height) the project is made at now (size.json), or None."""
    try:
        with open(os.path.join(folder, "size.json"), encoding="utf-8") as f:
            j = json.load(f)
        return int(j["width"]), int(j["height"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def note_first_size(folder: str, width: int, height: int):
    """The size the project is made at, kept in <project>/size.json so a reloaded workflow can't lose it. Written
    every run at the size it runs at: a new size makes every shot made at the old one count as changed, so LC H3 Make
    makes them again on the first Run after the change (Coffee Date take 2: 1312x768 -> 1696x928 left shots 4-6 at
    the old size). The Story panel shows it."""
    path = os.path.join(folder, "size.json")
    if not os.path.isdir(folder) or project_size(folder) == (int(width), int(height)):
        return
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"width": int(width), "height": int(height)}, f)
    except OSError:  # a read-only folder: the panel falls back to the oldest segment
        pass


def _seg_path(folder: str, index: int, suffix: str) -> str:
    return os.path.join(work_dir(folder), f"seg_{index:03d}{suffix}")


def _is_done(folder: str, index: int) -> bool:
    return os.path.exists(_seg_path(folder, index, ".json")) and os.path.exists(_seg_path(folder, index, "_part.mp4"))


def _warn_ui(project: str, message: str, title: str = "", life: int = 0):
    """A problem the chain carries on through (the join failed): a toast in the browser that queued the run. Sticky
    unless life (ms) is given; title replaces "<project> not joined"."""
    try:
        from server import PromptServer
        PromptServer.instance.send_sync("lc_h3_join_failed", {"project": project, "message": message, "title": title, "life": life},
                                        getattr(PromptServer.instance, "client_id", None))
    except Exception:
        pass


def _tell_ui(data: dict):
    """Segment Save -> the browser: how many segments are left, so make: all remaining knows whether to queue the next."""
    try:
        from server import PromptServer
        # only the browser that queued this run: every open tab with the workflow would queue the next segment
        PromptServer.instance.send_sync("lc_h3_segment_saved", data, getattr(PromptServer.instance, "client_id", None))
    except Exception:
        pass


MAKING = {}  # the shot LC H3 Make is on right now ({} = none): the board and the node show it, also after a page reload


def _now_making(plan: dict, i: int, make: str, more: list) -> None:
    """Make -> the browser: which shot it starts, by the number on its card, and how many come after it by themselves."""
    shots = plan.get("shots") or []
    folder, shot = project_dir(plan.get("project", "")), shots[i - 1]
    todo = set(more) if make == "redo" else set(more) | {k for k in range(1, len(shots) + 1) if not _is_done(folder, k)}
    MAKING.clear()
    MAKING.update({"project": plan.get("project", ""), "index": i, "shot_id": shot.get("shot_id") or "",
                   "label": str(shot.get("label") or shot.get("shot") or i), "left": len(todo - {i})})
    try:
        from server import PromptServer
        PromptServer.instance.send_sync("lc_h3_making", dict(MAKING), getattr(PromptServer.instance, "client_id", None))
    except Exception:
        pass


def _resolve_index(plan: dict, index: int) -> int:
    count = len(plan.get("shots", []))
    folder = project_dir(plan.get("project", ""))
    if index > 0:
        i = want = min(index, count)
        shots = plan.get("shots", [])
        # a CONTINUE needs the segment before it: step back to the first one of that run that isn't made yet
        while i > 1 and shots[i - 1].get("mode") == "CONTINUE" and not _is_done(folder, i - 1):
            i -= 1
        if i != want:
            print(f"[LC H3] index {index}: segment {want} carries on from segment {i}, which isn't made yet, so segment {i} is made first."
                  " Set index to 0 to make the segments in order.")
        return i
    for i in range(1, count + 1):
        if not _is_done(folder, i):
            return i
    return count


def _latent_tail(path: str, frames: int, width: int, height: int) -> dict | None:
    """The previous segment's tail sliced straight out of its saved latent, video and audio, instead of the mp4 -> VAE
    round trip. None = no usable latent: use the mp4 tail."""
    if not os.path.exists(path):
        return None
    try:
        sd = comfy.utils.load_torch_file(path)
        video, audio = sd["video"], sd["audio"]
    except Exception as e:  # a torn or older latent file: the mp4 tail still works
        print(f"[LC H3] latent tail: can't read {os.path.basename(path)} ({e}), using the mp4 tail")
        return None
    return _tail_from_latent(video, audio, frames, width, height)


def _tail_from_latent(video, audio, frames: int, width: int, height: int, clip_frames: int | None = None) -> dict | None:
    """The last `frames` frames of an H3 AV latent (video + audio) as a keyframe at frame 0. clip_frames: the decoded
    clip's length, which has to match the latent (LC H3 Extend). None = it doesn't line up: re-encode the frames."""
    from comfy.ldm.minimax.model import FRAME_PER_TOKEN, FRAME_RESCALE
    if video.ndim == 4:
        video, audio = video[None], audio[None]
    if video.shape[3] * 16 != height or video.shape[4] * 16 != width:
        print(f"[LC H3] latent tail: size changed ({video.shape[4] * 16}x{video.shape[3] * 16}), using the mp4 tail")
        return None
    if clip_frames is not None and sum(FRAME_PER_TOKEN[k % 5] for k in range(video.shape[2])) != clip_frames:
        print(f"[LC H3] latent tail: the latent isn't the {clip_frames}-frame clip, re-encoding its ending")
        return None
    steps, covered = 0, 0
    while covered < frames:
        covered += FRAME_PER_TOKEN[steps % 5]
        steps += 1
    start = video.shape[2] - steps
    if covered != frames or start < 0 or start % 5:
        print(f"[LC H3] latent tail: {frames} frames don't line up with the latent grid, using the mp4 tail")
        return None
    a_steps = int(round(frames * FRAME_RESCALE))
    print(f"[LC H3] latent tail: {steps} video steps ({frames} frames) + {a_steps} audio steps from the saved latent")
    return {"resolved_frame_index": 0, "latent": video[:, :, start:].float().contiguous(),
            "audio_latent": audio[..., -a_steps:].float().contiguous()}


def _frames(plan: dict):
    seg = int(round(plan["segment_s"] * FPS))
    ovl = int(round(plan["overlap_s"] * FPS))
    return seg, ovl


def _video_size(width, height) -> tuple[int, int]:
    """A video size as two whole numbers in a sane range. It can come from a project file (an imported project too) and
    ends up in an ffmpeg filter, so nothing but a number may get through."""
    try:
        w, h = int(width), int(height)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("[LC H3] The video size saved with this project isn't a number.") from None
    if not (16 <= w <= 16384 and 16 <= h <= 16384):
        raise ValueError(f"[LC H3] The video size saved with this project is out of range: {w} x {h}.")
    return w, h


def _middle_frame(path: str, width: int, height: int, frames: int) -> torch.Tensor | None:
    """The middle frame of an mp4 (frames long) as IMAGE [1, H, W, 3], or None."""
    width, height = _video_size(width, height)
    raw = subprocess.run([_ffmpeg_bin(), "-v", "error", "-ss", f"{max(0, frames // 2) / FPS:.3f}", "-i", path,
                          "-vf", f"scale={width}:{height}", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True).stdout
    if len(raw) < width * height * 3:
        return None
    return torch.from_numpy(np.frombuffer(raw[:width * height * 3], np.uint8).reshape(1, height, width, 3).astype(np.float32) / 255.0)


def _place_of(action: str) -> str:
    line = next((ln for ln in str(action or "").split("\n") if ln.strip().lower().startswith("place:")), "")
    return _norm_words(line.split(":", 1)[1]) if ":" in line else ""


def _place_key(shot: dict) -> str:
    """Where a segment is: the Shot List's place name when the plan has one, else its Place line."""
    return "@" + _norm_words(shot["place_name"]) if shot.get("place_name") else _place_of(shot.get("action", ""))


def _same_place(a: str, b: str) -> bool:
    import difflib

    if a.startswith("@") or b.startswith("@"):  # place names: exact
        return a == b
    return bool(a and b) and (a == b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.75)


def _place_groups(plan: dict) -> list:
    """A place number per shot (None = the shot doesn't say). Place names group exactly. Without them, Place lines
    group by wording, and a one-place story keeps one place: when one group holds at least two thirds of the shots and
    the rest are odd ones out (a Place line the planner filled with camera words), those join it."""
    shots = plan.get("shots", [])
    keys = [_place_key(sh) for sh in shots]
    reps, ids = [], []
    for k in keys:
        if not k:
            ids.append(None)
            continue
        g = next((n for n, r in enumerate(reps) if _same_place(k, r)), None)
        if g is None:
            reps.append(k)
            g = len(reps) - 1
        ids.append(g)
    if not any(sh.get("place_name") for sh in shots) and len(reps) > 1:
        sizes = [ids.count(g) for g in range(len(reps))]
        big = max(range(len(reps)), key=lambda g: sizes[g])
        if sizes[big] * 3 >= 2 * sum(sizes) and all(sizes[g] == 1 for g in range(len(reps)) if g != big):
            ids = [None if g is None else big for g in ids]
    return ids


_OUTDOOR_RE = re.compile(r"\b(outside|outdoors?|street|sidewalk|curb|road|highway|alley|parking|exterior|plaza|"
                         r"beach|park|field|forest|desert|bridge)\b", re.I)
_MOVING_RE = re.compile(r"\b(track(s|ing)?|follow(s|ing)?|chas(e|es|ing)|pan(s|ning)?|run(s|ning)?|sprint(s|ing)?|"
                        r"rac(e|es|ing)|jump(s|ing)?|driv(e|es|ing)|drove|pulls? up|screech(es|ing)?|speed(s|ing)?|"
                        r"tears? away|dives?|flee(s|ing)?|crash(es|ing)?)\b", re.I)


def _moving_outdoors(shot: dict) -> bool:
    """An outdoor shot where things move (a van pulling up, people running): a layout anchor would freeze it into the
    anchor's frame, so it gets the anchor as setting (the place and its light) instead."""
    where = (shot.get("place_name") or "") + " " + _place_of(shot.get("action", ""))
    return bool(_OUTDOOR_RE.search(where)) and bool(_MOVING_RE.search(shot.get("action", "")))


_CLOSE_RE = re.compile(r"\b(extreme\s+)?close[- ]?ups?\b", re.I)


def _is_close_up(action: str) -> bool:
    cam = next((ln for ln in str(action or "").split("\n") if ln.strip().lower().startswith("camera:")), "")
    return bool(_CLOSE_RE.search(cam))


def _scene_anchor(plan: dict, folder: str, i: int, width: int, height: int, empty_first: bool = False):
    """hold_scene: the first saved shot AT THE SAME PLACE that isn't a close-up (that place's establishing shot), as
    (segment number, its middle frame, its part's mtime). Later shots there keep the room: who sits where, the table,
    the window. A new place gets its own anchor the first time it is made (the street = anchor 1, the café = anchor 2,
    and back to the street uses 1 again). empty_first: a shot whose Camera line names none of the cast wins (a
    setting anchor should show the place, not people who would walk into the new shot). None when there is none yet."""
    groups = _place_groups(plan)
    here = groups[i - 1]
    names = _cast_names(plan)
    order = list(range(1, i))
    if empty_first:
        def _cam(k):
            return next((ln for ln in plan["shots"][k - 1].get("action", "").split("\n") if ln.strip().lower().startswith("camera:")), "")
        order.sort(key=lambda k: any(re.search(rf"\b{re.escape(n)}\b", _cam(k), re.I) for n in names))
    for k in order:
        sh = plan["shots"][k - 1]
        if here is not None and groups[k - 1] != here:
            continue
        if not _is_close_up(sh.get("action", "")) and _is_done(folder, k):
            part = _seg_path(folder, k, "_part.mp4")
            with open(_seg_path(folder, k, ".json"), encoding="utf-8") as f:
                frames = int(json.load(f).get("part_frames", 85))
            img = _middle_frame(part, width, height, frames)
            if img is not None:
                return k, img, os.path.getmtime(part)
    return None


def _room_from(folder: str, i: int):
    """Segment i's Room from (plan.json, set with ✎ on the Proof Sheet): None = auto, 0 = none, k = segment k."""
    try:
        with open(os.path.join(folder, "plan.json"), encoding="utf-8") as f:
            v = json.load(f)["shots"][i - 1].get("anchor_from")
        return None if v is None else int(v)
    except Exception:
        return None


def _anchor_of(folder: str, k: int, width: int, height: int):
    """Segment k's middle frame as the room picture, like _scene_anchor, or None when it isn't made."""
    if not _is_done(folder, k):
        return None
    part = _seg_path(folder, k, "_part.mp4")
    with open(_seg_path(folder, k, ".json"), encoding="utf-8") as f:
        frames = int(json.load(f).get("part_frames", 85))
    img = _middle_frame(part, width, height, frames)
    return (k, img, os.path.getmtime(part)) if img is not None else None


def _read_mp4_frames(path: str, width: int, height: int) -> torch.Tensor:
    """mp4 -> IMAGE tensor [N, H, W, 3] via ffmpeg (scaled to the canvas)."""
    width, height = _video_size(width, height)
    cmd = [_ffmpeg_bin(), "-v", "error", "-i", path, "-vf", f"scale={width}:{height}:flags=lanczos",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)
    return torch.from_numpy(arr.astype(np.float32) / 255.0)


def _encode(frames_u8, dest, crf, pix_fmt="yuv420p", audio=None):
    """rgb frames (+ optional audio) -> h264 mp4. No -shortest: AAC padding would make
    ffmpeg drop the last video frame, and a lost frame per segment adds up."""
    n, h, w, _c = frames_u8.shape
    tmp = tempfile.mkdtemp(prefix="lc_h3_")
    try:
        raw = os.path.join(tmp, "frames.rgb")
        frames_u8.tofile(raw)
        cmd = [_ffmpeg_bin(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", raw]
        wave, sr = audio_parts(audio)
        if wave is not None and sr > 0:
            wav = os.path.join(tmp, "a.wav")
            _write_wav(wav, wave, sr)
            cmd += ["-i", wav, "-c:a", "aac", "-b:a", "192k"]
        cmd += ["-vf", bt709_vf(), "-c:v", "libx264", "-crf", str(int(crf)), "-pix_fmt", pix_fmt] + BT709_TAGS + ["-movflags", "+faststart", dest]
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode:  # say why (e.g. the old file is open in a player), not just "exit status 1"
            err = res.stderr.decode("utf-8", "replace").strip()[-400:]
            raise RuntimeError(f"[LC H3] ffmpeg could not write {dest}: {err}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _read_wav(path: str) -> dict:
    import wave as wavmod
    with wavmod.open(path, "rb") as w:
        ch, sr, n = w.getnchannels(), w.getframerate(), w.getnframes()
        pcm = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch).T.astype(np.float32) / 32767.0
    return {"waveform": torch.from_numpy(pcm).unsqueeze(0), "sample_rate": sr}


def _color_match(frames: torch.Tensor, ref: torch.Tensor, strength: float) -> torch.Tensor:
    """Pull the tail's per-channel mean / contrast toward segment 1 (drift guard)."""
    if strength <= 0 or ref is None:
        return frames
    fm, fs = frames.mean(dim=(0, 1, 2)), frames.std(dim=(0, 1, 2)) + 1e-5
    rm, rs = ref.mean(dim=(0, 1, 2)), ref.std(dim=(0, 1, 2)) + 1e-5
    matched = (frames - fm) / fs * rs + rm
    return (frames + (matched - frames) * strength).clamp(0, 1)


CARRY_LUMA = 6 / 255  # color carry caps per segment: brightness (6 codes), color cast (4 codes), saturation (6 %)
CARRY_CAST = 4 / 255
CARRY_SAT = 0.06


def _color_carry(kf: dict, vae, ref: torch.Tensor | None, strength: float) -> str:
    """Color carry for a tail sliced from the saved latent (that path never went through pixels, so color_match had
    nothing to work on). Decode the carried frames once, pull brightness / cast / saturation a little toward the start
    of the scene (capped), encode the corrected AND the plain frames and add only the difference to the latent: the
    VAE round trip's own error cancels out. The difference is smoothed (it's a global change) and eases in over the
    carried frames, so the old ending still blends in and the full pull lands where the new frames start. -> note or ''."""
    if strength <= 0 or ref is None or ref.numel() == 0:
        return ""
    lat = kf["latent"]
    try:
        px = vae.decode(lat)
        if px.ndim == 5:
            px = px.reshape(-1, *px.shape[-3:])
        px = px.float().clamp(0, 1).cpu()
        ref = ref.float().cpu()
        w = torch.tensor([0.2126, 0.7152, 0.0722])
        y, yr = (px * w).sum(-1, keepdim=True), (ref * w).sum(-1, keepdim=True)
        ch, chr_ = px - y, ref - yr
        d_y = float(((yr.mean() - y.mean()) * strength).clamp(-CARRY_LUMA, CARRY_LUMA))
        d_c = ((chr_.mean(dim=(0, 1, 2)) - ch.mean(dim=(0, 1, 2))) * strength).clamp(-CARRY_CAST, CARRY_CAST)
        sat, sat_r = ch.abs().mean() + 1e-4, chr_.abs().mean() + 1e-4
        k_s = 1 + float(((sat_r / sat - 1) * strength).clamp(-CARRY_SAT, CARRY_SAT))
        fixed = (y + d_y + ch * k_s + d_c).clamp(0, 1)
        e_fix, e_raw = vae.encode(fixed), vae.encode(px)
        if e_fix.shape != lat.shape:
            print(f"[LC H3] color carry: re-encoded shape {tuple(e_fix.shape)} != tail {tuple(lat.shape)}, skipped")
            return ""
        delta = (e_fix - e_raw).float()
        b, c, t, hh, ww = delta.shape
        delta = torch.nn.functional.avg_pool2d(delta.permute(0, 2, 1, 3, 4).reshape(b * t, c, hh, ww), 3, 1, 1,
                                               count_include_pad=False).reshape(b, t, c, hh, ww).permute(0, 2, 1, 3, 4)
        x = torch.linspace(0, 1, t, device=delta.device) if t > 1 else torch.ones(1, device=delta.device)
        ease = (x * x * (3 - 2 * x)).view(1, 1, t, 1, 1)
        kf["latent"] = (lat.float() + delta.to(lat.device) * ease.to(lat.device)).contiguous()
    except Exception as e:  # never let the drift guard break a segment
        print(f"[LC H3] color carry skipped: {e}")
        return ""
    note = f"color carry {strength:g}: brightness {d_y * 255:+.1f}, cast {', '.join(f'{v * 255:+.1f}' for v in d_c.tolist())}, saturation {(k_s - 1) * 100:+.1f}%"
    print(f"[LC H3] {note}")
    return note


JOIN_SMOOTH_AFTER = 12  # new frames after a CONTINUE join that the brightness smoothing reaches into (0.5 s)
JOIN_SMOOTH_BEFORE = 6  # and frames of the previous segment before its crossfade


def _smooth_light(win: np.ndarray, size: int = 9) -> np.ndarray:
    """Even out frame-to-frame brightness across a join (the idea of ffmpeg's deflicker, only where it's needed):
    each frame's per-channel mean is pulled toward a running average of its neighbours. The pull fades to nothing at
    both ends of the window, so the frames on either side are untouched and no new step appears. float [N,H,W,3] in,
    uint8 out."""
    n = len(win)
    if n < 3:
        return win.round().clip(0, 255).astype(np.uint8)
    mean = win.reshape(n, -1, 3).mean(1) + 1e-3
    pad = size // 2
    padded = np.pad(mean, ((pad, pad), (0, 0)), mode="edge")
    target = np.stack([padded[k:k + size].mean(0) for k in range(n)])
    taper = np.sin(np.linspace(0, np.pi, n))[:, None]
    gain = np.clip(1 + (target / mean - 1) * taper, 0.85, 1.15).astype(np.float32)  # float32: a float64 window of 1080p frames ran a 64 GB laptop out of RAM
    out = np.empty(win.shape, np.uint8)
    for k in range(n):  # frame by frame: no second full-window copy
        out[k] = (win[k] * gain[k]).round().clip(0, 255)
    return out


def _repair_pin(plan: dict, folder: str, i: int, make: str, redo_after: str, frame_count: int, ovl: int, cont: bool,
                width: int, height: int, vae, audio_vae):
    """Repair in place: redoing one saved segment with "repair (keep
    its ending)" while the next one already continues from it pins the redo's ending to the old ending, video and sound,
    so the next segment still joins and nothing after it has to be made again. -> (keyframe, note) or None."""
    shots = plan.get("shots") or []
    if make != "redo" or not redo_after.startswith("repair") or i >= len(shots) or not _is_done(folder, i) or not _is_done(folder, i + 1):
        return None
    try:
        with open(_seg_path(folder, i + 1, ".json"), encoding="utf-8") as f:
            if json.load(f).get("mode") != "CONTINUE":
                return None
    except Exception:
        return None
    kf = _latent_tail(_seg_path(folder, i, "_latent.safetensors"), ovl, width, height)
    n = ovl
    if kf is None:  # no saved latent (or another size): the old tail mp4 + wav, VAE encoded
        tail_mp4 = _seg_path(folder, i, "_tail.mp4")
        if not os.path.exists(tail_mp4):
            return None
        tail = _read_mp4_frames(tail_mp4, width, height)
        n = min(ovl, tail.shape[0])
        while n > 5 and n % 17 != 5:  # H3 guide clips are 5, 22, 39, 56 ... frames
            n -= 1
        if n < 5:
            return None
        kf = {"latent": vae.encode(tail[-n:])}
        tail_wav = _seg_path(folder, i, "_tail.wav")
        if os.path.exists(tail_wav):
            from comfy.ldm.minimax.model import FRAME_RESCALE
            a_lat, _ = _encode_ref_audio(audio_vae, _read_wav(tail_wav))
            kf["audio_latent"] = a_lat[..., :max(1, int(round(n * FRAME_RESCALE)))]
    room = frame_count - n - (ovl if cont else 0)  # frames of its own between the carried start and the pinned end
    if room < FPS:  # under a second to get from one to the other: too tight to pin, make it the old way
        print(f"[LC H3] Repair segment {i}: too short to pin both ends ({frame_count} frames), made without the end pin.")
        return None
    kf["resolved_frame_index"] = frame_count - n
    return kf, f"ending pinned to the old one, so segment {i + 1} still joins"


def _scene_start(plan: dict, i: int, folder: str = "") -> int:
    """The segment a CONTINUE run grew from: the last CUT at or before i (segment 1 counts as a cut). A segment
    saved as a CUT counts as one even when the plan says CONTINUE."""
    shots = plan.get("shots") or []

    def is_cut(k):
        saved = _load_json(_seg_path(folder, k, ".json")) if folder else None
        return (saved or {}).get("mode", shots[k - 1].get("mode")) != "CONTINUE"

    k = i
    while k > 1 and not is_cut(k):
        k -= 1
    return k




def _look(frames_u8: np.ndarray) -> dict:
    """Average Lab color + contrast of some frames: the numbers the drift check compares."""
    x = frames_u8[:, ::4, ::4].reshape(-1, 3).astype(np.float32) / 255.0
    x = np.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)
    xyz = x @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]], dtype=np.float32)
    xyz /= np.array([0.9505, 1.0, 1.089], dtype=np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    lab_l = 116 * f[:, 1] - 16
    lab_a = 500 * (f[:, 0] - f[:, 1])
    lab_b = 200 * (f[:, 1] - f[:, 2])
    return {"L": round(float(lab_l.mean()), 2), "a": round(float(lab_a.mean()), 2), "b": round(float(lab_b.mean()), 2),
            "contrast": round(float(lab_l.std()), 2)}


FACE_SAME, FACE_CLOSE = 0.55, 0.40  # best of 5 references: the same person scores about 0.8, a drifted face 0.25 to 0.35
FACE_OTHER = 0.25  # under this it is somebody else in the scene (a barista scores 0.0 to 0.22), not her drifting
MIN_FACE_FRAMES = 5  # of the ~21 sampled frames
_FACE_MODELS = {}
_FACE_FILES = {  # models/facerestore, downloaded on first use (OpenCV Zoo, MIT / Apache 2.0)
    "find": ("face_detection_yunet_2023mar.onnx", "face_detection_yunet", "YuNet face finder", "230 KB"),
    "match": ("face_recognition_sface_2021dec.onnx", "face_recognition_sface", "SFace face matcher", "37 MB"),
}
_FACE_RETRY = 300  # seconds before a failed download is tried again (one run asks for the models many times)


def _face_model(which: str):
    """One face model, loaded once: "find" (YuNet) or "match" (SFace). None when it can't be had; the reason is in
    face_off(). A miss isn't kept: the file can be put in place, or the connection come back, without a restart."""
    if _FACE_MODELS.get(which) is not None:
        return _FACE_MODELS[which]
    if time.time() - _FACE_MODELS.get(which + "_tried", -1e9) < _FACE_RETRY and not os.path.exists(_FACE_MODELS.get(which + "_path", "")):
        return None
    name, zoo, label, size = _FACE_FILES[which]
    path = os.path.join(folder_paths.models_dir, "facerestore", name)
    _FACE_MODELS[which + "_path"] = path
    try:
        import cv2

        if not os.path.exists(path):
            from .lc_first_download import download

            download(f"https://github.com/opencv/opencv_zoo/raw/main/models/{zoo}/{name}", path, label, size)
        _FACE_MODELS[which] = (cv2.FaceDetectorYN.create(path, "", (320, 320), 0.7) if which == "find"
                               else cv2.FaceRecognizerSF.create(path, ""))
        _FACE_MODELS.pop(which + "_off", None)
        return _FACE_MODELS[which]
    except comfy.model_management.InterruptProcessingException:
        raise  # Stop was pressed during the download
    except Exception as e:
        _FACE_MODELS[which + "_tried"] = time.time()
        _FACE_MODELS[which + "_off"] = f"{name} {'could not be downloaded' if not os.path.exists(path) else 'could not be opened'} ({e})"
        from .lc_tiny_vae import _notice

        _notice(f"⚠️ H3 face memory is OFF: {_FACE_MODELS[which + '_off']}. Put it in {os.path.dirname(path)}. "
                "Until then people can change from shot to shot.")
        return None


def face_off() -> str:
    """Why face memory is off, or "" when it works (or hasn't been needed yet)."""
    return _FACE_MODELS.get("find_off") or _FACE_MODELS.get("match_off") or ""


def _face_models():
    """(YuNet face finder, SFace face match), or None when either can't be had."""
    det = _face_model("find")
    rec = _face_model("match") if det is not None else None
    return (det, rec) if rec is not None else None


def _frontal_faces(rgb: np.ndarray):
    """[(face row, frontal score)] for every clear front-facing face (0.5% of the frame or more). A face turned
    away, or hair / a reflection read as one, gives a meaningless match, so those are left out."""
    det = _face_model("find")  # finding a face doesn't need the face matcher
    if det is None:
        return []
    bgr = np.ascontiguousarray(rgb[..., ::-1])
    h, w = bgr.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(bgr)
    out = []
    for f in faces if faces is not None else []:
        # landmarks: right eye (4,5), left eye (6,7), nose (8,9); confidence at 14
        eye_dist = abs(f[6] - f[4]) + 1e-3
        if f[2] * f[3] < 0.005 * w * h or f[14] < 0.8 or eye_dist < 0.25 * f[2]:
            continue
        frontal = 1.0 - abs(f[8] - (f[4] + f[6]) / 2) / eye_dist
        level = 1.0 - abs(f[7] - f[5]) / eye_dist  # eyes level, not a tilted head
        if frontal < 0.55:
            continue
        out.append((f, float(f[14]) * frontal * max(0.0, level) * float(np.sqrt(f[2] * f[3] / (w * h)))))
    return out


def _face_features(rgb: np.ndarray) -> list:
    """SFace features of every clear front-facing face in the frame (other people included)."""
    pair = _face_models()
    if pair is None:
        return []
    bgr = np.ascontiguousarray(rgb[..., ::-1])
    return [pair[1].feature(pair[1].alignCrop(bgr, f)) for f, _ in _frontal_faces(rgb)]


def _best_face_frames(frames_u8: np.ndarray, count: int = 5, apart: int = 12) -> list:
    """Indexes of the frames with the clearest front-facing face, at least `apart` frames from each other, so the
    references cover a few moments (expressions, hood up and down) instead of one."""
    scored = []
    for k in range(0, len(frames_u8), 3):
        faces = _frontal_faces(frames_u8[k])
        if faces:
            scored.append((max(sc for _, sc in faces), k))
    picked = []
    for sc, k in sorted(scored, reverse=True):
        if all(abs(k - p) >= apart for p in picked):
            picked.append(k)
        if len(picked) == count:
            break
    return picked


def _best_face_frame(frames_u8: np.ndarray):
    """The single clearest front-facing face frame, or None."""
    picked = _best_face_frames(frames_u8, 1)
    return picked[0] if picked else None


def _face_refs(frames_u8: np.ndarray) -> np.ndarray | None:
    """Up to 5 reference faces (SFace features) from segment 1: the largest clear face of its best frames."""
    pair = _face_models()
    if pair is None:
        return None
    feats = []
    for k in _best_face_frames(frames_u8):
        faces = _frontal_faces(frames_u8[k])
        f = max(faces, key=lambda t: t[0][2] * t[0][3])[0]
        bgr = np.ascontiguousarray(frames_u8[k][..., ::-1])
        feats.append(pair[1].feature(pair[1].alignCrop(bgr, f)).reshape(-1))
    return np.stack(feats) if feats else None


def _frame_match(pair, refs: np.ndarray, rgb: np.ndarray):
    """Best match of any clear face in the frame against any reference, or None with no clear face."""
    best = None
    for ft in _face_features(rgb):
        for r in refs:
            m = float(pair[1].match(r.reshape(1, -1).astype(np.float32), ft, 0))  # 0 = cosine
            best = m if best is None else max(best, m)
    return best


def _pic_face_refs(images: list) -> np.ndarray | None:
    """SFace features of the largest clear face in each reference picture (the Reference Assembler's face pictures)."""
    pair = _face_models()
    if pair is None:
        return None
    # your own picture is a portrait you chose: any clear face counts (a beard or grey hair scores lower than the
    # 0.8 the video frames need), the largest one wins
    det, feats = pair[0], []
    det.setScoreThreshold(0.5)
    try:
        for img in images:
            rgb = (img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            bgr = np.ascontiguousarray(rgb[..., ::-1])
            det.setInputSize((bgr.shape[1], bgr.shape[0]))
            _, faces = det.detect(bgr)
            if faces is None or not len(faces):
                continue
            f = max(faces, key=lambda t: t[2] * t[3])
            feats.append(pair[1].feature(pair[1].alignCrop(bgr, f)).reshape(-1))
    finally:
        det.setScoreThreshold(0.7)
    return np.stack(feats) if feats else None


def _face_score(frames_u8: np.ndarray, refs_path):
    """How much the main person matches segment 1: per frame the best match of any face against any reference
    (so a passer-by or a new expression doesn't count against her), then the median over the segment. Frames where
    the only clear face is somebody else (under FACE_OTHER, e.g. the barista while she has her back to us) are
    left out instead of scored as drift."""
    pair = _face_models()
    if pair is None:
        return None
    if isinstance(refs_path, np.ndarray):
        refs = refs_path
    elif refs_path and os.path.exists(refs_path):
        refs = np.load(refs_path)
    else:
        return None
    scores, others = [], 0
    for k in range(0, len(frames_u8), 6):
        best = _frame_match(pair, refs, frames_u8[k])
        if best is None:
            continue
        if best < FACE_OTHER:
            others += 1
        else:
            scores.append(best)
    if len(scores) < MIN_FACE_FRAMES:
        return {"match": None, "frames": len(scores), "others": others}  # from behind, too small or someone else: nothing fair to compare
    return {"match": round(float(np.median(scores)), 3), "low": round(float(np.percentile(scores, 10)), 3),
            "frames": len(scores), "others": others}


def _needs_reanchor(folder: str, i: int, width: int, height: int) -> str:
    """Why segment i (a CONTINUE) should get the memory too, or "" when its guide frames carry the face fine."""
    prev = _load_json(_seg_path(folder, i - 1, ".json")) or {}
    m = (prev.get("face") or {}).get("match")
    if m is not None and m < FACE_CLOSE:
        return f"segment {i - 1}'s face drifted ({m:.2f})"
    tail = _seg_path(folder, i - 1, "_tail.mp4")
    if _face_models() is None or not os.path.exists(tail):
        return ""
    fr = (_read_mp4_frames(tail, width, height) * 255.0).round().to(torch.uint8).numpy()
    refs_path = _seg_path(folder, 1, "_face_refs.npy")
    if os.path.exists(refs_path):  # the main person's face, not just any face (a barista facing us doesn't carry the look on)
        pair, refs = _face_models(), np.load(refs_path)
        seen = sum(1 for k in range(0, len(fr), 5) if (_frame_match(pair, refs, fr[k]) or -1.0) >= FACE_OTHER)
    else:
        seen = sum(1 for k in range(0, len(fr), 5) if _frontal_faces(fr[k]))
    return "" if seen >= 3 else f"no clear face at the end of segment {i - 1}"


def _load_json(path: str):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _json_plain(o):
    """numpy scalars / arrays -> plain Python (a numpy bool in the seam report broke the join: 'bool is not JSON serializable')."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def _save_json(path: str, data, **kw):
    """Write json to a temp file, then swap it in: the Proof Sheet never reads a half-written file."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, default=_json_plain, **kw)
    os.replace(tmp, path)


HEAD_SIDE = 384  # memory head clip size: small, and only the face, hair and hood, never the place


def _head_crop(frames_u8: np.ndarray) -> np.ndarray | None:
    """The memory clip cropped to the main person's head (one fixed square over the whole clip), resized to
    HEAD_SIDE. A full-frame memory carries its background, so every cut opened in segment 1's location."""
    boxes = []
    for fr in frames_u8:
        faces = _frontal_faces(fr)
        if faces:
            f = max(faces, key=lambda t: t[0][2] * t[0][3])[0]
            boxes.append((f[0], f[1], f[0] + f[2], f[1] + f[3]))
    if not boxes:
        return None
    b = np.array(boxes, dtype=np.float32)
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    h, w = frames_u8.shape[1:3]
    side = min(min(h, w), max(x1 - x0, y1 - y0) * 1.9)  # head, hair and hood, a little shoulder
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 + 0.05 * side
    left = int(min(max(0, cx - side / 2), w - side))
    top = int(min(max(0, cy - side / 2), h - side))
    crop = frames_u8[:, top:top + int(side), left:left + int(side)]
    t = torch.from_numpy(crop.astype(np.float32) / 255.0).movedim(-1, 1)
    t = torch.nn.functional.interpolate(t, size=(HEAD_SIDE, HEAD_SIDE), mode="bicubic", align_corners=False).clamp(0, 1)
    return (t.movedim(1, -1) * 255.0).round().to(torch.uint8).numpy()


def _any_faces(rgb: np.ndarray) -> list:
    """Every confident face box (x0, y0, x1, y1), profiles included."""
    pair = _face_models()
    if pair is None:
        return []
    det = pair[0]
    bgr = np.ascontiguousarray(rgb[..., ::-1])
    h, w = bgr.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(bgr)
    return [(f[0], f[1], f[0] + f[2], f[1] + f[3]) for f in (faces if faces is not None else [])
            if f[14] >= 0.7 and f[2] * f[3] >= 0.003 * w * h]


def _solo_head_crop(frames_u8: np.ndarray) -> np.ndarray | None:
    """A close-up's subject: the largest face in each frame (profiles too), centred on the median box, so a few frames
    where someone else is bigger can't drag the crop between two people."""
    boxes = []
    for fr in frames_u8:
        faces = _any_faces(fr)
        if faces:
            boxes.append(max(faces, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])))
    if not boxes:
        return None
    b = np.array(boxes, dtype=np.float32)
    cx, cy = np.median((b[:, 0] + b[:, 2]) / 2), np.median((b[:, 1] + b[:, 3]) / 2)
    size = float(np.median(np.maximum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1])))
    h, w = frames_u8.shape[1:3]
    side = min(min(h, w), size * 1.8)
    cy += 0.05 * side
    left = int(min(max(0, cx - side / 2), w - side))
    top = int(min(max(0, cy - side / 2), h - side))
    crop = frames_u8[:, top:top + int(side), left:left + int(side)]
    t = torch.from_numpy(crop.astype(np.float32) / 255.0).movedim(-1, 1)
    t = torch.nn.functional.interpolate(t, size=(HEAD_SIDE, HEAD_SIDE), mode="bicubic", align_corners=False).clamp(0, 1)
    return (t.movedim(1, -1) * 255.0).round().to(torch.uint8).numpy()


def _style_for(style: str, name: str, names: dict) -> str:
    """The STYLE block for a shot of one person: drop the clauses that describe the others ("a woman in her late
    thirties ..." in his close-up), keep the rest (camera, look)."""
    others = {n: g for n, g in names.items() if n != name}
    if not others:
        return style
    words = set(others) | {g for g in others.values() if g != names.get(name)}
    parts = re.split(r"(?<=[.;])\s+", style)
    keep = [x for x in parts if not any(re.search(rf"\b{re.escape(wd)}\b", x, re.I) for wd in words)]
    return " ".join(keep).strip() or style


_PERSON_CLAUSE_RE = re.compile(r"\b(man|woman|boy|girl|guy|lady)\b", re.I)
_PEOPLE_WORDS_RE = re.compile(r"\b(he|she|him|her|his|hers|they|them|their|man|woman|men|women|boy|girl|guy|lady)\b", re.I)
_STOP = {"a", "an", "the", "in", "with", "and", "of", "his", "her", "wearing", "under", "on", "black", "dark", "man", "woman"}


def _style_cast(style: str, plan: dict, action: str) -> str:
    """The STYLE block goes into every segment, and every person it describes shows up. Keep only the people this
    segment names; a segment that names nobody and mentions no person (a van pulling up) keeps no one. Clauses that
    don't name anyone ("a stocky man in a grey hoodie") are matched to the cast by gender and look words. The camera
    and look clauses always stay."""
    names = _cast_names(plan)
    if len(names) < 1 or not style:
        return style
    here = {n for n in names if re.search(rf"\b{re.escape(n)}\b", action, re.I)}
    if not here and _PEOPLE_WORDS_RE.search(re.sub(r"[\"“][^\"”]*[\"”]", "", _action_body(action))):
        return style  # someone is in it, unnamed ("she walks in"): keep everyone
    story = plan.get("story", "")
    looks = {}
    for n in names:
        m = re.search(rf"\b{re.escape(n)},\s+an?\s+(.*?)(?=\b(?:{'|'.join(map(re.escape, names))}),\s+an?\s|$)", story, re.S)
        looks[n] = {w for w in re.findall(r"[a-z]+", (m.group(1) if m else "").lower()) if w not in _STOP}

    def owner(clause: str):
        named = [n for n in names if re.search(rf"\b{re.escape(n)}\b", clause, re.I)]
        if named:
            return named[0]
        g = _PERSON_CLAUSE_RE.search(clause)
        if not g:
            return None
        words = {w for w in re.findall(r"[a-z]+", clause.lower()) if w not in _STOP}
        same = [n for n in names if _GENDER.get(names[n], names[n]) == _GENDER.get(g.group(1).lower(), g.group(1).lower())]
        return max(same or names, key=lambda n: len(looks[n] & words))

    parts = re.split(r"(?<=[.;])\s+", style)
    keep = [x for x in parts if (o := owner(x)) is None or o in here]
    return " ".join(keep).strip()


_GENDER = {"man": "m", "guy": "m", "boy": "m", "woman": "f", "lady": "f", "girl": "f"}


def _action_body(action: str) -> str:
    """The timed part of a segment, after the Place / Holding / Sound / Camera lines."""
    return "\n".join(ln for ln in str(action or "").split("\n")
                     if not re.match(r"\s*(place|holding|sound)\s*:", ln, re.I))


def _beats_only(action: str) -> str:
    """The timed beats alone, without the Place / Holding / Sound / Camera lines ("close-up of Nova" names the shot,
    not who else is in it)."""
    return "\n".join(ln for ln in str(action or "").split("\n")
                     if not re.match(r"\s*(place|holding|sound|camera)\s*:", ln, re.I))


def _read_mp4_native(path: str) -> torch.Tensor:
    """mp4 -> IMAGE tensor at the file's own size."""
    # ffmpeg -i prints the stream size (ffprobe isn't always there, imageio-ffmpeg ships ffmpeg only)
    info = subprocess.run([_ffmpeg_bin(), "-hide_banner", "-i", path], capture_output=True, text=True).stderr
    size = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", info)
    if size is None:  # missing or broken clip: say which one
        raise ValueError(f"[LC H3] Can't read the video {path} (missing or broken).")
    w, h = (int(v) for v in size.groups())
    return _read_mp4_frames(path, w, h)


def _portrait_crop(frame: np.ndarray) -> np.ndarray:
    """3:4 crop around the busiest (most detailed) columns, where the person usually is. A full frame
    from the video reads to H3 as a frame to open on; a portrait crop reads as a picture of someone."""
    h, w = frame.shape[:2]
    cw = min(w, int(h * 0.75))
    g = frame.astype(np.float32).mean(axis=2)
    energy = np.abs(np.diff(g, axis=0)).sum(axis=0)
    energy = np.convolve(energy, np.ones(cw, dtype=np.float32), mode="valid")
    x = int(np.argmax(energy)) if len(energy) else 0
    return frame[:, x:x + cw]


def _ref_size(h: int, w: int, width: int, height: int):
    """Same sizing as MiniMax H3 Reference to Video's 'match': down to the canvas area, keep aspect."""
    scale = min(1.0, math.sqrt((width * height) / (w * h)))
    return max(32, round(w * scale / 32) * 32), max(32, round(h * scale / 32) * 32)


_SPOKEN = re.compile(r'[\u201c"]([^\u201d"]+)[\u201d"]')
_MOUTH = re.compile(r",?\s*(?:with\s+)?(?:(?:his|her|their)\s+)?(?:mouth|lips)\s+(?:slightly\s+)?(?:open|opening|parted|parting)"
                    r"(?:\s+(?:as if about to speak|in [^,.;]+))?|,?\s*as if about to speak", re.I)


def _silent(text: str) -> str:
    """A segment without a line: nobody speaks. "The only voice is the quoted line" with no quoted line, or a mouth
    "slightly open as if about to speak", makes H3 invent talking (gibberish)."""
    text = re.sub(r"The only voice is the quoted line\.?", "Nobody speaks.", text)
    return _MOUTH.sub("", text)


_SAYS = re.compile(r"\b(says|say|said|asks|whispers|replies|answers|shouts|calls|adds|tells)\b[^.;]*$", re.I)
_SUBJECT = re.compile(r"\b(?:the\s+(?:man|woman|girl|boy|barista|waiter|waitress)|she|he|[A-Z][a-z]+)\b(?!['’]s)")
_NOT_NAMES = {"At", "The", "A", "An", "Her", "His", "Their", "It", "Then", "As", "When", "While", "After", "Before",
              "And", "But", "With", "In", "On", "She", "He", "They"}
# a cast name is one capitalised word ("Anika") or two ("Parka girl", "Old Tom"); "Visual style:" is a label, not a person
_NAME = r"[A-Z][a-z]+(?: [A-Za-z]+)?"
_LABELS = {"visual style"}


def _clean_name(name: str):
    """A name the story regex found: "Then Anika" is Anika, "At night" is nobody."""
    if " " in name and name.split(" ", 1)[0] in _NOT_NAMES:
        name = name.split(" ", 1)[1]
        if not name[:1].isupper():
            return None
    return name


def _speaker(text: str, end: int, known=()):
    """Who says the quote that starts at `end`: the subject of its sentence ("Claire squeezes his hand and says" ->
    Claire, "At 1.85 seconds, she says" -> she), or None when no say-verb leads into it (a sign that reads "OPEN").
    known: the two-word cast names (lower case, "parka girl"): the whole name is the speaker."""
    start = max(text.rfind(c, 0, end) for c in (".", ";", "\n", "seconds,"))
    clause = text[start + 1:end]
    if not _SAYS.search(clause):
        return None
    for m in _SUBJECT.finditer(clause):
        w = m.group(0)
        if w in _NOT_NAMES and w not in ("She", "He"):
            continue
        stop = m.end()
        for k in known:
            if clause[m.start():m.start() + len(k)].lower() == k:
                w, stop = clause[m.start():m.start() + len(k)], m.start() + len(k)
                break
        return start + 1 + m.start(), start + 1 + stop, w.lower()
    return None


def _dialogue(text: str, style: str = "") -> str:
    """Quoted lines as <d>[English] ... </d>, and the person who says each one tagged (S1), (S2) the way H3 was
    trained ("Claire (S1) squeezes his hand and says <d>[English] ... </d>"), so the right mouth moves. Everyone the
    style block names is numbered in that order, speaking or not, so a person keeps the same number in every segment
    (a CONTINUE where only the second person speaks would otherwise call her S1, and the first speaker's mouth moves).
    Speakers the style block doesn't name follow in the order they speak."""
    quotes = list(_SPOKEN.finditer(text))
    cast = [m.group(1).lower() for m in re.finditer(rf"(?:^|[;.\n]\s*)({_NAME}):", style.strip())  # "Anika: ...; Nova: ..."
            if " " not in m.group(1) or (m.group(1).lower() not in _LABELS and m.group(1).split(" ", 1)[0] not in _NOT_NAMES)]
    who = [_speaker(text, m.start(), [c for c in cast if " " in c]) for m in quotes]
    names = [w[2] for w in who if w]
    low = style.lower()
    order = list(dict.fromkeys(cast + names))
    order = sorted(order, key=lambda k: (low.find(k) if k in low else 10 ** 6, order.index(k)))
    ids = {k: i + 1 for i, k in enumerate(order)}
    out, last = [], 0
    for m, w in zip(quotes, who):
        if w and w[0] >= last:
            out.append(text[last:w[1]] + f" (S{ids[w[2]]})" + text[w[1]:m.start()])
        else:
            out.append(text[last:m.start()])
        out.append(f"<d>[English] {m.group(1).strip()} </d>")
        last = m.end()
    return "".join(out) + text[last:]


# MiniMax's H3 prompt guide (skills/h3-prompt-writing, base-en.txt): the wording below is copied from it
VO_SAYS = "says in an off-screen voiceover"
_VO_TYPED = re.compile(r"\s*\((?:V\.?\s?O\.?|voice-?over)\)\s*(?:says|said)\b|\bsays\s+(?:in\s+(?:an?\s+)?)?(?:off-screen\s+)?voice-?over\b", re.I)
_VO_LINE = re.compile(r"(?:(?P<who>[A-Z][\w'-]*(?: [a-z]+)?) (?:\(S\d+\) )?)?" + VO_SAYS + r":?\s*(?P<d><d>\[\w+\].*?</d>)", re.S)
_D_LINE = re.compile(r"<d>\[\w+\]\s*(.*?)\s*</d>", re.S)
_AT_SEC = re.compile(r"At (\d+(?:\.\d+)?) seconds,")
_DOTS = re.compile(r"\s*(?:\.\.\.|…)\s*$")
_DOTS_HEAD = re.compile(r"^\s*(?:\.\.\.|…)\s*")
H3_OFFICIAL = True  # False = the wording before 0.5.15 (benched 2026-11-06)


def _vo_words(text: str) -> str:
    """A typed voiceover ("Parka (V.O.) says", "says in voiceover") in the guide's wording, before the (S1) tags go in."""
    return _VO_TYPED.sub(lambda m: (" " if m.group(0)[:1].isspace() else "") + VO_SAYS, text) if H3_OFFICIAL else text


def _vo_closed(body: str, style: str = "") -> str:
    """After every voiceover line the guide states that the person's lips stay closed. A speaker the cast line leaves out
    (a 👂 listener's close-up) is not in the picture: naming their lips drew their face in."""
    if not H3_OFFICIAL:
        return body

    def fix(m):
        if re.match(r"\s*,?\s*while\b[^.]{0,40}\blips\b", body[m.end():m.end() + 80]):
            return m.group(0)
        who = m.group("who")
        if who and who not in _NOT_NAMES and re.search(r"(?:^|; )[^:;\n]+: an? ", style) and not re.search(rf"\b{re.escape(who)}: an? ", style):
            return m.group(0)
        lips = f"{who}'s lips" if who and who not in _NOT_NAMES else "their lips"
        return m.group(0) + f" while {lips} remain completely closed."
    return _VO_LINE.sub(fix, body)


def _line_edges(prompt: str, seconds: float, plan: dict, i: int) -> str:
    """A line the clip ends on gets <cutoff>; a line split over a cut ("I still remember..." / "...that road.", the
    next shot a cut) gets <scenetrans> on both sides and says the sound carries across."""
    if not H3_OFFICIAL:
        return prompt
    from .lc_h3_story import WORDS_PER_SECOND

    shots = {int(s.get("index", 0) or 0): s for s in plan.get("shots", [])}

    def quotes(k):
        s = shots.get(k)
        return [m.group(1) for m in _SPOKEN.finditer(s.get("action", ""))] if s else []

    def is_cut(k):
        return k in shots and str(shots[k].get("mode", "")).upper() != "CONTINUE"

    lines = list(_D_LINE.finditer(prompt))
    if not lines:
        return prompt
    nxt, prv = quotes(i + 1), quotes(i - 1)
    out, last = [], 0
    for n, m in enumerate(lines):
        text, after = m.group(1), ""
        to_next = n == len(lines) - 1 and _DOTS.search(text) and nxt and _DOTS_HEAD.search(nxt[0]) and is_cut(i + 1)
        from_prev = n == 0 and _DOTS_HEAD.search(text) and prv and _DOTS.search(prv[-1]) and is_cut(i)
        if from_prev:
            text = "<scenetrans> " + _DOTS_HEAD.sub("", text)
            after = " The line carries over from the previous shot."
        if to_next:
            text = _DOTS.sub("", text) + " <scenetrans>"
            after += ", and the line continues seamlessly across the cut."
        else:
            at = list(_AT_SEC.finditer(prompt, 0, m.start()))
            words = len(re.findall(r"[A-Za-z0-9']+", text))
            if at and float(at[-1].group(1)) + words / WORDS_PER_SECOND > seconds + 0.3:
                text += " <cutoff>"
        tag = m.group(0)[:m.group(0).index("]") + 1]
        out.append(prompt[last:m.start()] + f"{tag} {text.strip()} </d>" + after)
        last = m.end()
    return "".join(out) + prompt[last:]


def _align_line(first: bool, end: bool, seconds: float) -> str:
    """The guide's first line for pinned pictures: the start picture at 0.00, the end picture at the last second."""
    t = f"{math.floor(seconds * 100 + 0.5) / 100:.2f}"  # half up: 243 frames = 10.125 s -> 10.13
    if first and end:
        return ("How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second "
                f"mark of the target video; Picture 2 (from Shot 1) aligns with the {t}-second mark of the target video.")
    if end:
        return f"How the reference pictures align with the target video — <Picture 1> (from [Shot 1]) aligns with the {t}-second mark of the target video."
    return "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."


def _music_none() -> str:
    return "N/A" if H3_OFFICIAL else "none"


def _h3_sections(style: str, action: str, ref: str | None, people: int = 1, focus=None) -> str:
    """The prompt in H3's trained layout: integrated_multimodal_description / overall_soundscape / non_diegetic_music,
    quoted lines as <d>[English] ... </d>, and with a reference the subject_definitions / summary / retention_analysis
    / detailed_description block. ref: None, "picture", "video" or "video_audio" (the memory)."""
    keep, sound = [], ""
    for line in action.split("\n"):
        if line.strip().lower().startswith("sound:"):
            sound = line.split(":", 1)[1].strip()
        else:
            keep.append(line)
    body = _vo_closed(_dialogue(_vo_words("\n".join(keep).strip()), style), style)
    sound = re.sub(r"\s*No music\.?", "", sound).strip()  # the music section says it
    desc = (style + NL + NL + body).strip()
    tail = NL + NL + "overall_soundscape: " + (sound or "quiet natural ambience.") + NL + NL + "non_diegetic_music: " + _music_none()
    if ref is None:
        return "integrated_multimodal_description: " + desc + tail
    who = "<Picture 1>" if ref == "picture" else "<Video 1>"
    if people > 1:
        subj, defs = "<Subject 1> and <Subject 2>", f"<Subject 1> and <Subject 2> are the two people shown in {who}."
        keep_line = (f"{subj} ({who}): fully_preserved - their faces, hair and clothing are retained. Only the people "
                     f"come from {who}; the place, the poses and the framing are new.")
    else:
        subj, defs = "<Subject 1>", f"<Subject 1> is the person shown in {who}."
        keep_line = (f"<Subject 1> ({who}): fully_preserved - the face, hair and clothing of <Subject 1> are retained. "
                     f"Only the person comes from {who}; the place, the pose and the framing are new.")
    follow = subj
    if people > 1 and focus:  # a close-up of one of the two: name which one, and keep the other out of frame
        defs += f" <Subject 1> is the {focus[1]}, {focus[0]}."
        follow = "<Subject 1> alone; only <Subject 1> is in frame"
    task = "[reference generation]"
    if ref == "video_audio":
        keep_line += NL + f"<Audio 1>: reference - the voice{'s' if people > 1 else ''} of {subj}."
        task = "[reference generation + audio reference]"
    return ("subject_definitions:" + NL + defs + NL + NL
            + f"summary: {task} The target video follows {follow}." + NL + NL
            + "retention_analysis:" + NL + keep_line + NL + NL + "detailed_description: " + desc + tail)


def _mentions(text: str, name: str) -> bool:
    name = (name or "").strip()
    if not name:
        return False
    core = re.sub(r"^(the|a|an)\s+", "", name, flags=re.I)
    if re.search(rf"\b{re.escape(core)}\b", text, re.I):
        return True
    head = core.split()[-1] if core.split() else ""  # "the pier" names "the fishing pier"
    return len(core.split()) > 1 and len(head) > 3 and bool(re.search(rf"\bthe\s+{re.escape(head)}\b", text, re.I))


_PROP_TOKEN = re.compile(r"\b(?=\w*[A-Za-z])(?:[A-Z]{2,}\w*|\w*\d\w*)\b")  # model names in a prop note: BMW, 751i, F150


def _prop_named(text: str, p: dict) -> bool:
    """A prop is in a shot when its name is ("the Car") or a model word from its note is ("the black BMW" for a prop
    named "Car" with the note "Black BMW 751i ..."): the Story writer names the thing, not our label for it."""
    if _mentions(text, p.get("name") or ""):
        return True
    toks = {t for t in _PROP_TOKEN.findall(str(p.get("note") or "")) if len(t) >= 2}
    return any(re.search(rf"\b{re.escape(t)}\b", text, re.I) for t in toks)


def _brings_props(plan: dict, i: int, refs: dict | None) -> set:
    """Props (with a picture) that CONTINUE segment i names and the segment before didn't: something drives or is carried
    in. Lower-case names; empty when nothing new."""
    shots = plan.get("shots") or []
    if not refs or i < 2 or i > len(shots):
        return set()
    props = [p for p in refs.get("pictures") or [] if p.get("role") == "prop" and p.get("name")]
    me, prev = str(shots[i - 1].get("action") or ""), str(shots[i - 2].get("action") or "")
    return {p["name"].strip().lower() for p in props if _prop_named(me, p) and not _prop_named(prev, p)}


def _pic_key(p: dict) -> str:
    return str(p.get("id") or f"{p.get('name')}|{p.get('note')}")


def _brings_outfits(plan: dict, i: int, refs: dict | None) -> set:
    """Outfit pictures for people already on screen whose clothes change in CONTINUE segment i: the Story's per-shot
    outfit list differs from the shot before, or (Assembler references) the shot names a garment the shot before
    didn't. -> keys (_pic_key) of those outfit pictures; empty when nobody changes."""
    shots = plan.get("shots") or []
    if not refs or i < 2 or i > len(shots):
        return set()
    me, prev = shots[i - 1], shots[i - 2]
    on = set(_on_screen(plan, i))
    outfits = [p for p in refs.get("pictures") or [] if p.get("role") == "outfit" and p.get("name") in on]
    if not outfits:
        return set()
    if "outfits" in me and "outfits" in prev:
        new = set(me.get("outfits") or []) - set(prev.get("outfits") or [])
        return {_pic_key(p) for p in outfits if p.get("id") in new}
    a_me, a_prev = str(me.get("action") or ""), str(prev.get("action") or "")
    return {_pic_key(p) for p in outfits if (p.get("note") or "").strip()
            and _mentions(a_me, p["note"]) and not _mentions(a_prev, p["note"])}


_PEOPLE = re.compile(r"\b(she|he|her|him|his|they|them|their|couple|both|everyone|people|man|woman|girl|boy|friends|crowd)\b", re.I)


def _norm_words(t: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9' ]+", " ", str(t).lower().replace("’", "'")).split())


def _says_line(line_text: str, quotes: list) -> bool:
    """A recorded line matches a quote in the shot: the same words, give or take punctuation and a word or two."""
    import difflib

    a = _norm_words(line_text)
    return bool(a) and any(a == q or a in q or q in a or difflib.SequenceMatcher(None, a, q).ratio() >= 0.8
                           for q in (_norm_words(x) for x in quotes) if q)


def _recorded_lines(refs: dict | None, shot: dict, shot_refs: dict | None) -> list:
    """The recorded lines (🎙) to lock into this shot. The shot's own one comes straight from the story: which pictures
    the shot gets (refs_on, who is in frame, nobody in frame) never decides it, the sound is its own path. Without one,
    the lines its references carry."""
    own = [a for a in (refs or {}).get("audios") or [] if a.get("role") == "line" and shot.get("shot_id")
           and a.get("id") == f"{shot['shot_id']}_line" and _says_line(a.get("text", ""), _SPOKEN.findall(shot.get("action", "")))]
    return own or list((shot_refs or {}).get("lock") or [])


def _line_time(action: str, line_text: str) -> float:
    """When the shot says this line: the "At N seconds" before its quote (0 when the shot gives no time)."""
    want = _norm_words(line_text)
    for m in _SPOKEN.finditer(action):
        if _says_line(want, [m.group(1)]):
            stamps = list(_STAMP_RE.finditer(action[:m.start()]))
            return float(stamps[-1].group(1)) if stamps else 0.0
    return 0.0


def _lock_line(latent: dict, audio_vae, audio: dict, start_s: float) -> dict:
    """LC H3 Audio Sync for one recorded line: the line goes into the sound half at start_s and only that stretch is
    held (noise mask 0); the rest of the sound and all of the picture are still made by H3. Several lines add up."""
    import comfy.audio
    from .lc_h3_audio_sync import AUDIO_LATENT_FPS

    video, a_cur = latent["samples"].unbind()[:2]
    t = a_cur.shape[-1]
    vae_sr = int(getattr(audio_vae, "audio_sample_rate", 32000))
    wave, sr = audio["waveform"][:1], int(audio["sample_rate"])
    if sr != vae_sr:
        wave = comfy.audio.resample(wave, sr, vae_sr)
    want = int(round(t / AUDIO_LATENT_FPS * vae_sr))
    start = max(0, min(want, int(round(start_s * vae_sr))))
    piece = wave[..., :want - start]
    full = torch.zeros(1, wave.shape[1], want, dtype=wave.dtype)
    full[..., start:start + piece.shape[-1]] = piece
    z = audio_vae.encode(full.movedim(1, -1))
    z = z[..., :t] if z.shape[-1] >= t else torch.cat([z, z[..., -1:].repeat_interleave(t - z.shape[-1], dim=-1)], dim=-1)
    z = z.to(device=a_cur.device, dtype=a_cur.dtype)
    a0 = int(start_s * AUDIO_LATENT_FPS)
    a1 = min(t, a0 + math.ceil(piece.shape[-1] / vae_sr * AUDIO_LATENT_FPS) + 1)
    old = latent.get("noise_mask")
    v_mask, a_mask = (old.unbind()[:2] if old is not None else (torch.ones_like(video), torch.ones_like(a_cur)))
    a_mask = a_mask.clone()
    a_mask[..., a0:a1] = 0.0
    a_new = a_cur.clone()
    a_new[..., a0:a1] = z[..., a0:a1]
    out = dict(latent)
    out["samples"] = comfy.nested_tensor.NestedTensor((video, a_new))
    out["noise_mask"] = comfy.nested_tensor.NestedTensor((v_mask, a_mask))
    return out


def _abs_input(path: str) -> str:
    """A plan picture path: absolute (output pictures) or relative to input/; "" outside ComfyUI's folders."""
    from .lc_h3_refs import inside_comfy

    return inside_comfy(path if os.path.isabs(path) else os.path.join(folder_paths.get_input_directory(), path))


def _shot_refs(refs: dict, shot: dict, style: str, genders: dict | None = None, one_place: bool = True) -> dict | None:
    """What one shot needs from the Reference Assembler, renumbered: the people named in its action (everyone when it
    names nobody but clearly has people in it) with their face, full body, outfit and voice; the settings and props
    it names (the only setting when there is just one); look and composition always; and a recorded line only when the
    shot says those words."""
    from .lc_h3_refs import PERSON

    pics = refs.get("pictures") or []
    auds = refs.get("audios") or []
    if not pics and not auds:
        return None
    action = shot.get("action", "")
    text = action + NL + style
    cast = sorted({p["name"] for p in pics + auds if p["role"] in PERSON and p["name"]})
    who = [n for n in cast if _mentions(action, n)]
    solo = _solo(action, genders or {n: "" for n in cast})
    if solo in cast:
        # a close-up of one person: only their pictures, or H3 pulls the others into the frame. Anyone else the action
        # names comes along: "she turns toward Anika" with no picture or look made H3 invent a stranger (Coffee Date)
        who = [solo] + [n for n in cast if n != solo and _mentions(_beats_only(action), n)]
    # people the story names but who have no picture (switched off) still count as named: "Vince ... he says" sent
    # the only man with a picture (the old guard) into the robbers' van
    if shot.get("subject") in cast:
        # LC H3 Story: a close-up or medium shot is its subject alone. "Anika stares at Nova" sent Nova's face and outfit
        # too, and Anika turned into Nova halfway through her own close-up (2026-11-01)
        who = [shot["subject"]]
        solo = shot["subject"]
    checked = shot.get("people") or []
    if checked:  # LC H3 Story: the people checked on the card, whatever the action names
        who = [n for n in cast if n in checked]
        solo = checked[0] if len(checked) == 1 else None
    named_any = any(_mentions(action, n) for n in (genders or {}))
    # everyone the story names counts for the layout rule, pictures or not (Marco had none, so the café's walk-up
    # shot counted one person and lost its layout)
    in_shot = len(checked) or len({n for n in (genders or {}) if _mentions(action, n)} | set(who))
    if not who and not checked and not named_any and _PEOPLE.search(action):
        who = cast
        # only "she" (or only "he"): the people of that sex, from the story's cast list ("Lonecat, a woman ...")
        she = bool(re.search(r"\b(she|her|hers)\b", action, re.I))
        he = bool(re.search(r"\b(he|him|his)\b", action, re.I))
        if genders and she != he:
            want = {"woman", "girl", "lady"} if she else {"man", "boy", "guy"}
            picked = [n for n in cast if (genders.get(n) or "") in want]
            who = picked or cast
    if shot.get("subject") == "nobody":  # LC H3 Story: an empty shot, the place only (no faces, outfits or voices)
        who = []
    settings = sorted({p["name"] for p in pics if p["role"] in ("setting", "view", "layout") and p["name"]})
    place = _norm_words(shot.get("place_name") or "")
    if place:
        # the Shot List says where this shot is: that place's pictures only, or none when it has none. Matching words in
        # the action sent "outside the bank" to every "inside the bank lobby" shot and missed "the black van".
        where = [n for n in settings if _norm_words(re.sub(r"^(the|a|an)\s+", "", n, flags=re.I))
                 == _norm_words(re.sub(r"^(the|a|an)\s+", "", place, flags=re.I))]
    else:
        # the only setting goes to every shot only when the whole story stays in one place
        where = [n for n in settings if _mentions(text, n)] or (settings if len(settings) == 1 and one_place else [])
    view = str(shot.get("view_name") or "").strip().lower()
    if view:
        # LC H3 Story: the angle picked for this shot in the place's 360 panorama is its only background picture
        where = [n for n in settings if n.strip().lower() == view] or where
    props = [p["name"] for p in pics if p["role"] == "prop" and _prop_named(text, p)]
    keep = {n.strip().lower() for n in who + where + props}
    quotes = _SPOKEN.findall(action)
    lines = {a["id"] for a in auds if a["role"] == "line" and a["name"] in who and _says_line(a.get("text", ""), quotes)}
    sub = _refs_subset(refs, keep, lines)
    if "outfits" in shot:
        # LC H3 Story: each person wears one outfit per shot, the one the story is up to (none = their look)
        worn = set(shot.get("outfits") or [])
        sub["pictures"] = [{**q, "n": k + 1} for k, q in enumerate(q for q in sub["pictures"] if q["role"] != "outfit" or q["id"] in worn)]
    if any(q.get("refmod") for q in sub["pictures"]):
        # 🎴 RefMods: a tight shot gets only the face and near-front angles (full-body angles pull a close-up wide), and
        # a person wearing an outfit card here keeps only those too (the RefMod's own clothes would leak into it)
        from .lc_h3_refmod import close_angle
        tight = shot.get("room") is False or bool(shot.get("tight")) or (solo in cast and _is_close_up(action))
        dressed = {q["name"] for q in sub["pictures"] if q["role"] == "outfit"}
        sub["pictures"] = [{**q, "n": k + 1} for k, q in enumerate(
            q for q in sub["pictures"]
            if not q.get("refmod") or q["role"] == "outfit" or close_angle(q["refmod"].get("angle", "")) or not (tight or q["name"] in dressed))]
        # 👗 an outfit RefMod sends its front, and its back only when the action shows it (on an over-the-shoulder shot the
        # Camera line's "from behind" is about the other person)
        from .lc_h3_refmod import outfit_angles
        seen = "\n".join(ln for ln in action.split("\n") if not ln.startswith("Camera:")) if _over_shoulder(action, genders) else action
        skip = set()
        for key in {(q["name"], q["id"]) for q in sub["pictures"] if q["role"] == "outfit" and q.get("refmod")}:
            at = [k for k, q in enumerate(sub["pictures"]) if q["role"] == "outfit" and q.get("refmod") and (q["name"], q["id"]) == key]
            keep_at = outfit_angles([sub["pictures"][k]["refmod"].get("angle", "") for k in at], seen)
            skip |= {k for j, k in enumerate(at) if j not in keep_at}
        sub["pictures"] = [{**q, "n": n + 1} for n, q in enumerate(q for k, q in enumerate(sub["pictures"]) if k not in skip)]
    ots = _over_shoulder(action, genders)
    if ots:
        # the person seen from behind: the back of their outfit RefMod (its front when it has no back), or their outfit
        # picture. Without it H3 made up the clothes (a red dress came out short-sleeved, 2026-12-23). Nothing else of them
        have = {q["id"] for q in sub["pictures"]}
        theirs = [q for q in pics if q["role"] == "outfit" and q["name"] == ots[0] and q["id"] not in have
                  and ("outfits" not in shot or q["id"] in (shot.get("outfits") or []))]
        angle = lambda q: (q.get("refmod") or {}).get("angle")  # noqa: E731
        back = [q for q in theirs if angle(q) == "back"] or theirs[:1]
        sub["pictures"] += [{**q, "n": len(sub["pictures"]) + k} for k, q in enumerate(back, 1)]
    # a recorded line is locked into the sound at its second, not sent as <Audio n> as well (H3 plays a fully_copy
    # reference from 0 s, so the line came out twice)
    from .lc_h3_refs import sentences as _ref_sentences

    if solo in cast or max(in_shot, len(who)) <= 1:
        # a layout picture is about where people are: one person's shot never gets it (in the café test H3 also took
        # the layout's camera position, and every CONTINUE after it was stuck on that wide frame)
        sub["pictures"] = [{**q, "n": k + 1} for k, q in enumerate(q for q in sub["pictures"] if q["role"] != "layout")]
    # one picture per place: its layout (who stands where) when several people are in the shot, else its setting
    named = {(q["role"], (q["name"] or "").strip().lower()) for q in sub["pictures"]}
    drop = "setting" if len(who) > 1 else "layout"
    sub["pictures"] = [{**q, "n": k + 1} for k, q in enumerate(
        q for q in sub["pictures"]
        if not (q["role"] == drop and ({"setting", "layout"} - {drop}).pop() in {r for r, n in named if n == (q["name"] or "").strip().lower()}))]
    if shot.get("room") is False:
        # LC H3 Story marks tight framings (medium, close-up): a room picture pins H3 to its camera position, and a
        # close-up came out as a giant head pasted over the wide room (Coffee Date). The Place words still go in.
        sub["pictures"] = [{**q, "n": k + 1} for k, q in enumerate(q for q in sub["pictures"] if q["role"] not in ("setting", "layout"))]
    from .lc_h3_refs import MAX_PICTURES

    if len(sub["pictures"]) > MAX_PICTURES:
        from .lc_h3_refmod import fit_angles
        skip = fit_angles(sub["pictures"], action, MAX_PICTURES)
        sub["left_out"] = len(skip)
        sub["pictures"] = [{**q, "n": n + 1} for n, q in enumerate(q for k, q in enumerate(sub["pictures"]) if k not in skip)]
    sub["lock"] = [a for a in sub["audios"] if a["role"] == "line"]
    sub["audios"] = [{**a, "n": k + 1} for k, a in enumerate(a for a in sub["audios"] if a["role"] != "line")]
    if not quotes:
        # a voice clip on a shot where nobody speaks is played back by H3 as speech (2026-11-03: same seed, bf16 and int8 alike
        # 75% voiced babble with the clip, silence without it): voices ride along only on shots with a quoted line
        sub["audios"] = [{**a, "n": k + 1} for k, a in enumerate(a for a in sub["audios"] if a["role"] != "voice")]
    sub["text"] = _ref_sentences(sub)
    return sub if sub["pictures"] or sub["audios"] or sub["lock"] else None


_CAM_MOVE = re.compile(r"\b(push(es|ing)?|pull(s|ing)? (back|out|away)|pan(s|ning)?|dolly|dollies|zoom(s|ing)?|track(s|ing)?|"
                       r"moves?|moving|widens?|follows?|crane|tilts?|orbits?|circles?|walks? (with|behind|beside)|passes)\b", re.I)
_NO_MOVE = re.compile(r"\b(with\s+)?(no|without( any)?)\s+(camera\s+)?(move(ment)?s?|moving)\b", re.I)
_CLOTHES = re.compile(r"\b(sweater|jumper|blouse|shirt|t-shirt|tee|top|jacket|coat|parka|hoodie|dress|skirt|suit|blazer|vest|"
                      r"cardigan|jeans|trousers|pants|shorts|uniform|scarf|hat|cap|gown|robe|apron|overalls|tank)\b", re.I)


def _unsay_looks(style: str, story: str, cast: dict, tight: bool = False) -> str:
    """The Showrunner's look line describes everyone in words ("a man in his early forties with short dark hair ...").
    H3 follows the words far more than the picture, so the words have to describe the picture. When a face or full
    body picture has a note (its look: "early twenties, dark curls, clean-shaven") the note takes that person's place,
    plus the story's clothes for a face picture. No note: the story's words stay. Each description is matched to its
    person through the story ("Daniel, a man in his early forties ...")."""
    import difflib

    if not cast or ";" not in style and not re.match(r"\s*an?\s+(man|woman|boy|girl|guy|lady)\b", style, re.I):
        return style
    head, sep, rest = style.partition(". ")
    named = {_clean_name(m.group(1)): story[m.end():m.end() + 200] for m in re.finditer(rf"\b({_NAME}),\s+(?=an?\s)", story)
             if _clean_name(m.group(1))}
    out = []
    for part in head.split(";"):
        d = part.strip()
        label = re.match(r"([A-Z][\w' -]{0,30}?)\s*:", d)
        if label:
            # "Anika: a woman ..." is Anika; any other label ("Visual style: ...") is not a person. Matching it by
            # likeness turned "Visual style" into a second Anika in every shot she was in (Coffee Date: a second
            # character, framed for two)
            if label.group(1) not in named:
                out.append(d)
                continue
            who = label.group(1)
        else:
            who = max(named, key=lambda n: difflib.SequenceMatcher(None, d.lower(), named[n][:len(d) + 10].lower()).ratio(), default=None)
        r = cast.get(who) if who else None
        pics = (r or {}).get("face", []) + (r or {}).get("full body", [])
        look = next((p["note"].strip() for p in pics if str(p.get("note", "")).strip()), "")
        if not look:
            out.append(d)
            continue
        look = re.sub(r"\.\s+", ", ", look).rstrip(". ")  # one clause: "curvy body. wearing ..." read as a new sentence
        wear = []
        if r.get("outfit"):
            # an outfit picture rides along: its label ("wearing outfit 1", "wearing the red dress") stays, and no other
            # clothing words (they beat the picture). The plan puts the label last
            look = strip_clothes(look)
            label = re.findall(r"\bwearing ([^,;.]+)", d)
            wear = [label[-1].strip()] if label else []
        elif any(p.get("refmod") for p in pics) and re.search(r"\bwearing [^;]", d):
            # 🎴 the clothes named on the card stay: left out because the RefMod has body angles, a white shirt lit cool
            # in them came out blue (Oh Come On, Daniel, 2026-12-25)
            wear = [re.split(r"\bwearing ", d)[-1].strip(" ,.")]
            if wear[0].lower() in look.lower():  # the look says them already
                wear = []
        elif not (r.get("full body") or _CLOTHES.search(look)):  # the note names the clothes already
            wear = [w.strip() for w in re.split(r",|\band\b|\bwith\b|\bwearing\b|\bin\b(?=\s+an?\b)", d) if _CLOTHES.search(w)]
        if tight:  # a close-up or medium shot: the clothes that can't be in frame stay out
            look = frame_look(look)
            wear = [w for w in wear if frame_look(w)]
        out.append(f"{who}: {look}" + (", wearing " + " and ".join(wear) if wear else ""))
    if not out:
        return rest
    return "; ".join(out) + sep + rest


def _over_shoulder(action: str, names) -> tuple | None:
    """(who is seen from behind, who the camera looks at) on LC H3 Story's over-the-shoulder shots, else None."""
    alt = "|".join(re.escape(n) for n in sorted(names or [], key=len, reverse=True))
    m = re.search(rf"^Camera:.*?over-the-shoulder shot from behind ({alt}), looking at ({alt})(?=[,.])", str(action or ""), re.M) if alt else None
    return m.groups() if m and m.group(1) != m.group(2) else None


def _over_shoulder_words(prompt: str, who: str, pics: list) -> str:
    """The reference lines of an over-the-shoulder shot, the way that held (Diner and parking lot bench, 2026-12-23):
    the person in front is "seen only from behind" and described by hair and clothes alone (with a face in the words H3
    drew them twice), and an outfit is named by its picture, not by a garment name."""
    from .lc_h3_story import _UNDRESS, hair_of

    done = set()
    for p in pics:
        name, note = p.get("name"), str(p.get("note") or "")
        if p.get("role") != "outfit" or not name or _UNDRESS.search(note):
            continue
        shown = f"the outfit shown in <Picture {p['n']}>"
        how = "seen from the back" if name == who else "every garment, color and detail exactly as pictured"
        prompt = re.sub(rf"(<Picture {p['n']}>: attribute_transfer - )[^\n]*? (?:is|are) worn by (<Subject \d+>)",
                        lambda m: f"{m[1]}{shown} is worn by {m[2]}, {how}", prompt)
        if name not in done:
            done.add(name)
            prompt = re.sub(rf"(\b{re.escape(name)}: [^;\n]*?\bwearing )[^;\n]*?(?=;|\.?(?:\n|$))", lambda m: m[1] + shown, prompt, count=1)
    prompt = re.sub(rf"(<Subject \d+> is {re.escape(who)})(?=[.;])", r"\1, seen only from behind", prompt, count=1)

    def from_behind(m):
        look, wearing, clothes = m[2].partition(", wearing ")
        kind, *rest = [x.strip() for x in look.split(",")]
        rest = [x for x in [hair_of(", ".join(rest))] if x] + [x for x in rest if _UNDRESS.search(x)]
        return m[1] + ", ".join([kind, *rest, "seen from behind"]) + wearing + clothes

    prompt = re.sub(rf"(\b{re.escape(who)}: )(an? [^;\n]*?)(?=;|\.?(?:\n|$))", from_behind, prompt, count=1)
    prompt = re.sub(r"(Only the face and hair come from [^.;\n]*); not the clothes or the background\.", r"\1", prompt)
    return prompt.replace(" stay where they are. Only the background is used.", " stay where they are.")


def _h3_sections_refs(style: str, action: str, pics: list, memory: str | None = None, people: int = 1, auds: list | None = None, story: str = "",
                      tight: bool = False, carried: list | None = None) -> str:
    """H3's trained reference layout for the Reference Assembler's pictures: one <Subject k> per named person (their
    face / full body pictures), and retention lines for each setting, prop and style picture. memory: "video" or
    "video_audio" when segment 1's memory clip rides along (no cast pictures in this shot), as <Video 1> / <Audio 1>."""
    keep, sound = [], ""
    for line in action.split("\n"):
        if line.strip().lower().startswith("sound:"):
            sound = line.split(":", 1)[1].strip()
        else:
            keep.append(line)
    body = _vo_closed(_dialogue(_vo_words("\n".join(keep).strip()), style), style)
    sound = re.sub(r"\s*No music\.?", "", sound).strip()
    desc = (style + NL + NL + body).strip()
    tail = NL + NL + "overall_soundscape: " + (sound or "quiet natural ambience.") + NL + NL + "non_diegetic_music: " + _music_none()
    from .lc_h3_refs import people as _ref_people, retention as _ref_retention

    tag = lambda p: f"<Picture {p['n']}>"  # noqa: E731
    join = lambda t: t[0] if len(t) == 1 else ", ".join(t[:-1]) + " and " + t[-1]  # noqa: E731
    shift = 1 if memory == "video_audio" else 0  # segment 1's memory clip takes <Audio 1> (it comes before your clips)
    auds = [{**a, "n": a["n"] + shift} for a in (auds or [])]
    bundle = {"pictures": pics, "audios": auds}
    cast = _ref_people(bundle)
    style = _unsay_looks(style, story, cast, tight)
    desc = (style + NL + NL + body).strip()
    people_pics = {n: r for n, r in cast.items() if r.get("face") or r.get("full body")}
    defs, kept, subjects = [], [], []
    subject_of = {}
    # a keep-rolling shot someone walks into: the people already on screen are defined first, from the opening frames
    # (no pictures), so the newcomer's pictures are never read as the person H3 can see ("street fight" 2026-11-08:
    # Anika got Jake's outfit, name tag and all, when only Jake was defined)
    # someone on screen who only has an outfit picture here changes clothes in this rolling shot: still the person from
    # the opening frames (face and hair), dressed from the outfit picture (its line comes from the retention lines)
    changing = [n for n in (carried or []) if n in cast and not (cast[n].get("face") or cast[n].get("full body"))
                and cast[n].get("outfit")]
    carried = [n for n in (carried or []) if n not in cast or n in changing]
    for name in carried:  # their clothes are on screen already; "wearing outfit 1" would match the newcomer's outfit label
        if name not in changing:
            style = re.sub(rf"(\b{re.escape(name)}:[^;]*?),\s*wearing [^;]*", r"\1", style)
    if carried:
        desc = (style + NL + NL + body).strip()
    for k, name in enumerate(carried, 1):
        subj = f"<Subject {k}>"
        subjects.append(subj)
        subject_of[name] = subj
        defs.append(f"{subj} is {name}, the person already in the opening frames.")
        if name in changing:
            kept.append(f"{subj} (the opening frames): fully_preserved - the face and hair of {name} stay exactly as in the opening "
                        "frames; only the clothes change, to the outfit picture below.")
        else:
            kept.append(f"{subj} (the opening frames): fully_preserved - the face, hair and clothing of {name} stay exactly as in "
                        "the opening frames; nothing from the pictures is used for them.")
    for k, (name, r) in enumerate([(n, r) for n, r in cast.items() if n not in changing], len(carried) + 1):
        subj = f"<Subject {k}>"
        subjects.append(subj)
        subject_of[name] = subj
        look = [tag(p) for p in r.get("face", []) + r.get("full body", [])]
        voice = [f"<Audio {a['n']}>" for a in r.get("voice", [])]
        defs.append(f"{subj} is {name}" + (f", the person shown in {join(look)}" if look else "")
                    + (f"; their voice is {join(voice)}" if voice else "") + ".")
    kept += _ref_retention(bundle, subject_of, tight)
    if memory and not people_pics:
        subj = "<Subject 1> and <Subject 2>" if people > 1 else "<Subject 1>"
        subjects.append(subj)
        defs.append(f"{subj} {'are the two people' if people > 1 else 'is the person'} shown in <Video 1>.")
        kept.append(f"{subj} (<Video 1>): fully_preserved - {'their faces' if people > 1 else 'the face'}, hair and clothing are retained. "
                    "Only the people come from <Video 1>; the place, the poses and the framing are new.")
        if memory == "video_audio":
            kept.append(f"<Audio 1>: reference - the voice{'s' if people > 1 else ''} of {subj}.")
    # the shot stays on whoever the opening frames show; the newcomer only comes in
    follow = join(subjects[:len(carried)]) if carried else join(subjects) if subjects else "the scene"
    kinds = ["reference generation"]
    if auds or (memory == "video_audio" and not people_pics):
        kinds.append("audio reuse" if any(a["role"] == "line" for a in auds) else "audio reference")
    task = "[" + " + ".join(kinds) + "]"
    return (("subject_definitions:" + NL + NL.join(defs) + NL + NL if defs else "")
            + f"summary: {task} The target video follows {follow}." + NL + NL
            + "retention_analysis:" + NL + NL.join(kept) + NL + NL + "detailed_description: " + desc + tail)


_NAMED = re.compile(rf"\b({_NAME}),\s+an?\s+(man|woman|boy|girl|guy|lady)\b")


def _on_screen(plan: dict, i: int) -> list:
    """The cast the shot before segment i names: who is in the frames a keep-rolling segment opens on."""
    shots = plan.get("shots") or []
    if i < 2 or i > len(shots):
        return []
    prev = str(shots[i - 2].get("action") or "")
    checked = shots[i - 2].get("people")
    if checked:
        return [n for n in _cast_names(plan) if n in checked]
    return [n for n in _cast_names(plan) if re.search(rf"\b{re.escape(n)}\b", prev, re.I)]


def _brings_people(plan: dict, i: int):
    """Who segment i (a CONTINUE) brings into frames that didn't have them. "all": the segment before was an empty shot
    (LC H3 Story's "nobody"), everyone gets their pictures. A set of names: this one names cast members the segment
    before didn't (someone walks in), only they get pictures. None: nobody new."""
    shots = plan.get("shots") or []
    if i < 2 or i > len(shots):
        return None
    me, prev = shots[i - 1], shots[i - 2]
    if str(me.get("subject") or "") == "nobody":
        return None
    if str(prev.get("subject") or "") == "nobody" or "No people are in this shot" in str(prev.get("style") or ""):
        return "all"
    names = list(_cast_names(plan))
    # a voiceover's speaker is heard, not seen: their name in front of the line doesn't bring them in
    seen = lambda s, n: re.sub(rf"\b{re.escape(n)} {VO_SAYS}", "", str(s.get("action") or ""), flags=re.I)
    said = lambda s: set(s["people"]) if s.get("people") else {n for n in names if re.search(rf"\b{re.escape(n)}\b", seen(s, n), re.I)}
    before = said(prev)
    new = said(me) - before
    return new if before and new else None


def _cast_names(plan_or_story) -> dict:
    """{name: "man" / "woman" ...} from the story ("Daniel, a man in his forties ..."; two-word names work too:
    "Parka girl, a woman ..."). Empty when it names nobody."""
    cast = plan_or_story.get("cast") if isinstance(plan_or_story, dict) else None
    if isinstance(cast, list):  # LC H3 Story's plan has the cards: pets, accents and any kind of name
        return {str(c["name"]).strip(): str(c.get("who") or "person") for c in cast if isinstance(c, dict) and str(c.get("name") or "").strip()}
    story = plan_or_story.get("story", "") if isinstance(plan_or_story, dict) else str(plan_or_story or "")
    out = {}
    for m in _NAMED.finditer(story):
        name = _clean_name(m.group(1))
        if name:
            out[name] = m.group(2)
    return out


def _solo(text: str, names: dict) -> str | None:
    """The one named person a shot is of (its Camera line: "close-up of Daniel"), or None for a shot of several."""
    cam = next((ln for ln in text.split("\n") if ln.strip().lower().startswith("camera:")), "")
    # "from behind Dex, tracking alongside as they sprint" is the group seen past one of them, not a close-up of Dex
    if not cam or re.search(r"\b(both|two|three|four|them|they|couple|together|everyone|group|all)\b", cam, re.I):
        return None
    hits = [n for n in names if re.search(rf"\b{re.escape(n)}\b", cam)]
    return hits[0] if len(hits) == 1 else None


def _cast_path(folder: str, name: str, ext: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9]", "", name)
    if not name.isascii():  # José and Jos, or two names in Japanese, are not the same person
        safe += "_" + hashlib.sha1(name.encode("utf-8")).hexdigest()[:6]
    return os.path.join(work_dir(folder), f"cast_{safe}{ext}")


def _cast_size(folder: str, width: int, height: int) -> int:
    """Most clear front-facing faces seen in one frame of segment 1's memory clip (1 when unsure). Two or more:
    the memory keeps the whole frame, so a cut to either person has both of them to copy."""
    path = _seg_path(folder, 1, "_memory_clip.mp4")
    if _face_models() is None or not os.path.exists(path):
        return 1
    fr = (_read_mp4_frames(path, width, height) * 255.0).round().to(torch.uint8).numpy()
    return max([1] + [len(_frontal_faces(fr[k])) for k in range(0, len(fr), 4)])


class LCH3Segment:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "plan": (PLAN_TYPE, {"tooltip": "From LC Vision Showrunner 🎬."}),
                "clip": ("CLIP", {"tooltip": "MiniMax H3 text encoder."}),
                "vae": ("VAE", {"tooltip": "MiniMax H3 video VAE."}),
                "audio_vae": ("VAE", {"tooltip": "MiniMax H3 audio VAE."}),
                "index": ("INT", {"default": 0, "min": 0, "max": 60, "tooltip": "Only used when make is redo: the segment to make again."}),
                "width": ("INT", {"default": 960, "min": 256, "max": 2048, "step": 32, "tooltip": "960 x 544 is a good low VRAM size. Keep it the same for every segment of a project."}),
                "height": ("INT", {"default": 544, "min": 256, "max": 2048, "step": 32}),
                "seed": ("INT", {"default": 8675309, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True, "tooltip": "Passed through to your sampler and saved with the segment. Change it to redo a segment."}),
                "carry_on_line": ("BOOLEAN", {"default": True, "tooltip": "CONTINUE segments: adds a line telling H3 the opening is the previous moment carrying straight on."}),
                "color_match": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Keeps the color steady across the joins of one continuous scene: the carried frames are pulled a little toward the start of the scene (the last CUT). 0.5 smooths the color jumps at the joins; raise it when Make's info flags a scene drifting. 0 = off."}),
                "memory": (["clip", "on", "off", "clip every segment"], {"default": "clip", "tooltip": "Keeps the cast the same. clip: about 1 s of segment 1 (picture and sound) goes in as a video reference so faces, hair, clothes and voices stay the same, on a CUT written into the story, and as a gentle nudge on any CONTINUE that starts with no clear face (or after a segment whose face drifted). on: a still portrait from segment 1 (or memory_image). off: the style text alone. clip every segment: the clip goes into every CONTINUE too. Best for long one-take films (lip sync): faces hold much longer, each segment takes about 25% longer. Still drifts: about 13 to 15 segments before the face changes."}),
                "memory_gap": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 30.0, "step": 0.5, "tooltip": "Seconds of empty time H3 sees between the memory and the start of the cut. Without a gap H3 treats the memory as the moment just before the cut and opens on its pose. 5 s worked in tests. 0 = stock H3."}),
            },
            "optional": {
                "first_frame": ("IMAGE", {"tooltip": "Start image for segment 1 (and for CUT segments when wired). A different shape than the video is center-cropped to fit."}),
                "memory_image": ("IMAGE", {"tooltip": "Your own cast picture (a character sheet or a still) to use as the memory instead of segment 1's frame. Used for every segment, segment 1 included."}),
                "prompt_format": (["sections (H3 trained)", "plain"], {"default": "sections (H3 trained)", "tooltip": "sections: the layout H3 was trained on (description / soundscape / non_diegetic_music: N/A, dialogue as <d>[English] ... </d>, and the reference block for the memory). plain: style + action text."}),
                "redo_after": (["just this segment", "repair (keep its ending)", "this + the CONTINUE ones after it"], {"default": "this + the CONTINUE ones after it", "tooltip": "When index redoes a segment that is already saved. The old take is always kept in the project's takes folder.\njust this segment: a new ending. The segments after it are kept, but the next one no longer joins (it shows as made from the old ending) until you redo it.\nrepair (keep its ending): its ending is pinned to the old ending, so the segment after it still joins and nothing else changes.\nSeveral bad segments in a row (5 and 6 bad, 7 fine): redo 5 with just this segment, then 6 with repair.\nthis + the CONTINUE ones after it: the segments that carry straight on from this one are set aside too; set index back to 0 and queue to make them again. A CUT after it stays."}),
                "refs": (REFS_TYPE, {"tooltip": "From LC H3 Reference Assembler: your cast, setting, prop and style pictures. Each segment gets only the ones its shot names."}),
                "refs_on": (["cuts only", "cuts + re-anchors", "cuts + places on continues", "every segment"], {"default": "cuts only", "tooltip": "When the references are sent. cuts only: CUT segments only, so every CONTINUE carries straight on from the frames before it (smoothest joins). cuts + re-anchors: CUT segments, and a CONTINUE that lost the face (a reference on a plain CONTINUE pulled the opening away from the carried frames in tests). cuts + places on continues: CUT segments get everything; a CONTINUE gets only the place, layout and prop pictures (who stands where, which way the door opens), never the faces, which carry on from the frames before it. A CONTINUE that isn't a close-up also gets the place's room (your room picture, or the place's first wide segment) so a camera that pulls back finds the same room. every segment: always."}),
                "make": (["all remaining", "next segment", "redo"], {"default": "all remaining", "tooltip": "all remaining: one Run makes every segment not saved yet, one after another, however many there are (only one run ever waits in the queue, so Stop ends it right there; Run again to carry on). next segment: one Run, one segment. redo: makes segment number index again."}),
                "hold_scene": ("BOOLEAN", {"default": True, "tooltip": "Keeps the room the same across cuts: every later shot with more than one person gets a frame of the first wide shot as a layout reference (who sits where, the table, the window). Close-ups of one person don't. A layout picture of your own takes its place."}),
            },
        }

    # prompt last: added after the first workflows were saved (outputs only ever go on the end)
    RETURN_TYPES = ("CONDITIONING", "LATENT", "INT", SEGMENT_TYPE, "STRING", "STRING")
    RETURN_NAMES = ("positive", "latent", "seed", "segment", "info", "prompt")
    FUNCTION = "build"
    CATEGORY = "LC AV/H3 Long Video"
    DESCRIPTION = "One segment of an LC Vision Showrunner plan: conditioning + latent for your sampler. CONTINUE segments start from the previous segment's saved ending."

    @classmethod
    def IS_CHANGED(cls, plan=None, index=0, make="all remaining", **kwargs):
        if not isinstance(plan, dict):
            # plan comes in through a link, and ComfyUI doesn't hand linked inputs to IS_CHANGED: always run, or a
            # second Run with a fixed seed would replay the cached segment instead of making the next one
            return float("nan")
        i = _resolve_index(plan, index if make == "redo" else 0)
        prev = _seg_path(project_dir(plan.get("project", "")), i - 1, "_tail.mp4")
        return f"{i}:{os.path.getmtime(prev) if os.path.exists(prev) else 0}"

    def build(self, plan, clip, vae, audio_vae, index, width, height, seed, carry_on_line, color_match, memory="clip", memory_gap=5.0,
              first_frame=None, memory_image=None, prompt_format="sections (H3 trained)",
              redo_after="this + the CONTINUE ones after it", refs=None, refs_on="cuts only", make="all remaining", hold_scene=True):
        shots = plan.get("shots") or []
        if not shots:
            raise ValueError("[LC H3] The plan has no segments.")
        if make == "redo" and int(index) > len(plan.get("shots", [])):  # it quietly redid the last one
            raise ValueError(f"[LC H3] redo: there is no segment {int(index)}, this story has {len(plan.get('shots', []))}.")
        if make == "redo" and int(index) <= 0:  # index 0 would quietly pick the last (or next) segment
            raise ValueError("[LC H3] make is redo: set index to the segment to redo (1 and up), or use ↻ on the shot's tile in the Story board.")
        i = _resolve_index(plan, index if make == "redo" else 0)
        shot = shots[i - 1]
        folder0 = project_dir(plan["project"])
        if make != "redo" and all(_is_done(folder0, k) for k in range(1, len(shots) + 1)):
            # nothing left to make: stop quietly (the browser shows "all segments are made"), no error and no remake
            from comfy_execution.graph import ExecutionBlocker
            msg = (f"Every segment of {plan['project']} is made. To make one again, use ↻ on the shot's tile in the Story board "
                   "(or make: redo with its index).")
            print(f"[LC H3] {msg}")
            _tell_ui({"project": plan["project"], "left": 0, "made": 0, "next": 0})
            b = ExecutionBlocker(None)
            return {"ui": {"text": [msg]}, "result": (b, b, b, b, msg, b)}
        if make == "redo" and i in _locked(folder0) and _is_done(folder0, i):
            raise ValueError(f"[LC H3] Segment {i} is locked 🔒. Unlock it on the Story board to make it again.")
        if getattr(self, "making", None) is not None:  # LC H3 Make
            _now_making(plan, i, make, self.making)
        if make == "redo" and _is_done(project_dir(plan["project"]), i):
            try:
                with open(_seg_path(project_dir(plan["project"]), i, ".json"), encoding="utf-8") as f:
                    old_seed = int(json.load(f).get("seed", -1))
            except Exception:
                old_seed = -1
            if int(seed) == old_seed and not getattr(self, "keep_seed", False):  # a wired seed would make the same take again
                seed = (old_seed * 6364136223846793005 + 1442695040888963407) % (2 ** 63)
                print(f"[LC H3] Redo segment {i}: same seed as the saved take, using {seed} so it comes out different.")
        folder = project_dir(plan["project"])
        os.makedirs(folder, exist_ok=True)
        seg_frames, ovl_frames = _frames(plan)
        seg_frames = int(shot.get("frames") or seg_frames)  # a long line gets its own longer segment (extend_segments)
        cont = shot.get("mode") == "CONTINUE" and i > 1
        # memory: one picture of the cast (segment 1's crispest frame, or memory_image)
        mem = None
        if memory == "on":
            if memory_image is not None:
                mem = memory_image[:1]
            elif i > 1 and os.path.exists(_seg_path(folder, 1, "_memory.png")):
                from PIL import Image
                mem = torch.from_numpy(np.asarray(Image.open(_seg_path(folder, 1, "_memory.png")).convert("RGB"), dtype=np.float32) / 255.0)[None]
        # memory rides on CUT segments only: a CONTINUE segment already carries the cast in its guide frames,
        # and a reference there pulls the opening away from them (the join got worse in tests).
        # A bare <Picture 1> reads as "open on this picture" to H3, so the memory is declared the way
        # MiniMax's prompt guide declares a reference subject: subject_definitions + retention_analysis.
        # memory "clip": about 1 s of segment 1 (video + its sound) as <Audio 1> / <Video 1>. A moving face
        # carries who she is without one frozen pose to copy (the H3-Multishot / JoyEcho memory idea).
        mem_clip = None
        cast = 1
        focus = None  # (name, "man" / "woman"): a shot of one person while the memory shows two
        # a CONTINUE segment carries the face through its guide frames, unless those frames show none (walked away,
        # turned round) or the segment before already drifted: then it gets the memory too, or it invents a new face
        reanchor = ""
        every = memory == "clip every segment"  # 12-12 bench: 21 segments held 0.60-0.66 to 8, ~0.50 from 12 (no anchor: 0.23)
        if every:
            memory = "clip"
        if memory == "clip" and cont:
            reanchor = "memory every segment" if every else _needs_reanchor(folder, i, width, height)
        if memory == "clip" and (not cont or reanchor) and i > 1 and os.path.exists(_seg_path(folder, 1, "_memory_clip.mp4")):
            head = _seg_path(folder, 1, "_memory_head.mp4")
            cast = _cast_size(folder, width, height)
            # the memory carries faces and voices, never its place: H3 copies the room it sees (a lobby shot went
            # back into the van the memory was made in). One person: the head-only clip. Two or more: the whole
            # frame, but only at the place the memory was made; elsewhere none (their looks come from the words),
            # or every cut would get the one face the head crop centred on
            try:
                with open(_seg_path(folder, 1, "_memory.json"), encoding="utf-8") as f:
                    mem_from = int(json.load(f).get("from", 1))
            except Exception:
                mem_from = 1
            groups = _place_groups(plan)
            same = mem_from > len(groups) or groups[i - 1] is None or groups[mem_from - 1] in (None, groups[i - 1])
            if os.path.exists(head) and cast < 2:
                cfr = _read_mp4_native(head)
            elif same:
                cfr = _read_mp4_frames(_seg_path(folder, 1, "_memory_clip.mp4"), width, height)
            else:
                cfr = None
            if cfr is not None:
                n_ok = cfr.shape[0]
                while n_ok > 5 and n_ok % 17 != 5:
                    n_ok -= 1
                mem_clip = (cfr[:n_ok], _read_wav(_seg_path(folder, 1, "_memory_clip.wav")) if os.path.exists(_seg_path(folder, 1, "_memory_clip.wav")) else None)
            names = _cast_names(plan)
            solo = _solo(shot["action"], names)
            named = [n for n in names if re.search(rf"\b{re.escape(n)}\b", shot["action"], re.I)]
            if not solo and (len(names) > 2 or not named and not _PEOPLE_WORDS_RE.search(_action_body(shot["action"]))):
                mem_clip, cast = None, 1
            if solo and os.path.exists(_cast_path(folder, solo, ".mp4")):
                own = _read_mp4_native(_cast_path(folder, solo, ".mp4"))
                wav = _cast_path(folder, solo, ".wav")
                mem_clip = (own, _read_wav(wav) if os.path.exists(wav) else None)
                cast = 1
            if solo:
                focus = (solo, names[solo])
            if mem_clip is not None and mem_clip[1] is not None and not _SPOKEN.search(shot["action"]):
                mem_clip = (mem_clip[0], None)  # a silent shot gets the face memory without its sound (the sound is played back as speech)
            if shot.get("subject") == "nobody":  # LC H3 Story: an empty shot, no cast memory (it would put them in)
                mem_clip, focus = None, None
        if cont:
            mem = None
        # your references (LC H3 Reference Assembler): the ones this shot names, on CUTs and re-anchors by default
        shot_refs = None
        # a keep-rolling segment that brings people in (they walk out of the ship in an empty shot) carries no faces in
        # its opening frames: it gets their pictures like a cut, or H3 invents them ("Uber run" segment 7, 2026-11-07)
        newcomers = _brings_people(plan, i) if cont else None
        # a prop that arrives during a rolling shot (the black BMW pulls up: "parka girl street fight" shot 2, no picture
        # sent, H3 invented the car every take) gets its picture like a newcomer; nothing else is added
        new_props = _brings_props(plan, i, refs) if cont else set()
        # someone already in the rolling shot changes clothes (Story outfit list or a newly named garment): only that
        # outfit picture; the person still comes from the opening frames (face and hair), the clothes from the picture
        new_outfits = _brings_outfits(plan, i, refs) if cont else set()
        if (new_props or new_outfits) and newcomers is None:
            newcomers = set()
        brings = newcomers is not None
        places_only = cont and refs_on == "cuts + places on continues" and not brings
        if refs and (not cont or brings or places_only or refs_on == "every segment" or (cont and refs_on == "cuts + re-anchors" and (reanchor if memory == "clip" else _needs_reanchor(folder, i, width, height)))):
            places = {g for g in _place_groups(plan) if g is not None}
            shot_refs = _shot_refs(refs, shot, shot.get("style") or plan.get("style", ""), _cast_names(plan), len(places) <= 1)
            if shot_refs and places_only:
                # staging, not faces: the carried frames already hold the people, the place pictures hold the room
                from .lc_h3_refs import sentences as _ref_sentences
                pics = [p for p in shot_refs["pictures"] if p["role"] in ("setting", "view", "layout", "prop", "look", "composition")]
                shot_refs = {**shot_refs, "pictures": [{**p, "n": k + 1} for k, p in enumerate(pics)], "audios": []}
                shot_refs["text"] = _ref_sentences(shot_refs)
                if not pics and not shot_refs.get("lock"):
                    shot_refs = None
            if shot_refs and isinstance(newcomers, set):
                # someone walks into a rolling shot: only their face and outfit. The place, the props and the people
                # already in frame come from the carried frames; sending them too makes H3 restage the shot instead of
                # carrying on ("parka girl street fight" shot 3, 6 takes, 2026-11-08)
                from .lc_h3_refs import sentences as _ref_sentences
                pics = [p for p in shot_refs["pictures"]
                        if (p["role"] in ("face", "full body", "outfit") and p.get("name") in newcomers)
                        or (p["role"] == "prop" and (p.get("name") or "").strip().lower() in new_props)
                        or (p["role"] == "outfit" and _pic_key(p) in new_outfits)]
                shot_refs = {**shot_refs, "pictures": [{**p, "n": k + 1} for k, p in enumerate(pics)],
                             "audios": [a for a in shot_refs.get("audios", []) if a.get("name") in newcomers]}
                shot_refs["text"] = _ref_sentences(shot_refs)
                if not pics:
                    shot_refs = None
            if shot_refs and not places_only:
                # a person whose face picture goes in and who speaks here: their saved voice too (from their first line),
                # unless the Assembler / Story already gives them one
                from .lc_h3_refs import sentences as _ref_sentences
                pictured = {p["name"] for p in shot_refs["pictures"] if p["role"] in ("face", "full body")}
                voiced = {a["name"] for a in shot_refs["audios"] if a["role"] == "voice"}
                added = False
                for nm in dict.fromkeys(re.findall(r"\b([A-Z][\w'-]+(?: [a-z]+)?) says\b", shot["action"])):
                    vp = _voice_path(folder, nm) if nm in pictured and nm not in voiced else None
                    if vp and len(shot_refs["audios"]) < 3:
                        shot_refs["audios"].append({"id": f"voice_{nm}", "role": "voice", "name": nm, "note": "", "file": vp,
                                                    "n": len(shot_refs["audios"]) + 1, "audio": _read_wav(vp), "text": ""})
                        added = True
                if added:
                    shot_refs["text"] = _ref_sentences(shot_refs)
        layout_from = None
        # several people in the shot: the anchor keeps who is where (layout). One person, or an outdoor shot where
        # things move: the place and its light only (setting), so nobody from the anchor walks in and the action isn't
        # frozen into the anchor's frame. Close-ups never get it.
        many = _solo(shot.get("action", ""), _cast_names(plan)) is None and len(_cast_names(plan)) > 1 \
            and not _moving_outdoors(shot)
        # a CONTINUE only sees the previous segment's last 1.6 s: after a close-up the room is not in those frames,
        # and a camera that pulls back invents a new one (café test, segment 6). So a CONTINUE that isn't a
        # close-up gets the place's room too: your own room picture for that place when there is one (above),
        # else the place's establishing frame, as a setting (the place and its light, none of its people).
        room_cont = cont and refs_on == "cuts + places on continues" and not _is_close_up(shot.get("action", ""))
        if hold_scene and (not cont or room_cont) and not _is_close_up(shot.get("action", "")) \
                and not any(p["role"] in ("layout", "setting", "view") for p in (shot_refs or {}).get("pictures", [])):
            # ✎ Room from on the Proof Sheet: none, or one segment's frame (a reverse angle needs its own room)
            af = _room_from(folder, i)
            if af == 0:
                anchor = None
            elif af:
                anchor = _anchor_of(folder, af, width, height)
            elif not cont and _over_shoulder(shot.get("action", ""), _cast_names(plan)):
                # H3 copied the earlier shot's camera with its layout, so the reverse angle never turned around (2026-12-23)
                anchor = None
            else:
                anchor = _scene_anchor(plan, folder, i, width, height, empty_first=not many or cont)
            if anchor:
                from .lc_h3_refs import sentences as _ref_sentences
                k, img, mtime = anchor
                shot_refs = shot_refs or {"pictures": [], "audios": [], "lock": [], "text": ""}
                # on a CONTINUE the people are already in the opening frames: the anchor gives the room only
                shot_refs["pictures"].append({"id": "scene", "role": "setting" if cont or not many else "layout", "name": "",
                                              "note": f"segment {k}", "file": "", "n": len(shot_refs["pictures"]) + 1, "image": img})
                shot_refs["text"] = _ref_sentences(shot_refs)
                layout_from = {"index": k, "mtime": mtime}
        lock_lines = _recorded_lines(refs, shot, shot_refs)  # locked on every shot that says them, keep-rolling ones too
        if shot_refs and any(p["role"] in ("face", "full body") for p in shot_refs["pictures"]):
            mem_clip, mem = None, None  # your cast pictures take over from segment 1's memory
        latent, frame_count = _empty_av_latent(width, height, seg_frames)

        action = shot["action"]
        # (tested 2026-10-26: SceneBuilder's "everyone does only what is described below ... keeps their position" line
        # didn't help staging and once stalled her at the door with a camera move; left out)
        cam = re.search(r"^Camera:\s*(.*)$", action, re.M)
        # "with no camera move" (the Story's hold line) is not a move: read as one, a hold was told "then the camera
        # moves as described below" and at 1 MP H3 cut to a close-up (Coffee Date shot 6, 2026-10-30)
        cam_moves = bool(cam and _CAM_MOVE.search(_NO_MOVE.sub("", cam.group(1))))
        if cont and carry_on_line:
            # a shot whose own camera line moves the camera must not be told to keep the camera as well: H3 obeyed
            # "same ... camera" and the push-in / walk through the door never happened (café test)
            keep = "the same pose and position; then the camera moves as described below" if cam_moves else "the same pose, position and camera"
            action = (f"From 0.00 to {plan['overlap_s']:.2f} seconds, the shot carries straight on from the previous "
                      f"moment with {keep}." + NL) + action
        style = shot.get("style") or plan.get("style", "")  # LC H3 Story: the shot's own when someone changed outfit
        if cam:  # the shot's own camera line is the only camera instruction (the style line had a second one)
            style = re.sub(r"\s*Camera:[^;\n]*;?", "", style).strip()
        solo_now = _solo(shot["action"], _cast_names(plan))
        if solo_now:
            # the others keep their look when the action names them (else H3 invents whoever "Anika" is)
            names_all = _cast_names(plan)
            style = _style_for(style, solo_now, {n: g for n, g in names_all.items()
                                                 if n == solo_now or not _mentions(_beats_only(shot["action"]), n)})
        else:
            # a CONTINUE starts on the frames before it: whoever the shots since the last cut named is still on
            # screen, so keep their looks ("Vince raises his pistol" had dropped the other two robbers' clothes)
            cast_text = shot["action"]
            if cont:
                for s in sorted((s for s in plan.get("shots", []) if 0 < int(s.get("index", 0) or 0) < i),
                                key=lambda s: -int(s["index"])):
                    cast_text = s.get("action", "") + "\n" + cast_text
                    if str(s.get("mode", "")).upper() != "CONTINUE":
                        break
            style = _style_cast(style, plan, cast_text)
        if not _SPOKEN.search(action):
            style, action = _silent(style), _silent(action)
        if mem_clip is not None:
            who = ("The two people look exactly as in <Video 1>: same faces, hair and clothing" if cast > 1 else
                   "The main person looks exactly as in <Video 1> (a close-up of their face): same face, hair and clothing")
            prompt = (who + ". The place, the pose and the framing come from the text, not from <Video 1>"
                      + ((". Their voices sound like <Audio 1>." if cast > 1 else ". Their voice sounds like <Audio 1>.") if mem_clip[1] is not None else ".")
                      + NL + NL + style + NL + NL + action)
        elif mem is not None:
            prompt = (
                "subject_definitions:" + NL + "<Subject 1> is the person shown in <Picture 1>." + NL + NL
                + "summary: [reference generation] The target video follows <Subject 1>." + NL + NL
                + "retention_analysis:" + NL + "<Subject 1> (appears in [Shot 1]): fully_preserved - the face, hair and "
                "clothing of <Subject 1> are retained. Only the person comes from <Picture 1>; the place, the pose "
                "and the framing are new." + NL + NL + "detailed_description: " + style + NL + NL + action)
        else:
            prompt = (style + NL + NL + action).strip()
        if prompt_format.startswith("sections"):
            ref_kind = ("video_audio" if mem_clip[1] is not None else "video") if mem_clip is not None else "picture" if mem is not None else None
            if shot_refs:
                prompt = _h3_sections_refs(style, action, shot_refs["pictures"], ref_kind if mem_clip is not None else None, cast,
                                           shot_refs.get("audios"), plan.get("story", ""), bool(shot.get("tight")),
                                           _on_screen(plan, i) if isinstance(newcomers, set) else None)
                ots = _over_shoulder(shot["action"], _cast_names(plan))
                if ots:
                    prompt = _over_shoulder_words(prompt, ots[0], shot_refs["pictures"])
            else:
                prompt = _h3_sections(style, action, ref_kind, cast, focus if cast > 1 else None)
            prompt = _line_edges(prompt, frame_count / FPS, plan, i)
        elif shot_refs:
            prompt = shot_refs["text"] + NL + NL + prompt
        if cont:
            # the memory lines were written for CUTs ("the place, the pose and the framing are new"): on a CONTINUE that
            # told H3 to build a new room while it carries on from the opening frames
            prompt = re.sub(r"the place, the poses? and the framing are new",
                            "the place carries straight on from the opening frames; the pose and the framing follow the text", prompt)
            prompt = prompt.replace("The place, the pose and the framing come from the text",
                                    "The place carries straight on from the opening frames; the pose and the framing come from the text")
        for a in lock_lines:  # a locked line is already in the sound: quoted, not voiced again
            prompt = re.sub(r"<d>\[English\]\s*(.*?)\s*</d>",
                            lambda m: f'"{m.group(1)}"' if _says_line(a.get("text", ""), [m.group(1)]) else m.group(0), prompt)
        if shot.get("lip_line"):  # LC H3 Lip Sync Plan: the whole recording is in the sound, every line quoted, none voiced again
            prompt = re.sub(r"<d>\[English\]\s*(.*?)\s*</d>", lambda m: f'"{m.group(1)}"', prompt)

        images, keyframes, ref_items, refs_out = [], [], [], []
        for p in (shot_refs or {}).get("pictures", []):  # pictures come first in H3's reference order
            if p.get("refmod"):
                # 🎴 a RefMod member: H3 gets the stored latent as it is; the text encoder sees its decoded picture
                from .lc_h3_refmod import member_latent, preview_image
                rm = p["refmod"]
                z = member_latent(rm["file"], rm["member"])["latent"]
                if p.get("image") is None:
                    p["image"] = preview_image(rm["file"], rm["member"], vae)
                ref_items.append({"type": "image", "data": p["image"][:1]})
                refs_out.append({"kind": "image", "latent_h": z.shape[3], "latent_w": z.shape[4], "latent": z,
                                 "lc_time_gap": memory_gap * TIME_PER_SECOND})
                continue
            pic = p["image"][:1]
            rw, rh = _ref_size(pic.shape[1], pic.shape[2], width, height)
            pic_r = _resize(pic, rw, rh, "disabled")
            ref_items.append({"type": "image", "data": pic_r})
            refs_out.append({"kind": "image", "latent_h": rh // 16, "latent_w": rw // 16, "latent": vae.encode(pic_r),
                             "lc_time_gap": memory_gap * TIME_PER_SECOND})
        if mem_clip is not None:
            vfr, vaud = mem_clip
            if vaud is not None:
                ref_items.append({"type": "audio"})
            qwen = vfr[list(range(0, vfr.shape[0], FPS // 2))]
            ref_items.append({"type": "video", "data": qwen, "timestamps": [k / 2.0 for k in range(qwen.shape[0])]})
            z = vae.encode(vfr)
            a_lat, a_t = _encode_ref_audio(audio_vae, vaud) if vaud is not None else (None, 0)
            refs_out.append({"kind": "video_audio" if a_t else "video", "latent_t": z.shape[2], "latent_h": vfr.shape[1] // 16,
                         "latent_w": vfr.shape[2] // 16, "ref_audio_t": a_t, "latent": z, "audio_latent": a_lat,
                         "lc_time_gap": memory_gap * TIME_PER_SECOND})
        elif mem is not None:
            rw, rh = _ref_size(mem.shape[1], mem.shape[2], width, height)
            mem_r = _resize(mem, rw, rh, "disabled")
            ref_items.append({"type": "image", "data": mem_r})
            refs_out.append({"kind": "image", "latent_h": rh // 16, "latent_w": rw // 16, "latent": vae.encode(mem_r),
                         "lc_time_gap": memory_gap * TIME_PER_SECOND})
        for a in (shot_refs or {}).get("audios", []):  # your voices and lines: standalone audio, after pictures and videos
            ref_items.append({"type": "audio"})
            if a.get("refmod"):  # 🎴 a RefMod's voice: stored audio latent [1,32,2,T]
                from .lc_h3_refmod import member_latent
                a_lat = member_latent(a["refmod"]["file"], a["refmod"]["member"])["latent"]
                refs_out.append({"kind": "audio", "ref_audio_t": a_lat.shape[-1], "audio_latent": a_lat,
                                 "lc_time_gap": memory_gap * TIME_PER_SECOND})
                continue
            a_lat, a_t = _encode_ref_audio(audio_vae, a["audio"])
            refs_out.append({"kind": "audio", "ref_audio_t": a_t, "audio_latent": a_lat, "lc_time_gap": memory_gap * TIME_PER_SECOND})
        locked, line_spans = [], []
        line_notes, cut_lines = [], []
        for a in lock_lines:  # a recorded line the shot says: lock it in at its second
            at = _line_time(action, a.get("text", ""))
            sound = a["audio"]
            if shot.get("listen") and a is lock_lines[-1]:
                # 👂 nobody talks in the listener's shot once the line is over: held quiet to the end, or H3 says the
                # line's last words again (Oh Come On 13a: a second "I always have.", 2026-12-25)
                w = sound["waveform"]
                rest = int((frame_count / FPS - at) * sound["sample_rate"]) + 1 - w.shape[-1]
                if rest > 0:
                    sound = {**sound, "waveform": torch.cat([w, torch.zeros(*w.shape[:-1], rest, dtype=w.dtype, device=w.device)], dim=-1)}
            latent = _lock_line(latent, audio_vae, sound, at)
            locked.append(f"{a['name']} at {at:g} s")
            line_spans.append([round(at, 3), round(at + a["audio"]["waveform"].shape[-1] / float(a["audio"]["sample_rate"]), 3)])
            over = at + a["audio"]["waveform"].shape[-1] / float(a["audio"]["sample_rate"]) - frame_count / FPS
            if over > 0.1:
                line_notes.append(f"{a['name']}'s recorded line runs {over:.1f} s past the end of this shot and is cut: give the shot more seconds")
                cut_lines.append({"k": "line", "n": a["name"], "why": f"its last {over:.1f} s: give the shot more seconds"})
        lip = shot.get("lip_line")
        if lip:  # LC H3 Lip Sync Plan: this segment's stretch of the recording, locked from its second to the end
            lp = _abs_input(str(lip.get("file", "")))
            if not lp or not os.path.isfile(lp):
                raise ValueError(f"[LC H3] Segment {i}'s recording {lip.get('file')} isn't there. Run LC H3 Lip Sync Plan again.")
            at = float(lip.get("at", 0.0))
            latent = _lock_line(latent, audio_vae, _read_wav(lp), at)
            locked.append(f"recording at {at:g} s")
        carry = ""
        if cont:
            tail_mp4 = _seg_path(folder, i - 1, "_tail.mp4")
            tail_wav = _seg_path(folder, i - 1, "_tail.wav")
            if not os.path.exists(tail_mp4):
                raise ValueError(f"[LC H3] Segment {i} continues segment {i - 1}, which isn't saved yet. Make segment {i - 1} first.")
            lat_path = _seg_path(folder, i - 1, "_latent.safetensors")
            kf = _latent_tail(lat_path, ovl_frames, width, height)
            if kf is not None and color_match > 0:  # 🎨 color carry: the latent tail's own drift guard
                ref_path = _seg_path(folder, _scene_start(plan, i - 1, folder), "_tail.mp4")
                if os.path.exists(ref_path) and os.path.abspath(ref_path) != os.path.abspath(tail_mp4):
                    carry = _color_carry(kf, vae, _read_mp4_frames(ref_path, width, height), color_match)
            if kf is None:
                tail = _read_mp4_frames(tail_mp4, width, height)[:ovl_frames]
                ref_path = _seg_path(folder, _scene_start(plan, i - 1, folder), "_tail.mp4")
                ref = None if os.path.abspath(ref_path) == os.path.abspath(tail_mp4) else _read_mp4_frames(ref_path, width, height) if color_match > 0 and os.path.exists(ref_path) else None
                tail = _color_match(tail, ref, color_match)
                kf = {"resolved_frame_index": 0, "latent": vae.encode(tail)}
                if os.path.exists(tail_wav):
                    a_lat, _ = _encode_ref_audio(audio_vae, _read_wav(tail_wav))
                    kf["audio_latent"] = a_lat
            keyframes.append(kf)
        elif shot.get("start_frame") and os.path.exists(_abs_input(shot["start_frame"])):
            # LC H3 Story: the shot's own start frame (e.g. the person in front of the shot's 360 view). H3 treats a
            # background picture as a hint only; a pinned first frame is followed exactly.
            from PIL import Image
            pic = torch.from_numpy(np.asarray(Image.open(_abs_input(shot["start_frame"])).convert("RGB"), dtype=np.float32) / 255.0)[None]
            img = _resize(pic, width, height, "center")
            images.append(img)
            keyframes.append({"resolved_frame_index": 0, "latent": vae.encode(img)})
        elif shot.get("return_to") and _is_done(folder, int(shot["return_to"])):
            # LC H3 Story: a cut back to a setup already shown opens on that shot's first frame, so the camera, the room
            # and who sits where come back exactly
            img = _read_mp4_frames(_seg_path(folder, int(shot["return_to"]), ".mp4"), width, height)[:1]
            images.append(img)
            keyframes.append({"resolved_frame_index": 0, "latent": vae.encode(img)})
        elif first_frame is not None:
            img = _resize(first_frame[:1], width, height, "center")  # crop like the story start frame (a stretch squeezes the opening)
            images.append(img)
            keyframes.append({"resolved_frame_index": 0, "latent": vae.encode(img)})
        end_frame = shot.get("end_frame")  # storyboard end frame: the segment has to land on this picture
        if end_frame:
            from PIL import Image
            p = _abs_input(end_frame)
            if not p or not os.path.isfile(p):
                raise ValueError(f"[LC H3] Segment {i}'s end frame {end_frame} isn't there (or is outside ComfyUI's input / output folders).")
            pic = torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0)[None]
            end_img = _resize(pic, width, height, "center")
            keyframes.append({"resolved_frame_index": frame_count - 1, "latent": vae.encode(end_img)})
        repair = "" if end_frame else _repair_pin(plan, folder, i, make, redo_after, frame_count, ovl_frames, cont, width, height,
                                                  vae, audio_vae)
        if repair:
            keyframes.append(repair[0])
        if (H3_OFFICIAL and not ref_items and prompt.startswith("integrated_multimodal_description: ")
                and (images or end_frame) and "aligns with the" not in prompt and "is fully referenced" not in prompt):
            # MiniMax's own First-Last-Frame layout: the text encoder sees the end picture too (the stock node passes it
            # as Picture 2), the guide's first line says which picture sits where, and the description is [Shot 1]
            first = bool(images)
            if end_frame:
                images.append(end_img)
            desc = prompt[len("integrated_multimodal_description: "):]
            if end_frame:
                land = (f"At the end of the shot, everything settles into the pose, framing and composition established by "
                        f"{'Picture 2' if first else '<Picture 1>'}.")
                head, sep, rest = desc.partition(NL + NL + "overall_soundscape:")
                desc = head.rstrip() + " " + land + sep + rest
            prompt = _align_line(first, bool(end_frame), frame_count / FPS) + NL + NL + "integrated_multimodal_description: [Shot 1] " + desc

        if ref_items:
            tokens = clip.tokenize(prompt, minimax_ref_items=ref_items)
        elif images:
            tokens = clip.tokenize(prompt, images=images)
        else:
            tokens = clip.tokenize(prompt)
        cond = clip.encode_from_tokens_scheduled(tokens)
        if keyframes:
            cond = node_helpers.conditioning_set_values(cond, {"minimax_keyframes": keyframes})
        if refs_out:
            cond = node_helpers.conditioning_set_values(cond, {"minimax_refs": refs_out})

        note_first_size(folder, width, height)
        segment = {"project": plan["project"], "folder": folder, "index": i, "count": len(shots), "mode": "CONTINUE" if cont else "CUT",
                   "seed": int(seed), "prompt": prompt, "width": width, "height": height, "frames": frame_count,
                   "overlap_frames": ovl_frames, "memory": "clip" if mem_clip is not None else (mem is not None), "reanchor": reanchor, "scene_start": _scene_start(plan, i, folder), "lead_frames": 0, "redo_after": redo_after.startswith("this +") and not repair, "pinned_end": bool(repair),
                   "refs": [f"<Picture {p['n']}> {p['role']} {p['name']}".strip() for p in (shot_refs or {}).get("pictures", [])]
                           + [f"<Audio {x['n']}> {x['role']} {x['name']}".strip() for x in (shot_refs or {}).get("audios", [])],
                   "locked_lines": locked, "line_spans": line_spans, "layout_from": layout_from,
                   "action": shot.get("action", ""), "start_frame": shot.get("start_frame") or None,  # the Story board's "changed since made"
                   "from_tail_mtime": os.path.getmtime(_seg_path(folder, i - 1, "_tail.mp4")) if cont else None,
                   # what it belongs to and what it was made from, by name: dates and places change
                   "shot_id": shot.get("shot_id"), "part": shot.get("part"), "made_from": {"prompt": shot.get("prompt"), "sig": shot.get("sig")}}
        if cont:
            segment["from_shot"] = _takes.shot_key(shots[i - 2], i - 1)
            segment["from_tail_id"] = _takes.live_meta(folder, i - 1).get("tail_id")
        elif shot.get("return_to") and not shot.get("start_frame") and _is_done(folder, int(shot["return_to"])):
            segment["return_take"] = _takes.live_meta(folder, int(shot["return_to"])).get("take_id")
        start_in = not cont and bool(shot.get("start_frame")) and os.path.exists(_abs_input(shot["start_frame"]))
        segment["used"], segment["left_out"] = _went_in(shot, refs, shot_refs, lock_lines, cont, mem_clip is not None or mem is not None,
                                                        start_in, cut_lines)
        segment["_plan"], segment["_refs"] = plan, refs  # for Segment Save's join and the Proof Sheet, not saved
        segment["_face_pics"] = {}  # every person's face pictures, for Segment Save's face check
        for pic in (refs or {}).get("pictures", []):
            if pic.get("role") in ("face", "full body") and pic.get("name") and pic.get("image") is not None:
                segment["_face_pics"].setdefault(pic["name"], []).append(pic["image"])
        info = (f"Segment {i} of {len(shots)} | {segment['mode']} | {frame_count} frames | seed {seed}"
                + (f" | starts from the end of segment {i - 1}" if cont else "") + (" | memory clip" if mem_clip is not None else " | memory on" if mem is not None else "")
                + (f" (face re-anchored: {reanchor})" if mem_clip is not None and reanchor else "")
                + (" | refs: " + ", ".join([f"<Picture {p['n']}> {p['name'] or p['role']}" for p in shot_refs["pictures"]]
                                          + [f"<Audio {x['n']}> {x['name']} ({x['role']})" for x in shot_refs.get("audios", [])]) if shot_refs else "")
                + (" | line locked: " + ", ".join(locked) if locked else "")
                + "".join(f" | ⚠️ {t}" for t in line_notes)
                + (f" | ⚠️ face memory OFF: {face_off()}" if face_off() else "")
                + (f" | repair: {repair[1]}" if repair else "") + (f" | {carry}" if carry else ""))
        n_pics = len((shot_refs or {}).get("pictures", []))
        if n_pics > SHOT_PICTURES_OK:
            info += (f" | ⚠️ {n_pics} pictures in one shot: heavy on VRAM, and H3 starts mixing them up. Fewer, named "
                     f"pictures hold better (one face per person, the place).")
        return (cond, latent, int(seed), segment, info, prompt)


def _cast_refs(folder: str, name: str) -> str | None:
    """Path to one person's face references (from their first solo shot), made from their saved head clip when an
    older project has the clip but no references yet. None when there is nothing to compare with."""
    path = _cast_path(folder, name, "_refs.npy")
    if os.path.exists(path):
        return path
    clip = _cast_path(folder, name, ".mp4")
    if not os.path.exists(clip) or _face_models() is None:
        return None
    frames = (_read_mp4_native(clip) * 255.0).round().to(torch.uint8).numpy()
    refs = _face_refs(frames)
    if refs is None:
        return None
    np.save(path, refs)
    return path


def _solo_name(segment: dict) -> str | None:
    """The one named person this segment is of ("Camera: close-up of Daniel"), from the project's plan."""
    try:
        with open(os.path.join(segment["folder"], "plan.json"), encoding="utf-8") as f:
            plan = json.load(f)
    except Exception:
        return None
    return _solo(segment.get("prompt", ""), _cast_names(plan))


_SAID_AT = re.compile(r"At (\d+(?:\.\d+)?) seconds, ([A-Z][\w'-]+(?: [a-z]+)?)(?: \(S\d+\))? says:?\s*(?:<d>\[\w+\]\s*(.+?)\s*</d>|[\"“](.+?)[\"”])", re.S)


def _voice_path(folder: str, name: str) -> str | None:
    """A person's saved voice: from their first line, else from their first solo close-up."""
    for p in (_cast_path(folder, name, "_voice.wav"), _cast_path(folder, name, ".wav")):
        if os.path.exists(p):
            return p
    return None


def _save_voice_memory(segment: dict, wave, sr: int):
    """The first line each person speaks ("At 1.20 seconds, Nova says: ..."): about 3 s of that stretch of sound, kept
    as their voice. A later shot that sends their face picture sends this as their voice too; without it H3 made up a
    new voice on every cut (Coffee Date: Nova's voice drifted in her close-up)."""
    if wave is None or not sr:
        return
    folder = segment["folder"]
    for m in _SAID_AT.finditer(segment.get("prompt", "")):
        name, words = m.group(2), (m.group(3) or m.group(4) or "")
        if os.path.exists(_cast_path(folder, name, "_voice.wav")):
            continue
        t0 = float(m.group(1))
        t1 = t0 + max(2.0, len(words.split()) / 2.5 + 0.6)
        a, b = int(t0 * sr), min(wave.shape[-1], int(t1 * sr))
        if b - a < int(1.5 * sr):  # too little of the line made it into the segment
            continue
        _write_wav(_cast_path(folder, name, "_voice.wav"), wave[:, a:b], sr)
        print(f"[LC H3] Saved {name}'s voice from their line in segment {segment['index']}.")


def _save_cast_memory(segment: dict, frames_u8: np.ndarray, wave, sr: int):
    """A shot of one named person ("Camera: close-up of Daniel"): keep about 3 s of their head and their voice, the
    loudest stretch (their line), as that person's memory. Later shots of them get it, so the face and voice match
    and nobody else is pulled into their close-up. Only the first solo shot of each person is kept."""
    folder = segment["folder"]
    try:
        with open(os.path.join(folder, "plan.json"), encoding="utf-8") as f:
            plan = json.load(f)
    except Exception:
        return
    name = _solo(segment.get("prompt", ""), _cast_names(plan))
    if not name or os.path.exists(_cast_path(folder, name, ".mp4")):
        return
    n, win = frames_u8.shape[0], 73  # 3 s, on H3's 17k+5 frame grid
    if n < win:
        return
    c0 = 0
    if wave is not None and sr:
        per = sr / FPS
        energy = [float(np.abs(wave[:, int(k * per):int((k + win) * per)]).mean()) for k in range(0, n - win + 1, 6)]
        c0 = int(np.argmax(energy)) * 6
    head = _solo_head_crop(frames_u8[c0:c0 + win])
    if head is None:
        return
    _encode(head, _cast_path(folder, name, ".mp4"), 8, "yuv444p")
    refs = _face_refs(frames_u8[c0:c0 + win])  # their own face, for checking their later shots
    if refs is not None:
        np.save(_cast_path(folder, name, "_refs.npy"), refs)
    if wave is not None and sr:
        _write_wav(_cast_path(folder, name, ".wav"), wave[:, int(c0 * sr / FPS):int((c0 + win) * sr / FPS)], sr)
    print(f"[LC H3] Saved {name}'s memory (face and voice) from segment {segment['index']}.")




def _locked(folder: str) -> set:
    """Segments locked 🔒 on the Story board (read from plan.json, so a lock set a moment ago counts)."""
    try:
        with open(os.path.join(folder, "plan.json"), encoding="utf-8") as f:
            return {k for k, sh in enumerate(json.load(f).get("shots", []), start=1) if sh.get("locked")}
    except Exception:
        return set()


def _history(folder: str, entry: dict) -> None:
    """One step for ↶ Undo on the Proof Sheet (takes/history.json, newest last)."""
    path = os.path.join(folder, "takes", "history.json")
    try:
        with open(path, encoding="utf-8") as f:
            hist = json.load(f)
    except Exception:
        hist = []
    hist.append({**entry, "time": time.time()})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _save_json(path, hist[-50:], indent=1)


_KIND_WORDS = {"refmod": "RefMod", "face": "face picture", "outfit": "outfit picture", "place": "place picture", "prop": "prop picture",
               "look": "look picture", "voice": "voice", "line": "recorded line", "lora": "LoRA", "start": "start frame",
               "end": "end frame", "memory": "face memory", "carry": "the end of the shot before"}
_ROLE_KIND = {"face": "face", "full body": "face", "outfit": "outfit", "setting": "place", "view": "place", "layout": "place", "prop": "prop",
              "voice": "voice", "line": "line"}


def left_out_words(items: list) -> str:
    """"LoRA x.safetensors (isn't in models/loras), Anika's voice (the file is missing)"."""
    out = []
    for x in items:
        word, name = _KIND_WORDS.get(x.get("k"), str(x.get("k"))), str(x.get("n") or "").strip()
        if x.get("k") == "lora":
            what = f"LoRA {os.path.basename(name.replace(chr(92), '/'))}"
        elif x.get("k") in ("place", "prop"):
            what = f"the picture of {name}" if name else f"the {word}"
        else:
            what = f"{name}'s {word}" if name else f"the {word}"
        out.append(what + (f" ({x['why']})" if x.get("why") else ""))
    return ", ".join(out)


def _went_in(shot: dict, refs: dict | None, shot_refs: dict | None, lock_lines: list, cont: bool, memory: bool,
             start: bool, notes: list) -> tuple:
    """(used, left out) for one take, for the Story board's tile: what H3 really got, and what the cards have for this
    shot that didn't get there (a file that's gone, a recording whose words the shot doesn't say)."""
    used, seen = [], set()

    def add(k, n=""):
        n = str(n or "").strip()
        if (k, n.lower()) not in seen:
            seen.add((k, n.lower()))
            used.append({"k": k, "n": n})

    if cont:
        add("carry")
    for p in (shot_refs or {}).get("pictures", []):
        kind = "refmod" if p.get("refmod") and p["role"] in ("face", "full body") else _ROLE_KIND.get(p["role"], "look")
        add(kind, p.get("name") or (p.get("note") if p.get("id") == "scene" else ""))
    for a in (shot_refs or {}).get("audios", []):
        add("voice", a.get("name"))
    for a in lock_lines:
        add("line", a.get("name"))
    if shot.get("lip_line"):
        add("line")
    if memory:
        add("memory")
    if start:
        add("start")
    if shot.get("end_frame"):
        add("end")

    lost = []
    action = str(shot.get("action") or "")
    speaks = bool(_SPOKEN.search(action))
    place = _norm_words(re.sub(r"^(the|a|an)\s+", "", str(shot.get("place_name") or ""), flags=re.I))
    line_id = f"{shot.get('shot_id')}_line"
    for m in (refs or {}).get("missing", []):
        role, name = m.get("role"), str(m.get("name") or "")
        if role == "line":
            hit = m.get("id") == line_id and speaks
        elif cont or shot.get("subject") == "nobody":  # a rolling shot takes people and place from the frames before it
            hit = False
        elif role in ("face", "full body", "outfit", "voice"):
            alone = shot.get("subject")
            named = name in shot["people"] if shot.get("people") else _mentions(action, name)
            hit = named and alone in (None, "", "everyone", name) and (role != "voice" or speaks)
            if role == "outfit" and "outfits" in shot:
                hit = hit and m.get("id") in (shot.get("outfits") or [])
        elif role in ("setting", "layout"):
            hit = bool(place) and place == _norm_words(re.sub(r"^(the|a|an)\s+", "", name, flags=re.I)) and shot.get("room") is not False
        elif role == "view":
            hit = bool(name) and name.strip().lower() == str(shot.get("view_name") or "").strip().lower()
        elif role == "prop":
            hit = _prop_named(action, {"name": name, "note": m.get("note")})
        else:
            hit = False
        if hit:
            lost.append({"k": _ROLE_KIND.get(role, "look"), "n": name, "why": m.get("why") or "the file is missing"})
    if not lock_lines and shot.get("shot_id") and any(a.get("id") == line_id for a in (refs or {}).get("audios", [])) and speaks:
        who = next((a.get("name") for a in refs["audios"] if a.get("id") == line_id), "")
        lost.append({"k": "line", "n": who, "why": "the shot says other words"})
    if shot.get("start_frame") and not cont and not start:
        lost.append({"k": "start", "n": "", "why": "the file is missing"})
    lost += notes
    return used, lost


def take_used(meta: dict) -> tuple:
    """(used, left out) of a saved take. A take from before this was kept: read from its reference list."""
    if "used" in meta or "left_out" in meta:
        return list(meta.get("used") or []), list(meta.get("left_out") or [])
    used = [{"k": "carry", "n": ""}] if meta.get("mode") == "CONTINUE" else []
    for r in meta.get("refs") or []:
        m = re.match(r"<(?:Picture|Audio) \d+> (full body|face|outfit|setting|view|layout|prop|voice|line|look|composition)\b ?(.*)", str(r))
        if m:
            x = {"k": _ROLE_KIND.get(m.group(1), "look"), "n": m.group(2).strip()}
            if x not in used:
                used.append(x)
    used += [{"k": "line", "n": str(t).split(" at ")[0]} for t in meta.get("locked_lines") or []]
    if meta.get("memory"):
        used.append({"k": "memory", "n": ""})
    if meta.get("start_frame"):
        used.append({"k": "start", "n": ""})
    return used, []


SHOT_PICTURES_OK = 4  # more than this in one shot: the Proof Sheet tags it


def _redo(segment: dict) -> str:
    """A segment made again: keep the old take, and with redo_after also set aside the CONTINUE segments that start
    from its ending (they no longer join), so index 0 makes them next."""
    folder, i = segment["folder"], segment["index"]
    if not _is_done(folder, i):
        return ""
    shots = (segment.get("_plan") or {}).get("shots") or []
    shot_at = lambda k: shots[k - 1] if k <= len(shots) else {}
    take = _takes.put_away(folder, i, shot_at(i))
    note = f" | redo: the old one is kept as take {take} (🎞 on its tile)"
    aside = []
    if os.path.exists(_seg_path(folder, i, "_up.mp4")):  # the old upscale is of the old take: make it again
        try:
            os.remove(_seg_path(folder, i, "_up.mp4"))
        except OSError as e:  # open in a player: keep going, the new take's json has no "up", so it counts as not upscaled
            print(f"[LC H3] Could not remove segment {i}'s old upscale: {e}")
        note += " (its upscale too: run LC H3 Upscale for it again)"
    if segment.get("redo_after"):
        nxt = []
        k = i + 1
        locked = _locked(folder)
        while k <= segment["count"] and _is_done(folder, k):
            with open(_seg_path(folder, k, ".json"), encoding="utf-8") as f:
                if json.load(f).get("mode") != "CONTINUE":
                    break
            if k in locked:  # a locked segment stays (it shows yellow: made from the old ending)
                note += f" | segment {k} is locked, so it was kept"
                break
            aside.append([k, _takes.put_away(folder, k, shot_at(k), move=True)])
            nxt.append(k)
            k += 1
        if nxt:
            note += (f" | segment{'s' if len(nxt) > 1 else ''} {', '.join(map(str, nxt))} set aside (they continue from this one):"
                     f" set index to 0 and queue {len(nxt)} more")
    _history(folder, {"kind": "redo", "index": i, "take": take, "aside": aside})
    return note


def _write_segment(segment: dict, frames_u8: np.ndarray, wave, sr: int, crf: int) -> str:
    """Write one segment's files (preview, part, tail, json with the face and color checks). Returns the info line."""
    folder, ovl = segment["folder"], segment["overlap_frames"]
    os.makedirs(folder, exist_ok=True)
    i = _takes.place_now(folder, segment)
    gone = not i  # taken out of the story while it rendered: made under a spare number, then parked with its shot
    if gone:
        i = 999
    if i != segment["index"]:  # the list changed while it rendered: the take goes to its shot, not to its old place
        print(f"[LC H3] Segment {segment['index']}'s shot " + ("was taken out" if gone else f"is segment {i} now") + ": its take is kept with it.")
        segment["index"] = i
        segment["_plan"] = _load_json(os.path.join(folder, "plan.json")) or segment.get("_plan")
        segment["count"] = len((segment["_plan"] or {}).get("shots") or []) or segment["count"]
    was = _takes.live_meta(folder, i) if _is_done(folder, i) else {}
    redo_note = _redo(segment)
    segment["take"] = _takes.next_number(folder, _takes.shot_key(segment, i))
    segment["take_id"] = _takes.new_id()
    # a repair lands on the old ending, so it keeps that ending's name: the shot after it still joins
    segment["tail_id"] = (was.get("tail_id") if segment.get("pinned_end") else None) or _takes.new_id()
    new_lat = segment.get("_latent_new")
    if new_lat and os.path.exists(new_lat):  # only now: _redo has just put the old take away with its own latent
        os.replace(new_lat, _seg_path(folder, i, "_latent.safetensors"))
    n = frames_u8.shape[0]
    per_frame = sr / FPS if sr else 0

    def _cut(a, b):
        return {"waveform": torch.from_numpy(wave[:, int(a * per_frame):int(b * per_frame)]).unsqueeze(0), "sample_rate": sr} if wave is not None else None

    start = ovl if segment["mode"] == "CONTINUE" else 0
    _encode(frames_u8, _seg_path(folder, i, ".mp4"), crf, audio=_cut(0, n))
    _encode(frames_u8[start:], _seg_path(folder, i, "_part.mp4"), crf, audio=_cut(start, n))
    # the tail is re-encoded as the next segment's guide, so keep it near lossless
    _encode(frames_u8[n - ovl:], _seg_path(folder, i, "_tail.mp4"), 8, "yuv444p")
    if wave is not None:
        _write_wav(_seg_path(folder, i, "_tail.wav"), wave[:, int((n - ovl) * per_frame):], sr)
    if segment.get("pinned_end") and _is_done(folder, i + 1):
        # a repair landed on the old ending: the next segment still joins, so it counts as made from this tail
        nxt = _seg_path(folder, i + 1, ".json")
        try:
            with open(nxt, encoding="utf-8") as f:
                meta = json.load(f)
            meta["from_tail_mtime"] = os.path.getmtime(_seg_path(folder, i, "_tail.mp4"))
            if not was.get("tail_id"):
                meta["from_tail_id"] = segment["tail_id"]
            made_t = os.path.getmtime(nxt)  # the Story board dates a take by its json: keep segment i + 1's date
            _save_json(nxt, meta, indent=1, ensure_ascii=False)
            os.utime(nxt, (made_t, made_t))
        except Exception as e:
            print(f"[LC H3] Repair segment {i}: couldn't mark segment {i + 1} as joining ({e}).")
    # the cast memory (kept under segment 1's name) comes from the first segment that shows a face: a story can open
    # on a van pulling up, and a memory of the van would be sent as "the people" to every later cut
    mem_files = ("_memory.png", "_face_ref.png", "_face_refs.npy", "_memory_clip.mp4", "_memory_head.mp4", "_memory_clip.wav",
                 "_memory.json")
    bi = _best_face_frame(frames_u8) if i == 1 or not os.path.exists(_seg_path(folder, 1, "_memory_clip.mp4")) else None
    if i == 1 and bi is None:
        for ext in mem_files:  # an older segment 1 left its memory behind
            if os.path.exists(_seg_path(folder, 1, ext)):
                os.remove(_seg_path(folder, 1, ext))
    if bi is not None:
        from PIL import Image
        best = frames_u8[bi]
        Image.fromarray(np.ascontiguousarray(_portrait_crop(best))).save(_seg_path(folder, 1, "_memory.png"))
        Image.fromarray(best).save(_seg_path(folder, 1, "_face_ref.png"))
        refs = _face_refs(frames_u8)
        if refs is not None:
            np.save(_seg_path(folder, 1, "_face_refs.npy"), refs)
        c0 = min(max(0, bi - 11), max(0, n - 22))  # the memory clip is centred on the best face too
        _encode(frames_u8[c0:c0 + 22], _seg_path(folder, 1, "_memory_clip.mp4"), 8, "yuv444p")
        head = _head_crop(frames_u8[c0:c0 + 22])
        if head is not None:
            _encode(head, _seg_path(folder, 1, "_memory_head.mp4"), 8, "yuv444p")
        if wave is not None:
            _write_wav(_seg_path(folder, 1, "_memory_clip.wav"), wave[:, int(c0 * per_frame):int((c0 + 22) * per_frame)], sr)
        with open(_seg_path(folder, 1, "_memory.json"), "w", encoding="utf-8") as f:
            json.dump({"from": i}, f)
    _save_cast_memory(segment, frames_u8, wave, sr)
    _save_voice_memory(segment, wave, sr)
    solo = _solo_name(segment) if i > 1 else None
    # your face pictures (Reference Assembler) are the truth: a close-up is checked against that person's picture,
    # any other shot against the whole cast. Without pictures: their first close-up, else segment 1.
    pics = segment.get("_face_pics") or {}
    mine = pics.get(solo) if solo else [im for ims in pics.values() for im in ims]
    pic_refs = _pic_face_refs(mine) if mine else None
    own = None if pic_refs is not None else (_cast_refs(folder, solo) if solo else None)
    face = _face_score(frames_u8, pic_refs if pic_refs is not None else (own or _seg_path(folder, 1, "_face_refs.npy")))
    if face is not None and (own or (pic_refs is not None and solo)):
        face["who"] = solo  # matched against this person's own face, not segment 1's
    if face is not None and pic_refs is not None:
        face["against"] = "picture"
    meta = {**{k: v for k, v in segment.items() if not k.startswith("_")}, "decoded_frames": n, "part_frames": n - start, "look": _look(frames_u8[n - ovl:]),
            "face": face, "settings": segment.get("_settings") or [], "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
    _save_json(_seg_path(folder, i, ".json"), meta, indent=1, ensure_ascii=False)
    if gone:
        no = _takes.put_away(folder, i, segment, move=True, parked=True)
        return f"This shot was taken out of the story while it rendered. Its take is kept (take {no}) and comes back with the shot."

    info = f"Saved segment {i} of {segment['count']}{' = shot ' + segment['_shot_label'] if segment.get('_shot_label') else ''} ({n - start} new frames) to {folder}"
    if face and i > 1 and face.get("match") is None:
        info += (". No clear face of the main person to check (the clear face was someone else's)" if face.get("others", 0) >= MIN_FACE_FRAMES
                 else ". No clear face to check (seen from behind or too small)")
    elif face and i > 1:
        verdict = "same person" if face["match"] >= FACE_SAME else "close" if face["match"] >= FACE_CLOSE else "⚠️ looks like someone else, try another seed"
        info += f". Face match{' to ' + face['who'] if face.get('who') else ''} {face['match']:.2f} ({verdict})"
    left = [k for k in range(1, int(segment["count"]) + 1) if not _is_done(folder, k)]
    more = [k for k in segment.get("_more") or [] if k != i and _is_done(folder, k)]  # LC H3 Make: edited shots still to remake
    if not left and more:
        _tell_ui({"project": segment["project"], "made": i, "left": len(more), "next": more[0], "changed": True})
    else:
        _tell_ui({"project": segment["project"], "made": i, "left": len(left), "next": left[0] if left else 0})
    if left:  # a redo can leave earlier segments (or none after it) still to make
        info += f". Next: segment {left[0]}."
    else:
        info += ". All segments done: the full video is joined."
    return info + redo_note


class LCH3SegmentSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "segment": (SEGMENT_TYPE, {"tooltip": "From LC H3 Segment 🎞️."}),
                "samples": ("LATENT", {"tooltip": "The sampled AV latent from your sampler."}),
                "vae": ("VAE", {"tooltip": "MiniMax H3 video VAE."}),
                "audio_vae": ("VAE", {"tooltip": "MiniMax H3 audio VAE."}),
                "crf": ("INT", {"default": 16, "min": 0, "max": 40, "tooltip": "mp4 quality. Lower = better and bigger. 16 is close to lossless."}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ("AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("audio", "info", "video")
    OUTPUT_TOOLTIPS = ("This segment's sound, for LC H3 Dialogue Check.",
                       "What was saved, the face match and how smooth every join is.", "The full video so far: every saved segment joined.")
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "LC AV/H3 Long Video"
    DESCRIPTION = ("Decodes and saves one segment (a preview mp4, the part for the final video and the ending the next segment "
                   "starts from), then joins every saved segment into <project>_full.mp4 and reports how smooth each join is.")

    def save(self, segment, samples, vae, audio_vae, crf, prompt=None, extra_pnginfo=None):
        latent = samples["samples"]
        if not getattr(latent, "is_nested", False):
            raise ValueError("[LC H3] Segment Save expects a MiniMax H3 AV latent.")
        video_lat, audio_lat = latent.unbind()[:2]
        segment["folder"] = project_dir(segment.get("project", ""))  # always the project's own folder in output/LC_H3
        # the sampler's own latent, for LC H3 Upscale later (it works from the latent, not the mp4). Under its own name
        # until the old take is kept: written over the old one first, a kept take got the new take's latent
        os.makedirs(segment["folder"], exist_ok=True)
        segment["_latent_new"] = _seg_path(segment["folder"], segment["index"], "_latent_new.safetensors")
        comfy.utils.save_torch_file({"video": video_lat.contiguous().cpu(), "audio": audio_lat.contiguous().cpu()}, segment["_latent_new"])
        images = vae.decode(video_lat)
        if images.ndim == 5:
            images = images.reshape(-1, *images.shape[-3:])
        audio = vae_decode_audio(audio_vae, samples)
        wave, sr = audio_parts(audio)
        lead = int(segment.get("lead_frames", 0))
        if lead:
            images = images[lead:]
            if wave is not None:
                wave = wave[:, int(round(lead * sr / FPS)):]
                audio = {"waveform": torch.from_numpy(wave).unsqueeze(0), "sample_rate": sr}

        frames_u8 = (images.clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
        from .lc_h3_project_settings import settings_of

        segment["_settings"] = settings_of(prompt)  # same dict: _write_segment updates index/_plan for the caller
        info = _write_segment(segment, frames_u8, wave, sr, crf)
        print(f"[LC H3] {info}")
        video, seams, failed = "", "", ""
        plan = segment.get("_plan")
        if plan:
            try:
                joined = LCH3Assemble().assemble(plan, 8, 15, crf, prompt=prompt, extra_pnginfo=extra_pnginfo)["result"]
                video, seams = joined[0], joined[1]
            except ValueError as exc:  # segment 1 is redone and not saved yet, etc.
                seams = str(exc)
            except comfy.model_management.InterruptProcessingException:
                raise
            except Exception as exc:  # ffmpeg failed: the segment is saved, so the run (and the chain) carries on, loudly
                failed = f"NOT JOINED: the full movie was not updated ({exc}). The segment itself is saved."
                seams = "⚠️ " + failed
                print(f"[LC H3] WARNING {failed}")
        if video and os.path.exists(video) and plan and all(_is_done(segment["folder"], k) for k in range(1, len(plan.get("shots", [])) + 1)):
            final = os.path.join(segment["folder"], f"{os.path.basename(segment['folder'])}.mp4")  # top of the project
            try:
                shutil.copy2(video, final)
                _takes.note_joined(segment["folder"], plan)
                seams = f"🎬 Finished movie: {final}" + (NL + NL + seams if seams else "")
            except OSError as exc:  # e.g. the old movie is open in a player
                failed = f"NOT COPIED: the finished movie {final} was not updated (is it open in a player?): {exc}"
                seams = "⚠️ " + failed + (NL + NL + seams if seams else "")
                print(f"[LC H3] WARNING {failed}")
        if failed:
            _warn_ui(segment.get("project", ""), failed)
            text = "⚠️ " + failed + NL + NL + info + (NL + NL + seams if seams else "")  # on top, so it is seen
        else:
            text = info + (NL + NL + seams if seams else "")
        return {"ui": {"text": [text]}, "result": (audio, text, video)}


def _listen_cuts(folder: str, plan: dict, segs: list) -> dict:
    """{segment: (frame the speaker's shot stops at, frame the listener's shot starts at)}: both takes say the same recorded
    line, each at its own second, so the same moment of the line is on both sides of the cut."""
    out = {}
    shots = plan.get("shots") or []
    for a, b in zip(segs, segs[1:]):
        i = b["index"]
        li = shots[i - 1].get("listen") if i <= len(shots) else None
        if not li or b["mode"] == "CONTINUE":
            continue
        ta, tb = _background.line_spans(folder, a), _background.line_spans(folder, b)
        if not ta or not tb:
            print(f"[LC H3] Segment {i}: no recorded line in both takes, so the movie doesn't cut to the listener. Make both again.")
            continue
        fa, fb = int(round((ta[0][0] + li["cut"]) * FPS)), int(round((tb[0][0] + li["cut"]) * FPS))
        na, nb = int(a.get("decoded_frames") or a["frames"]), int(b.get("decoded_frames") or b["frames"])
        if int(a.get("overlap_frames", 0)) * (a["mode"] == "CONTINUE") + 6 < fa < na - 6 and 0 < fb < nb - 6:
            out[i] = (fa, fb)
    return out


def _read_audio(path: str, sr: int = 48000) -> np.ndarray:
    """mp4 audio -> float32 [2, T] at sr (zeros if the file has no audio)."""
    cmd = [_ffmpeg_bin(), "-v", "error", "-i", path, "-vn", "-f", "f32le", "-ac", "2", "-ar", str(sr), "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T.copy() if raw else np.zeros((2, 0), np.float32)


def _gray(frame: np.ndarray) -> np.ndarray:
    return frame[::8, ::8].astype(np.float32).mean(axis=2)


_ONE_JOIN = threading.RLock()  # the board joins in the background: never two joins of the same files at once
JOIN_THREAD = threading.local()  # .background: a join no run waits for, so it must not take a run's Stop for its own


def _one_join(fn):
    @functools.wraps(fn)
    def run(*args, **kwargs):
        with _ONE_JOIN:
            return fn(*args, **kwargs)
    return run


class LCH3Assemble:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "plan": (PLAN_TYPE, {"tooltip": "From LC Vision Showrunner 🎬 (a saved plan loads instantly)."}),
                "blend_frames": ("INT", {"default": 8, "min": 0, "max": 30, "tooltip": "CONTINUE joins: crossfades this many frames of the old ending into the remade start (picture and sound), so the join doesn't pop. 0 = hard join."}),
                "seam_fade_ms": ("INT", {"default": 15, "min": 0, "max": 200, "tooltip": "CUT joins: a tiny audio fade so the cut doesn't click."}),
                "crf": ("INT", {"default": 16, "min": 0, "max": 40}),
            },
            "optional": {
                "after": ("STRING", {"forceInput": True, "tooltip": "Wire LC H3 Segment Save's info here, so the join runs after the new segment is saved (in the same workflow)."}),
                "version": (["normal", "upscaled"], {"default": "normal", "tooltip": "upscaled: joins the LC H3 Upscale copies instead (every segment needs one) into <project>_full_upscaled.mp4."}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("path", "seam_report")
    FUNCTION = "assemble"
    OUTPUT_NODE = True
    CATEGORY = "LC AV/H3 Long Video"
    DESCRIPTION = ("Joins every saved segment into one mp4, crossfading each CONTINUE join over the shared overlap, "
                   "and reports how smooth every join is. Streams frames to ffmpeg, never the whole video in RAM.")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    @_one_join
    def assemble(self, plan, blend_frames, seam_fade_ms, crf, after=None, version="normal", prompt=None, extra_pnginfo=None):
        folder = project_dir(plan["project"])
        segs = []
        for i in range(1, len(plan.get("shots", [])) + 1):
            if not _is_done(folder, i):
                break
            with open(_seg_path(folder, i, ".json"), encoding="utf-8") as f:
                segs.append(json.load(f))
        if not segs:
            raise ValueError(f"[LC H3] No saved segments in {folder}.")
        up = version == "upscaled"
        if up:
            missing = [s_["index"] for s_ in segs if not s_.get("up") or not os.path.exists(_seg_path(folder, s_["index"], "_up.mp4"))]
            if missing:
                raise ValueError(f"[LC H3] Not upscaled yet: segment{'s' if len(missing) > 1 else ''} {', '.join(map(str, missing))}. "
                                 "Run LC H3 Upscale for them first (index 0 takes the next one), or set version to normal.")
            w, h = segs[0]["up"]["width"], segs[0]["up"]["height"]
        else:
            w, h = segs[0]["width"], segs[0]["height"]
        w, h = _video_size(w, h)
        sr = 48000
        spf = sr / FPS
        ff = _ffmpeg_bin()
        dest = os.path.join(work_dir(folder), f"{os.path.basename(folder)}_full{'_upscaled' if up else ''}.mp4")
        tmp = tempfile.mkdtemp(prefix="lc_h3_")
        video = os.path.join(tmp, "v.mp4")
        enc = subprocess.Popen([ff, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
                                "-vf", bt709_vf(), "-c:v", "libx264", "-crf", str(int(crf)), "-pix_fmt", "yuv420p"] + BT709_TAGS + [video],
                               stdin=subprocess.PIPE)
        audio_out, steps, joins = [], [], []
        state = {"written": 0, "prev": None}

        def emit(frames):
            for fr in frames:
                g = _gray(fr)
                if state["prev"] is not None:
                    steps.append(float(np.abs(g - state["prev"]).mean()))
                state["prev"] = g
            enc.stdin.write(np.ascontiguousarray(frames).tobytes())
            state["written"] += len(frames)

        def fade(a, d, out):
            if d and a.shape[1] > d:
                a = a.copy()
                ramp = np.linspace(1, 0, d, dtype=np.float32) if out else np.linspace(0, 1, d, dtype=np.float32)
                if out:
                    a[:, -d:] *= ramp
                else:
                    a[:, :d] *= ramp
            return a

        try:
            sound_ovl, full_audio = {}, None  # audio seam check: the CONTINUE blend's overlap score, the joined sound
            background = _background.Mixer(folder, segs, sr)  # the place's own sound under its shots (off by default)
            held_v, held_a, held_pre = None, None, 0  # the previous segment's last frames / audio, held back for blending
            listens = _listen_cuts(folder, plan, segs)  # {the listener's segment: (last frame of the speaker, first of the listener)}
            play_on = None
            trims = _takes.trims(folder, len(segs))  # ✂ start scene here / end scene here
            _takes.JOINED_WITH[os.path.realpath(folder)] = trims
            for k, seg in enumerate(segs):
                if not getattr(JOIN_THREAD, "background", False):
                    comfy.model_management.throw_exception_if_processing_interrupted()
                i = seg["index"]
                full = _seg_path(folder, i, "_up.mp4" if up else ".mp4")
                frames = (_read_mp4_frames(full, w, h) * 255.0).round().to(torch.uint8).numpy()
                aud = background.clean(i, _read_audio(full, sr))
                nxt = segs[k + 1] if k + 1 < len(segs) else None
                n, ovl = len(frames), int(seg.get("overlap_frames", 0))
                if i in listens:
                    said = _background.line_spans(folder, seg)
                    if said:  # a take that says the line's last words again: only the speaker's own sound is wanted
                        q0 = max(0, int((said[-1][1] + 0.05) * sr))
                        aud[:, q0:] = 0.0
                    # 👂 the picture cuts to the listener in the middle of the line, the speaker's sound plays on
                    start = listens[i][1]
                    if nxt is not None and nxt["mode"] == "CONTINUE":
                        # the next shot carries on from this take's last frames, so it plays to its end: once the
                        # speaker's sound is over, this take's own sound goes on
                        at = int(round(start * spf)) + play_on.shape[1]
                        if at < aud.shape[1]:
                            d = min(int(sr * 0.1), play_on.shape[1], at)
                            up_ = np.sin(np.linspace(0, np.pi / 2, d, dtype=np.float32))
                            play_on = np.concatenate([play_on[:, :play_on.shape[1] - d],
                                                      play_on[:, play_on.shape[1] - d:] * up_[::-1] + aud[:, at - d:at] * up_, aud[:, at:]], axis=1)
                    n = min(n, start + int(round(play_on.shape[1] / spf)))
                    joins.append((i, "CUT", state["written"]))
                    whole = play_on
                    play_on = np.zeros((2, int(round(n * spf))), np.float32)  # this shot's frame clock
                    a0 = int(round(start * spf))
                    piece = whole[:, :play_on.shape[1] - a0]
                    play_on[:, a0:a0 + piece.shape[1]] = piece
                    aud = fade(play_on, int(sr * 0.2), True) if whole.shape[1] > piece.shape[1] + spf else play_on
                elif seg["mode"] == "CONTINUE" and k > 0:
                    # the old ending and the remade start show the same moments: crossfade them, then go on with new frames
                    nb = len(held_v) - held_pre if held_v is not None else 0
                    if nb:
                        t = (np.arange(1, nb + 1, dtype=np.float32) / (nb + 1))[:, None, None, None]
                        blend = held_v[held_pre:] * (1 - t) + frames[ovl - nb:ovl] * t
                        # H3's replayed opening pumps in brightness at its 17-frame chunk edges and dips where the
                        # new footage starts (a repaired ending carries the same dip): smooth the brightness from a few
                        # frames before the blend into the first new frames
                        m = max(0, min(JOIN_SMOOTH_AFTER, n - ovl - blend_frames))
                        win = _smooth_light(np.concatenate([held_v[:held_pre].astype(np.float32), blend,
                                                            frames[ovl:ovl + m].astype(np.float32)]))
                        # the sound's crossfade is the blend alone: the few earlier frames are picture only (held_pre),
                        # their sound is already out. Counting them here skipped 0.25 s of the new shot's sound
                        new_a = aud[:, int(round((ovl - nb) * spf)):int(round(ovl * spf))]
                        nb += held_pre
                        emit(win[:nb])
                        if m:
                            frames[ovl:ovl + m] = win[nb:]  # this segment's own array, read just above
                        ln = min(new_a.shape[1], held_a.shape[1])
                        if k and segs[k - 1]["index"] in listens:
                            # out of a listener's shot: H3's opening repeats what was said there, so it stays out
                            audio_out.append(held_a)
                            d = min(int(sr * 0.12), aud.shape[1] - int(round(ovl * spf)))
                            o0 = int(round(ovl * spf))
                            aud[:, o0:o0 + d] *= np.linspace(0, 1, d, dtype=np.float32) ** 2
                        elif any(str(x).startswith("recording at") for x in seg.get("locked_lines") or []):
                            # lip sync: the opening is H3 saying the old ending again in its own timing; the old
                            # segment's sound is the real recording, so it plays on (a crossfade doubles a word)
                            audio_out.append(held_a)
                        else:
                            ta = np.linspace(0, 1, ln, dtype=np.float32)
                            audio_out.append(held_a[:, :ln] * np.cos(ta * np.pi / 2) + new_a[:, :ln] * np.sin(ta * np.pi / 2))
                        try:
                            sound_ovl[i] = _seam_audio.overlap_metrics(held_a[:, :ln], new_a[:, :ln], sr)
                        except Exception:
                            pass
                    start = ovl
                    joins.append((i, "CONTINUE", state["written"]))
                else:
                    start = int(seg.get("trim_start", 0))  # it carried on from a shot that was cut since
                    if k > 0:
                        d = int(sr * seam_fade_ms / 1000)
                        audio_out[-1] = fade(audio_out[-1], d, True)
                        aud = fade(aud, d, False)
                        joins.append((i, "CUT", state["written"]))
                # hold back this segment's last frames when the next segment will blend into them
                keep = min(blend_frames, int(nxt.get("overlap_frames", 0))) if nxt is not None and nxt["mode"] == "CONTINUE" else 0
                body_end = n - keep
                if nxt is not None and nxt["index"] in listens:
                    body_end = listens[nxt["index"]][0]
                    play_on = aud[:, int(round(body_end * spf)):int(round(n * spf))]
                if i in trims and i not in listens:
                    a, b = start, body_end
                    if seg["mode"] != "CONTINUE" or k == 0:
                        a = start + trims[i][0]
                    if not keep and (nxt is None or nxt["index"] not in listens):
                        b = min(body_end, start + trims[i][1])
                    if b - a >= 6:
                        d = int(sr * 0.01)  # a cut inside the sound never clicks
                        if a > start:
                            a0 = int(round(a * spf))
                            aud[:, a0:a0 + d] *= np.linspace(0, 1, d, dtype=np.float32)
                        if b < body_end:
                            b0 = int(round(b * spf))
                            aud[:, b0 - d:b0] *= np.linspace(1, 0, d, dtype=np.float32)
                        start, body_end = a, b
                # a few more frames of picture (not sound) wait too, so the join's brightness smoothing can reach them
                held_pre = min(JOIN_SMOOTH_BEFORE, max(0, body_end - start)) if keep else 0
                emit(frames[start:body_end - held_pre])
                audio_out.append(aud[:, int(round(start * spf)):int(round(body_end * spf))])
                held_v = frames[body_end - held_pre:] if keep else None
                held_a = aud[:, int(round(body_end * spf)):int(round(n * spf))] if keep else None
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError(f"ffmpeg could not write the movie (error {enc.returncode}). Is the disk full?")
            wav = os.path.join(tmp, "a.wav")
            full_audio = np.concatenate(audio_out, axis=1)
            full_audio = background.lay(full_audio, [(segs[0]["index"], 0)] + [(i, int(round(at * spf))) for i, _, at in joins])
            if background.note:
                print(f"[LC H3] {background.note}")
                _warn_ui(os.path.basename(folder), background.note, title="LC H3: background sound", life=20000)
            _write_wav(wav, full_audio, sr)
            # the prompt + workflow go on the joined movie as tags: CivitAI reads those from an uploaded video
            meta_in, meta_map = metadata_args(comfy_tags(prompt, extra_pnginfo), tmp, 2)
            subprocess.run([ff, "-y", "-v", "error", "-i", video, "-i", wav] + meta_in + ["-map", "0:v", "-map", "1:a"] + meta_map +
                           ["-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart+use_metadata_tags", dest],
                           check=True, capture_output=True)
        finally:
            if enc.poll() is None:
                enc.kill()
                enc.wait()  # let go of v.mp4, or the temp folder can't be removed on Windows
            shutil.rmtree(tmp, ignore_errors=True)

        # seam check: the biggest frame-to-frame jump around each join vs the normal motion nearby
        lines, report = [], []
        for i, mode, pos in joins:
            # the steps across the join (or across the blend) vs the 10 steps either side of it
            lo = max(0, pos - (blend_frames if mode == "CONTINUE" else 0) - 1)
            win = steps[lo:pos]
            around = steps[max(0, lo - 10):lo] + steps[pos:pos + 10]
            if not win or not around:
                continue
            ratio = max(win) / max(1e-3, float(np.median(around)))
            flag = bool(mode == "CONTINUE" and ratio > 1.6)
            row = {"segment": i, "mode": mode, "time_s": round(pos / FPS, 2), "jump": round(ratio, 2), "flag": flag}
            if mode == "CONTINUE":
                lines.append(f"{pos / FPS:6.2f} s  segment {i - 1} -> {i}: {ratio:.2f}x normal motion" + ("  ⚠️ check this join" if flag else ""))
            else:
                lines.append(f"{pos / FPS:6.2f} s  segment {i - 1} -> {i}: cut")
            # the sound at the join: level / room-tone steps, how alike it sounds, silent holes (a cut is meant to change)
            try:
                if full_audio is not None and mode == "CONTINUE":
                    am = _seam_audio.join_metrics(full_audio, sr, pos / FPS)
                    if sound_ovl.get(i):
                        am["overlap"] = sound_ovl[i]
                    row["audio"] = am
                    lines.append("          sound: " + _seam_audio.describe(am))
            except Exception as e:
                print(f"[LC H3] audio seam check skipped: {e}")
            report.append(row)
        stale = []
        for s_ in segs:
            prev_tail = _seg_path(folder, s_["index"] - 1, "_tail.mp4")
            if s_["mode"] == "CONTINUE" and not _takes.joins(_takes.live_meta(folder, s_["index"] - 1), prev_tail, s_):
                stale.append(s_["index"])
        # drift check: each segment's ending vs the ending of the segment its scene started with
        looks = {s["index"]: s for s in segs if s.get("look")}
        drift_lines, drift = [], []
        for s in segs:
            k = s.get("scene_start", s["index"])
            if s["mode"] != "CONTINUE" or s["index"] not in looks or k not in looks:
                continue
            a, b = looks[k]["look"], s["look"]
            de = math.sqrt((a["L"] - b["L"]) ** 2 + (a["a"] - b["a"]) ** 2 + (a["b"] - b["b"]) ** 2)
            warm = (b["a"] - a["a"]) + (b["b"] - a["b"])
            flag = de > 6.0
            drift.append({"segment": s["index"], "scene_start": k, "delta_e": round(de, 2), "warmer_by": round(warm, 2),
                          "brightness": round(b["L"] - a["L"], 2), "flag": flag})
            drift_lines.append(f"segment {s['index']} vs {k}: color shift {de:.1f}"
                               + (f" (warmer +{warm:.1f})" if warm > 2 else f" (cooler {warm:.1f})" if warm < -2 else "")
                               + ("  ⚠️ drifting: raise color_match on the next segment" if flag else ""))
        # face check: how much each segment's face matches segment 1's
        faces, face_lines = [], []
        for s in segs:
            fc = s.get("face")
            if s["index"] == 1 or not fc or fc.get("match") is None:
                continue
            m = fc["match"]
            flag = m < FACE_CLOSE
            faces.append({"segment": s["index"], "mode": s["mode"], "match": m, "low": fc.get("low"), "flag": flag, "who": fc.get("who")})
            face_lines.append(f"segment {s['index']} ({s['mode'].lower()}{', ' + fc['who'] if fc.get('who') else ''}): {m:.2f} "
                              + ("same person" if m >= FACE_SAME else "close" if m >= FACE_CLOSE else "⚠️ looks like someone else, redo with another seed"))
        _save_json(os.path.join(work_dir(folder), "seams.json"), {"joins": report, "drift": drift, "faces": faces}, indent=1)
        seam_text = ("Join smoothness (1.00x = as smooth as the rest of the video, over 1.60x is flagged; sound steps over 12 dB and silent holes over 0.6 s too):\n" + "\n".join(lines)) if lines else "No joins yet."
        if stale:
            seam_text += NL + NL + "⚠️ " + ", ".join(f"segment {k}" for k in stale) + (
                " continued from an older version of the segment before it (that one was redone). Redo "
                + ("it" if len(stale) == 1 else "them") + " so the join lines up.")
        if drift_lines:
            seam_text += ("\n\nColor drift inside each scene (under 3 = invisible, over 6 is flagged; a scene that walks "
                          "into new light on purpose will read high):\n" + "\n".join(drift_lines))
        if face_lines:
            seam_text += (NL + NL + f"Face match to your cast card pictures, or without pictures to segment 1 / that person's first close-up (0 to 1; {FACE_SAME:.2f} and up = same person, "
                          f"{FACE_CLOSE:.2f} to {FACE_SAME:.2f} = close, under {FACE_CLOSE:.2f} = someone else):" + NL + NL.join(face_lines))
        written = state["written"]
        info = f"Joined {len(segs)} segment(s) into {dest} ({written} frames, {written / FPS:.2f} s)"
        print(f"[LC H3] {info}\n{seam_text}")
        return {"ui": {"text": [info + "\n\n" + seam_text]}, "result": (dest, seam_text)}


# Segment, Segment Save and Assemble are no longer nodes: LC H3 Make runs them (2026-11-01).
NODE_CLASS_MAPPINGS = {}

NODE_DISPLAY_NAME_MAPPINGS = {}
