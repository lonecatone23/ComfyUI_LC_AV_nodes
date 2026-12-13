"""
LC H3 Lip Sync Plan
-------------------
Turns a sound pipe into a Showrunner plan, so a recording of any length is lip synced one short segment per run with
LC H3 Segment -> sampler -> LC H3 Segment Save -> LC H3 Assemble (nothing long is held in memory: a 2 minute movie
renders on a small card). Segment 1 starts from the start picture; every later segment carries straight on (CONTINUE)
from the one before. Each segment gets its stretch of the recording locked into its sound (shot["lip_line"]) and its
prompt: LC Vision Moviemaker's segment (with each line's tone) or the scene text plus the timed lines.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time

import numpy as np
import torch

import folder_paths

from .lc_av_media import write_wav
from .lc_h3_line_cuts import FPS, cut_part
from .lc_h3_segment import PLAN_TYPE, project_dir
from .lc_sound_pipe import PIPE_TYPE


def _safe(project: str) -> str:
    return os.path.basename(project_dir(project))


class LCH3LipSyncPlan:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sound_pipe": (PIPE_TYPE, {"tooltip": "LC Sound Pipe (with Moviemaker's segments from LC Sound Pipe Edit, if you use it)."}),
                "project": ("STRING", {"default": "Lip Sync", "tooltip": "The project folder (output/LC_H3/<project>). A new recording or new prompts start the segments over; the old ones move to takes_old_<time>."}),
                "scene": ("STRING", {"multiline": True, "default": "", "tooltip": "Who is on screen and where: looks, clothes, place, light, camera. Goes into every segment. Leave the lines out: they come from the recording."}),
            },
            "optional": {
                "start_picture": ("IMAGE", {"tooltip": "Segment 1's first frame (her look and the place). Without it, wire LC H3 Segment's first_frame."}),
            },
        }

    RETURN_TYPES = (PLAN_TYPE, "STRING", "INT")
    RETURN_NAMES = ("plan", "info", "segments")
    OUTPUT_TOOLTIPS = ("A Showrunner plan: wire it into LC H3 Segment and LC H3 Assemble.",
                       "Every segment's stretch of the recording.", "How many segments the recording needs.")
    FUNCTION = "build"
    CATEGORY = "LC AV/H3 Long Video"
    DESCRIPTION = ("Lip sync any length of recording, one short segment per run: turns a sound pipe into a Showrunner plan "
                   "for LC H3 Segment, Segment Save and Assemble. Every segment carries on from the one before, its stretch "
                   "of the recording locked into the sound.")

    def build(self, sound_pipe, project, scene, start_picture=None):
        sp = sound_pipe or {}
        pl, audio, words = sp.get("plan"), sp.get("audio"), sp.get("words_json")
        if not pl or audio is None or not words:
            raise ValueError("[LC H3 Lip Sync Plan] The sound pipe has no recording or plan. Wire LC Sound Pipe.")
        folder = project_dir(project)
        name = _safe(project)
        rel = f"lc_h3_lipsync/{name}"
        indir = os.path.join(folder_paths.get_input_directory(), "lc_h3_lipsync", name)
        prompts = sp.get("prompts")
        ovl = int(pl.get("overlap_frames", 39))
        ovl_s = ovl / FPS
        scene = (scene or "").strip()

        wave = audio["waveform"][0].float().cpu().numpy()
        sig = hashlib.sha1(json.dumps({"plan": pl, "words": words, "prompts": prompts, "scene": scene,
                                       "speaker": sp.get("speaker"), "cues": sp.get("cues"),
                                       "audio": hashlib.sha1(np.ascontiguousarray(wave).tobytes()).hexdigest(),
                                       "pic": hashlib.sha1(start_picture[:1].cpu().numpy().tobytes()).hexdigest()
                                       if start_picture is not None else ""}, sort_keys=True, default=str).encode()).hexdigest()[:16]
        old = {}
        try:
            with open(os.path.join(folder, "plan.json"), encoding="utf-8") as f:
                old = json.load(f)
        except Exception:
            pass
        takes = os.path.join(folder, "takes")
        if old and old.get("lipsync_sig") != sig and os.path.isdir(takes) and os.listdir(takes):
            gone = os.path.join(folder, f"takes_old_{time.strftime('%Y%m%d_%H%M%S')}")
            shutil.move(takes, gone)
            print(f"[LC H3 Lip Sync Plan] New recording or prompts: the old segments moved to {gone}.")
        os.makedirs(folder, exist_ok=True)
        os.makedirs(indir, exist_ok=True)

        start_rel = ""
        if start_picture is not None:
            from PIL import Image
            arr = (start_picture[0].clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
            Image.fromarray(arr).save(os.path.join(indir, "start.png"))
            start_rel = f"{rel}/start.png"

        shots, rows = [], []
        n = len(pl["parts"])
        start_s = 0.0
        for p in range(1, n + 1):
            line, frames, secs, prompt, _n, _info = cut_part(audio, words, p, pl, sp.get("speaker") or "she", sp.get("cues"), prompts)
            w = line["waveform"][0].float().cpu().numpy()
            write_wav(os.path.join(indir, f"part_{p:03d}.wav"), np.clip(w, -1.0, 1.0), int(line["sample_rate"]))
            body = prompt if (isinstance(prompts, list) and p - 1 < len(prompts) and str(prompts[p - 1]).strip()) else \
                ((scene + "\n\n") if scene else "") + prompt
            shot = {"index": p, "mode": "CUT" if p == 1 else "CONTINUE", "action": body.strip(), "start_s": round(start_s, 3),
                    "frames": int(frames), "lip_line": {"file": f"{rel}/part_{p:03d}.wav", "at": 0.0 if p == 1 else round(ovl_s, 3)}}
            if p == 1 and start_rel:
                shot["start_frame"] = start_rel
            shots.append(shot)
            pp = pl["parts"][p - 1]
            rows.append(f"{p}: {pp['start']:.2f}-{pp['end']:.2f} s ({frames} frames)")
            start_s += secs
        seg_frames = int(shots[0]["frames"])
        plan = {"version": 1, "source": "lipsync", "project": project, "story": scene, "style": scene, "fps": FPS,
                "segment_s": round(seg_frames / FPS, 3), "overlap_s": round(ovl_s, 3), "segment_frames": seg_frames,
                "overlap_frames": ovl, "segments": n, "shots": shots, "warnings": [], "lipsync_sig": sig,
                "created": old.get("created") if old.get("lipsync_sig") == sig else time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(os.path.join(folder, "plan.json"), "w", encoding="utf-8") as f:
            json.dump(plan, f, ensure_ascii=False, indent=1)
        info = f"{project}: {n} segments, {start_s:.1f} s. " + " | ".join(rows)
        print(f"[LC H3 Lip Sync Plan] {info}")
        return {"ui": {"text": [info]}, "result": (plan, info, n)}


NODE_CLASS_MAPPINGS = {"LCH3LipSyncPlan": LCH3LipSyncPlan}
NODE_DISPLAY_NAME_MAPPINGS = {"LCH3LipSyncPlan": "LC H3 Lip Sync Plan 🎙🎞️"}
