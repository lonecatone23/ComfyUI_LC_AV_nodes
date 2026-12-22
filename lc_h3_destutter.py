"""
LC H3 De-stutter
----------------
Fixes the judder of H3 turbo takes: every 4th frame the picture holds still while the rest moves.

- A held frame is one pose shown twice. That pose is placed halfway between its two frames, and both frames are
  redrawn by RIFE on the way to the next pose, so the motion steps evenly.
- Every other frame stays as rendered: the frame count, the length and the sound don't change.
- Hard cuts are never drawn across. A joined movie is checked shot by shot.
- auto acts only on a shot that holds in a steady 4-frame rhythm (the turbo LoRA's stutter), so even motion is
  left alone. on fixes every held frame it finds, on a beat or not.
- RIFE comes from LC Frame Interpolate (same models, same folders).
"""
from __future__ import annotations

import numpy as np
import torch
from tqdm import tqdm

import comfy.model_management as mm
import comfy.utils

from .lc_frame_interpolate import CROSSFADE, DEFAULT, VERSIONS, _load, _warp_grid, model_choices

HOLD = 0.6        # a step under 60% of the steps around it is held
MOVING = 0.25     # ...when the steps around it move at least this far (px on a 256 wide copy)
CUT = 4.0         # a step 4x the steps around it is a hard cut
MIN_HOLDS = 6     # auto: a shot needs this many holds...
THREADS = 12      # the flow check runs on small pictures: more CPU threads than this only wait on each other
SHARE = 0.08      # ...on 8% or more of its moving steps...
LOCK = 0.6        # ...with 60% or more of them on the same step of the 4-frame cycle


def _motion(images):
    """Motion of each step (frame i -> i+1), optical flow on a 256 wide grey copy: px per step. On a machine with a lot
    of cores (a rented pod) the threads are capped: 406 frames took 6 minutes uncapped, under 30 s at 12."""
    import cv2

    cv_was, torch_was = cv2.getNumThreads(), torch.get_num_threads()
    if cv_was > THREADS:
        cv2.setNumThreads(THREADS)
    if torch_was > THREADS:
        torch.set_num_threads(THREADS)
    try:
        return _flow(images, cv2)
    finally:
        if cv_was > THREADS:
            cv2.setNumThreads(cv_was)
        if torch_was > THREADS:
            torch.set_num_threads(torch_was)


def _flow(images, cv2):
    n, h, w = images.shape[:3]
    sh = max(2, int(h * 256 / w) // 2 * 2)
    out, prev = [], None
    for i in range(n):
        g = (images[i, ..., :3].float().mean(-1).clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
        g = cv2.resize(g, (256, sh), interpolation=cv2.INTER_AREA)
        if prev is not None:
            fl = np.linalg.norm(cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0), axis=2)
            out.append(float(np.median(fl) * 0.5 + np.mean(fl) * 0.5))
        prev = g
    return np.array(out)


def _around(m, t):
    return float(np.median([m[j] for j in range(max(0, t - 3), min(len(m), t + 4)) if j != t]))


def plan(m, mode):
    """Held steps to redraw. Returns (holds, report lines)."""
    if len(m) < 8:
        return [], ["too short to judge"]
    cuts = [t for t in range(len(m)) if m[t] > CUT * max(0.05, _around(m, t))]
    bounds = [-1] + cuts + [len(m)]
    holds, lines = [], []
    for s in range(len(bounds) - 1):
        a, b = bounds[s] + 1, bounds[s + 1]          # steps a .. b-1 belong to this shot
        shot, moving = [], 0
        for t in range(max(a, 1), b - 1):            # frames t-1 and t+2 must exist, inside the shot
            r = _around(m, t)
            if r <= MOVING:
                continue
            moving += 1
            if m[t] < HOLD * r and (not shot or shot[-1] < t - 1):
                shot.append(t)
        phase = [0, 0, 0, 0]
        for t in shot:
            phase[(t - a) % 4] += 1
        lock = max(phase) / len(shot) if shot else 0.0
        share = len(shot) / moving if moving else 0.0
        steady = len(shot) >= MIN_HOLDS and share >= SHARE and lock >= LOCK
        act = bool(shot) and (mode == "on" or (mode == "auto" and steady))
        if act:
            holds += shot
        lines.append(f"shot {s + 1} ({b - a + 1} frames): {len(shot)} held of {moving} moving steps, "
                     f"{lock:.0%} on one beat -> {'fixed' if act else 'left alone'}")
    return holds, lines


class LCH3Destutter:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The take or the joined movie, before frame interpolation."}),
                "mode": (["auto", "on", "off"], {"default": "auto",
                                                 "tooltip": "auto fixes a shot only when it holds every 4th frame "
                                                            "(the turbo stutter) and leaves even motion alone. on fixes "
                                                            "every held frame it finds, on a beat or not. "
                                                            "off passes the frames through."}),
                "model": (model_choices(), {"default": DEFAULT,
                                            "tooltip": "The RIFE model that redraws the held frames. rife426.pth "
                                                       "downloads once (21 MB) if missing. crossfade blends instead "
                                                       "(no model, softer)."}),
            },
            "optional": {
                "batch_size": ("INT", {"default": 4, "min": 1, "max": 32,
                                       "tooltip": "Frames redrawn per GPU pass. Higher is faster and uses more VRAM."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "info")
    OUTPUT_TOOLTIPS = ("The same frames, held ones redrawn. Same count, so the sound stays in sync.",
                       "What was found and fixed, shot by shot.")
    FUNCTION = "run"
    CATEGORY = "LC_AV/video"
    DESCRIPTION = ("Fixes the H3 turbo stutter (every 4th frame holds still): held frames are redrawn by RIFE so the "
                   "motion steps evenly. Frame count, length and sound stay the same; cuts are never drawn across.")

    def run(self, images, mode, model, batch_size=4):
        n, h, w, c = images.shape
        if mode == "off" or n < 10:
            return (images, "off" if mode == "off" else "too short to judge")
        holds, lines = plan(_motion(images), mode)
        if not holds:
            info = "no stutter fixed. " + " | ".join(lines)
            print(f"[LC_AV] De-stutter: {info}")
            return (images, info)

        # held step t (frames t and t+1 show one pose): new t = RIFE(t-1, t, 2/3), new t+1 = RIFE(t+1, t+2, 1/3)
        jobs = []
        for t in holds:
            jobs += [(t, t - 1, t, 2 / 3), (t + 1, t + 1, t + 2, 1 / 3)]
        out = images[..., :3].clone()
        pbar = comfy.utils.ProgressBar(len(jobs))
        bar = tqdm(total=len(jobs), desc="LC H3 De-stutter", unit="frame")
        if model == CROSSFADE:
            for dst, i, j, t in jobs:
                out[dst] = torch.lerp(images[i, ..., :3].float(), images[j, ..., :3].float(), t).to(out.dtype)
            pbar.update(len(jobs))
            bar.close()
            info = f"{len(holds)} held frames fixed ({len(jobs)} blended, crossfade). " + " | ".join(lines)
            print(f"[LC_AV] De-stutter: {info}")
            return (out, info)
        dev = mm.get_torch_device()
        dtype = torch.float16 if dev.type == "cuda" else torch.float32
        net = _load(model).to(dev, dtype)
        ver = VERSIONS[model]
        sf = 1.0 if max(h, w) <= 2048 else 0.5
        scales = [16 / sf, 8 / sf, 4 / sf, 2 / sf, 1 / sf] if ver == "4.26" else [8 / sf, 4 / sf, 2 / sf, 1 / sf]
        mult = int(scales[0] * 16)
        ph, pw = (mult - h % mult) % mult, (mult - w % mult) % mult

        def pad(x):
            return torch.nn.functional.pad(x, (0, pw, 0, ph), mode="replicate") if ph or pw else x

        net.scale_list = scales
        div, grid = _warp_grid(h + ph, w + pw, dev)
        try:
            with torch.inference_mode():
                for s in range(0, len(jobs), batch_size):
                    mm.throw_exception_if_processing_interrupted()
                    part = jobs[s:s + batch_size]
                    a = pad(torch.stack([images[i, ..., :3] for _, i, _, _ in part]).permute(0, 3, 1, 2).to(dev, dtype))
                    b = pad(torch.stack([images[j, ..., :3] for _, _, j, _ in part]).permute(0, 3, 1, 2).to(dev, dtype))
                    ts = torch.tensor([t for *_, t in part], device=dev, dtype=dtype).view(-1, 1, 1, 1)
                    ts = ts.expand(-1, 1, h + ph, w + pw)
                    a, b = a.clamp(0.0, 1.0), b.clamp(0.0, 1.0)
                    mid = net(a, b, ts, div, grid, net.encode(a), net.encode(b))[:, :, :h, :w]
                    mid = mid.clamp(0, 1).permute(0, 2, 3, 1).to("cpu", out.dtype)
                    for k, (dst, *_) in enumerate(part):
                        out[dst] = mid[k]
                    pbar.update(len(part))
                    bar.update(len(part))
        finally:
            net.to("cpu")
            mm.soft_empty_cache()
        bar.close()
        info = f"{len(holds)} held frames fixed ({len(jobs)} redrawn, {model}). " + " | ".join(lines)
        print(f"[LC_AV] De-stutter: {info}")
        return (out, info)


NODE_CLASS_MAPPINGS = {"LCH3Destutter": LCH3Destutter}
NODE_DISPLAY_NAME_MAPPINGS = {"LCH3Destutter": "LC H3 De-stutter 〰️"}
