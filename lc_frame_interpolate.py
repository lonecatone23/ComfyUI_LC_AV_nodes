"""
LC Frame Interpolate
--------------------
Smooth motion: makes in-between frames with RIFE so a 24 fps clip plays at 48, 60, or any rate you pick (not just 2x).

- Any target fps: each new frame is placed at its real moment in time, so 24 -> 30 or 24 -> 60 stays in sync.
- Scene cuts: a hard cut between two frames is held, not morphed (a morph across a cut is a smeared ghost frame).
- Audio match: wire the clip's audio and the output is exactly as long as the sound, so picture and audio end together.
- Model: RIFE 4.26 by default (the RIFE author's pick for AI video). crossfade needs no model, a quick fallback.

RIFE (Zhewei Huang / hzwer, Practical-RIFE, MIT): the IFNet files are vendored unchanged from HolyWu's vs-rife (MIT),
see vendor/rife/UPSTREAM.txt. Weights (hzwer's RIFE checkpoints) load from models/rife/ or the ckpts/rife/ folder of
ComfyUI-Frame-Interpolation if installed; a missing rife426.pth downloads once (21 MB).
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F
from tqdm import tqdm

import comfy.model_management as mm
import comfy.utils
import folder_paths

VERSIONS = {"rife426.pth": "4.26", "rife417.pth": "4.17", "rife49.pth": "4.7", "rife47.pth": "4.7"}  # 4.9 = 4.7 arch
DEFAULT = "rife426.pth"
CROSSFADE = "crossfade (no model)"
# hzwer's RIFE checkpoints (flownet.pkl), as renamed .pth files on this GitHub release (a file host, not code)
URL = "https://github.com/Fannovel16/ComfyUI-Frame-Interpolation/releases/download/models/"
SMALL_CUT = 0.02  # a same-framing cut changes the picture at least this much (grain and small moves stay under it)
_cache = {}


def _dirs():
    out = [os.path.join(folder_paths.models_dir, "rife")]
    out.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "ComfyUI-Frame-Interpolation", "ckpts", "rife"))
    return out


def _find(name):
    for d in _dirs():
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    return None


def model_choices():
    have = [n for n in VERSIONS if _find(n)]
    return ([DEFAULT] if DEFAULT not in have else []) + have + [CROSSFADE]


def _load(name):
    if name in _cache:
        return _cache[name]
    path = _find(name)
    if path is None:
        path = os.path.join(_dirs()[0], name)
        from .lc_first_download import download

        download(URL + name, path, f"RIFE {name}", "21 MB")
    ver = VERSIONS[name]
    if ver == "4.26":
        from .vendor.rife.IFNet_HDv3_v4_26 import IFNet
    elif ver == "4.17":
        from .vendor.rife.IFNet_HDv3_v4_17 import IFNet
    else:
        from .vendor.rife.IFNet_HDv3_v4_7 import IFNet
    net = IFNet()
    sd = torch.load(path, map_location="cpu", weights_only=True)
    # some checkpoints still carry their training-only parts (the distillation teacher, the time encoder)
    sd = {k.replace("module.", "", 1): v for k, v in sd.items() if not k.startswith(("teacher.", "caltime."))}
    net.load_state_dict(sd)
    net.eval()
    _cache.clear()
    _cache[name] = net
    return net


def _warp_grid(h, w, device):
    """The sampling grid and flow scale vs-rife's warp() takes, for a padded h x w frame (float32, as vs-rife)."""
    div = torch.tensor([(w - 1.0) / 2.0, (h - 1.0) / 2.0], dtype=torch.float, device=device)
    gx = torch.linspace(-1.0, 1.0, w, dtype=torch.float, device=device).view(1, 1, 1, w).expand(-1, -1, h, -1)
    gy = torch.linspace(-1.0, 1.0, h, dtype=torch.float, device=device).view(1, 1, h, 1).expand(-1, -1, -1, w)
    return div, torch.cat([gx, gy], 1)


def _thumb(frame):
    """[H,W,C] -> small grey [1,1,h,w] for cut detection."""
    x = frame[..., :3].float().mean(-1)[None, None]
    return F.interpolate(x, size=(64, 64), mode="area")


def find_cuts(images, scene_cut):
    """Steps i (frame i -> i+1) that are hard cuts. A big change (over scene_cut) is always one. A smaller change is
    one when the motion jumps out from the steps around it: a cut inside the same framing, LC H3 De-stutter's rule."""
    n = images.shape[0]
    if scene_cut <= 0 or n < 2:
        return set()
    th = [_thumb(images[i]) for i in range(n)]
    change = [float((th[i] - th[i + 1]).abs().mean()) for i in range(n - 1)]
    cuts = {i for i, v in enumerate(change) if v > scene_cut}
    try:
        from .lc_h3_destutter import CUT, _around, _motion  # here: that file imports this one

        for i, v in enumerate(change):
            if n > 8 and SMALL_CUT < v <= scene_cut and v > 1.5 * _around(change, i):
                a = max(0, i - 3)  # the motion of this step and the 3 on each side is all the rule needs
                m = _motion(images[a:i + 5])
                if m[i - a] > CUT * max(0.05, _around(m, i - a)):
                    cuts.add(i)
    except ImportError:  # no OpenCV: the big changes only
        pass
    return cuts


def plan(n, src_fps, dst_fps, out_count):
    """For each output frame: (i, t) = between source frame i and i+1, t of the way (0 = exactly frame i)."""
    ratio = src_fps / dst_fps
    out = []
    for k in range(out_count):
        pos = min(k * ratio, n - 1)
        i = min(int(math.floor(pos + 1e-6)), n - 1)
        t = pos - i
        out.append((i, 0.0 if t < 1e-3 or i >= n - 1 else t))
    return out


class LCFrameInterpolate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The clip's frames."}),
                "source_fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001,
                                         "tooltip": "The clip's frame rate now (H3 and most video models: 24)."}),
                "target_fps": ("FLOAT", {"default": 48.0, "min": 1.0, "max": 240.0, "step": 0.001,
                                         "tooltip": "The frame rate you want. Any number: 48 and 60 are smooth, "
                                                    "30 matches phone video."}),
                "model": (model_choices(), {"default": DEFAULT,
                                            "tooltip": "rife426.pth (RIFE 4.26) is the best for AI video and downloads "
                                                       "once (21 MB) if missing. crossfade blends neighbors, no model: "
                                                       "fast but soft on motion."}),
                "scene_cut": ("FLOAT", {"default": 0.12, "min": 0.0, "max": 1.0, "step": 0.01,
                                        "tooltip": "How different two frames must be to count as a cut (held, not "
                                                   "morphed). 0.12 catches hard cuts and leaves fast motion alone. "
                                                   "0 = off."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "The clip's sound. The output is made exactly as long as the audio, "
                                               "so picture and sound end together."}),
                "batch_size": ("INT", {"default": 4, "min": 1, "max": 32,
                                       "tooltip": "New frames made per GPU pass. Higher is faster and uses more VRAM."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "FLOAT", "STRING")
    RETURN_NAMES = ("images", "fps", "info")
    OUTPUT_TOOLTIPS = ("The smooth clip.", "The new frame rate, for the save node.", "What was done.")
    FUNCTION = "run"
    CATEGORY = "LC_AV/video"
    DESCRIPTION = ("Smooth motion with RIFE 4.26: any target fps (not just 2x), scene cuts held instead of morphed, "
                   "and the length matched to the audio so picture and sound end together.")

    def run(self, images, source_fps, target_fps, model, scene_cut, audio=None, batch_size=4):
        n, h, w, c = images.shape
        if n == 0:
            raise ValueError("[LC_AV] Frame Interpolate: the frame batch is empty (0 frames).")
        if audio is not None and (not float(audio.get("sample_rate") or 0) > 0 or audio["waveform"].shape[-1] == 0):
            audio = None  # no sample rate or no samples: time it by the frames (not a divide by zero / 1-frame clip)
        if audio is not None:
            dur = audio["waveform"].shape[-1] / float(audio["sample_rate"])
        else:
            dur = n / float(source_fps)
        out_count = max(1, int(round(dur * target_fps)))
        steps = plan(n, float(source_fps), float(target_fps), out_count)

        cuts = find_cuts(images, scene_cut)

        out = torch.empty((out_count, h, w, 3), dtype=images.dtype)
        jobs = []
        for k, (i, t) in enumerate(steps):
            if t == 0.0:
                out[k] = images[i, ..., :3]
            elif i in cuts:
                out[k] = images[i if t < 0.5 else i + 1, ..., :3]
            else:
                jobs.append((k, i, t))

        # a progress bar like a sampler's: green on the node, a counter in the console
        pbar = comfy.utils.ProgressBar(max(1, len(jobs)))
        bar = tqdm(total=len(jobs), desc="LC Frame Interpolate", unit="frame")

        def step(k):
            pbar.update(k)
            bar.update(k)

        if model == CROSSFADE or not jobs:
            for k, i, t in jobs:
                mm.throw_exception_if_processing_interrupted()
                out[k] = torch.lerp(images[i, ..., :3].float(), images[i + 1, ..., :3].float(), t).to(out.dtype)
                step(1)
        else:
            dev = mm.get_torch_device()
            dtype = torch.float16 if dev.type == "cuda" else torch.float32
            net = _load(model).to(dev, dtype)
            ver = VERSIONS[model]
            sf = 1.0 if max(h, w) <= 2048 else 0.5  # RIFE's own advice: scale 0.5 for 4K
            scales = [16 / sf, 8 / sf, 4 / sf, 2 / sf, 1 / sf] if ver == "4.26" else [8 / sf, 4 / sf, 2 / sf, 1 / sf]
            # RIFE shrinks by the first scale, then twice more: the size must divide by that (2112 x 1216 broke 4.26)
            m = int(scales[0] * 16)
            ph, pw = (m - h % m) % m, (m - w % m) % m
            pad = lambda x: torch.nn.functional.pad(x, (0, pw, 0, ph), mode="replicate") if ph or pw else x  # noqa: E731
            net.scale_list = scales
            div, grid = _warp_grid(h + ph, w + pw, dev)
            try:
                with torch.inference_mode():
                    for s in range(0, len(jobs), batch_size):
                        mm.throw_exception_if_processing_interrupted()
                        part = jobs[s:s + batch_size]
                        a = pad(torch.stack([images[i, ..., :3] for _, i, _ in part]).permute(0, 3, 1, 2).to(dev, dtype))
                        b = pad(torch.stack([images[i + 1, ..., :3] for _, i, _ in part]).permute(0, 3, 1, 2).to(dev, dtype))
                        ts = torch.tensor([t for _, _, t in part], device=dev, dtype=dtype).view(-1, 1, 1, 1)
                        ts = ts.expand(-1, 1, h + ph, w + pw)
                        a, b = a.clamp(0.0, 1.0), b.clamp(0.0, 1.0)
                        mid = net(a, b, ts, div, grid, net.encode(a), net.encode(b))[:, :, :h, :w]
                        mid = mid.clamp(0, 1).permute(0, 2, 3, 1).to("cpu", out.dtype)
                        for j, (k, _, _) in enumerate(part):
                            out[k] = mid[j]
                        step(len(part))
            finally:
                net.to("cpu")
                mm.soft_empty_cache()
        bar.close()

        info = (f"{n} frames at {source_fps:g} fps -> {out_count} frames at {target_fps:g} fps "
                f"({out_count / target_fps:.3f} s{', matched to the audio' if audio is not None else ''}). "
                f"{len(jobs)} new frames ({model}), {len(cuts)} scene cut{'s' if len(cuts) != 1 else ''} held.")
        print(f"[LC_AV] Frame Interpolate: {info}")
        return (out, float(target_fps), info)


NODE_CLASS_MAPPINGS = {"LCFrameInterpolate": LCFrameInterpolate}
NODE_DISPLAY_NAME_MAPPINGS = {"LCFrameInterpolate": "LC Frame Interpolate 🎞️"}
