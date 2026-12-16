"""
LC H3 Clip Window
-----------------
Cuts a window out of a loaded clip for H3: start + seconds, converted to 24 fps (H3's rate) and snapped to H3's
17k+5 frame grid. A window that runs past the end of the clip holds the last frame. The sound is cut to the same
window (silence where the clip runs out), so it stays in sync with the frames. Feeds Reference to Video as
<Video 1> (and its audio), and its length output sets the generation length.
"""

from __future__ import annotations

import numpy as np
import torch

from .lc_av_media import audio_parts, make_audio

FPS = 24
MIN_SEC = 2.0   # Reference to Video's trained range for a reference clip is 2-15 s
MAX_SEC = 15.0


def _grid(frames: int) -> int:
    """Nearest length on H3's 17k+5 grid."""
    return 17 * max(0, int(round((frames - 5) / 17))) + 5


class LCH3ClipWindow:
    DEPRECATED = True  # LC Load Video's trim bar + h3_ready do this: hidden from search, saved workflows still load and run

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The clip's frames (LC Load Video's images)."}),
                "start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.1,
                                            "tooltip": "Where the window starts in the clip."}),
                "seconds": ("FLOAT", {"default": 5.0, "min": MIN_SEC, "max": MAX_SEC, "step": 0.5,
                                      "tooltip": "How long the window is. Snapped to H3's frame grid (5.0 = 124 frames). "
                                                 "10 s or less keeps the most detail; past that quality drops."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "The clip's sound (LC Load Video's audio). Cut to the same window."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001, "forceInput": True,
                                  "tooltip": "The clip's frame rate (LC Load Video's fps). Not wired = 24."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "INT", "FLOAT", "STRING")
    RETURN_NAMES = ("images", "audio", "length", "seconds", "info")
    OUTPUT_TOOLTIPS = (
        "The window at 24 fps, exactly `length` frames.",
        "The window's sound, the same length as the frames.",
        "Frame count on H3's grid. Wire it into the generation length.",
        "The window's real length in seconds (length / 24).",
        "What was cut.",
    )
    FUNCTION = "cut"
    CATEGORY = "LC AV/H3"
    DESCRIPTION = ("Cuts start + seconds out of a clip, at 24 fps on H3's frame grid, with the sound cut to match. "
                   "Runs past the end hold the last frame.")

    def cut(self, images, start_seconds=0.0, seconds=5.0, audio=None, fps=None):
        src_fps = float(fps) if fps else float(FPS)
        n_src = int(images.shape[0])
        if n_src == 0:
            raise ValueError("[LC H3 Clip Window] The clip has no frames.")
        clip_sec = n_src / src_fps
        start = min(max(0.0, float(start_seconds)), max(0.0, clip_sec - 1.0 / src_fps))
        length = _grid(int(round(float(seconds) * FPS)))
        # nearest source frame for every output frame (no blending: a blend smears motion)
        t = start + torch.arange(length, dtype=torch.float64) / FPS
        idx = torch.clamp(torch.round(t * src_fps).long(), 0, n_src - 1)
        out = images[idx]
        held = int((t * src_fps > n_src - 1).sum())

        out_audio = None
        wave, sr = audio_parts(audio)
        if wave is not None and sr > 0:
            a = int(round(start * sr))
            n = int(round(length / FPS * sr))
            seg = np.zeros((wave.shape[0], n), dtype=np.float32)
            part = wave[:, a:a + n]
            seg[:, :part.shape[-1]] = part
            out_audio = make_audio(seg, sr)
        else:
            out_audio = make_audio(np.zeros((1, int(round(length / FPS * 44100))), dtype=np.float32), 44100)

        info = (f"{start:.2f}-{start + length / FPS:.2f} s of a {clip_sec:.2f} s clip | {length} frames at 24 fps"
                + (f" (converted from {src_fps:g} fps)" if abs(src_fps - FPS) > 0.01 else "")
                + (f" | last {held} frames held (window runs past the end)" if held else ""))
        return (out, out_audio, length, length / FPS, info)


NODE_CLASS_MAPPINGS = {"LCH3ClipWindow": LCH3ClipWindow}
NODE_DISPLAY_NAME_MAPPINGS = {"LCH3ClipWindow": "LC H3 Clip Window ✂️ (deprecated)"}
