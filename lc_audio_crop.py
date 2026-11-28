"""
LC Audio Crop
-------------
Trim AUDIO by start_time / end_time strings (MM:SS). After a run the node shows the whole incoming audio as a
waveform with start / end handles and a preview of the cut (web/lc_audio_crop.js); moving a handle reruns only
this node, everything above it comes from the cache.
"""

import numpy as np

from .lc_av_media import audio_parts, make_audio, preview_ui

PEAKS = 400  # waveform columns sent to the node


def _peaks(wave, n=PEAKS):
    """Loudest absolute sample per column (all channels), 0-1, for the node's waveform."""
    mono = np.abs(np.asarray(wave, dtype=np.float32)).max(axis=0)
    if mono.size == 0:
        return []
    cols = np.array_split(mono, min(n, mono.size))
    p = np.array([c.max() for c in cols], dtype=np.float32)
    top = float(p.max()) or 1.0
    return [round(float(v) / top, 3) for v in p]


def _parse_timestamp(text) -> float:
    """'0:00', '1:00', '1:02:03', or a plain number of seconds."""
    s = str(text or "").strip()
    if not s:
        return 0.0
    if ":" not in s:
        try:
            return max(0.0, float(s))
        except ValueError:
            return 0.0
    parts = s.split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return 0.0
    if len(nums) == 2:
        return nums[0] * 60.0 + nums[1]
    if len(nums) == 3:
        return nums[0] * 3600.0 + nums[1] * 60.0 + nums[2]
    return 0.0


class LCAudioCrop:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "start_time": (
                    "STRING",
                    {
                        "default": "0:00",
                        "tooltip": "MM:SS (or H:MM:SS). Start of the kept region.",
                    },
                ),
                "end_time": (
                    "STRING",
                    {
                        "default": "1:00",
                        "tooltip": "MM:SS (or H:MM:SS). End of the kept region.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "crop"
    CATEGORY = "LC AV/audio"
    DESCRIPTION = ("Crop AUDIO from start_time to end_time (MM:SS). Run once and the whole incoming audio shows as a "
                   "waveform: drag the handles to the part you want, preview / pause plays just that part, run again to "
                   "keep it (only this node reruns).")

    def crop(self, audio, start_time="0:00", end_time="1:00"):
        wave, sr = audio_parts(audio)
        if wave is None or sr <= 0:
            return (audio,)
        if wave.ndim == 1:
            wave = wave[None, :]
        n = wave.shape[-1]
        a = max(0, int(_parse_timestamp(start_time) * sr))
        b = int(_parse_timestamp(end_time) * sr)
        if b <= 0:
            b = n
        b = min(n, b)
        if b < a:
            a, b = b, a
        out = make_audio(wave[:, a:b], sr)
        # the whole incoming audio, for the node's waveform and preview (a temp file, gone with the temp folder)
        ui = preview_ui(audio, prefix="lc_crop_full")
        if not ui:
            return (out,)
        return {"ui": {"lc_full": ui["audio"], "lc_full_dur": [n / sr], "lc_peaks": [_peaks(wave)]}, "result": (out,)}


NODE_CLASS_MAPPINGS = {
    "LCAudioCrop": LCAudioCrop,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LCAudioCrop": "LC Audio Crop ✂️",
}
