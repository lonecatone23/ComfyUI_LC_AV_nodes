"""
LC H3 Extend / LC H3 Extend Join
--------------------------------
The Showrunner's keep-rolling join for any workflow: extend any clip (H3 or not) with MiniMax H3.

- Extend: the clip's last frames and sound go in pinned at the start of a new H3 clip (the same guide a CONTINUE
  segment gets), with the carry-on line, H3's trained prompt layout, the color match and, when the opening shows no
  face, a face + voice memory cut from the clip itself. Wire positive + latent into your own sampler.
- Extend Join: the sampled clip, decoded, joined onto the original with the Assemble crossfade and brightness smoothing.
  Its images + audio can go straight into another Extend.

Everything runs at 24 fps (H3's rate). The helpers are LC H3 Segment's own, imported, not copied.
"""

from __future__ import annotations

import re

import numpy as np
import torch

import comfy.audio
import node_helpers
from comfy_extras.nodes_minimax_h3 import _empty_av_latent, _encode_ref_audio, _resize

from .lc_av_media import audio_parts
from .lc_h3_segment import (FPS, JOIN_SMOOTH_AFTER, JOIN_SMOOTH_BEFORE, NL, TIME_PER_SECOND, _CAM_MOVE, _NO_MOVE,
                            _SPOKEN, _best_face_frame, _color_match, _frontal_faces, _gray, _h3_sections, _head_crop,
                            _line_edges, _lock_line, _silent, _smooth_light, _tail_from_latent)

EXTEND_TYPE = "LC_H3_EXTEND"
OVERLAPS = {"22 frames (0.9 s)": 22, "39 frames (1.6 s)": 39, "56 frames (2.3 s)": 56}
MEMORY_GAP = 5.0  # seconds of empty time between the memory and the clip (the Segment default, tested)
MAX_SIDE = 2048


def _to_24(images: torch.Tensor, fps: float) -> torch.Tensor:
    """Frames at another rate -> 24 fps by picking the nearest frame (no blending: a blend smears the guide)."""
    if not fps or abs(fps - FPS) < 0.01:
        return images
    n = images.shape[0]
    count = max(1, int(round(n * FPS / fps)))
    idx = torch.clamp(torch.round(torch.arange(count, dtype=torch.float64) * fps / FPS).long(), 0, n - 1)
    return images[idx]


def _canvas(h: int, w: int, max_side: int):
    """The source size on H3's 32 grid, the long side capped."""
    scale = min(1.0, max_side / max(h, w)) if max_side else 1.0
    return max(256, int(round(w * scale / 32)) * 32), max(256, int(round(h * scale / 32)) * 32)


def _u8(images: torch.Tensor) -> np.ndarray:
    return (images[..., :3].clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()


def _wave(audio):
    """AUDIO -> (float32 [C, T], sr), or (None, 0)."""
    wave, sr = audio_parts(audio)
    if wave is None or not sr:
        return None, 0
    return np.asarray(wave, dtype=np.float32), int(sr)


def _resample(wave: np.ndarray, sr: int, to: int) -> np.ndarray:
    if sr == to:
        return wave
    return comfy.audio.resample(torch.from_numpy(wave)[None], sr, to)[0].numpy()


def _fit(wave: np.ndarray, length: int) -> np.ndarray:
    """Cut or pad (silence) to exactly `length` samples."""
    if wave.shape[1] >= length:
        return wave[:, :length]
    return np.pad(wave, ((0, 0), (0, length - wave.shape[1])))


class LCH3Extend:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The clip to extend, from any model or a real video (LC Load Video, VAE Decode, or an LC H3 Extend Join)."}),
                "clip": ("CLIP", {"tooltip": "MiniMax H3 text encoder."}),
                "vae": ("VAE", {"tooltip": "MiniMax H3 video VAE."}),
                "audio_vae": ("VAE", {"tooltip": "MiniMax H3 audio VAE."}),
                "prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "What happens next, written like a Showrunner shot: who does what, \"At 1.5 seconds, she says \"...\"\", a Camera: line, a Sound: line. Leave out what is already in the clip: it carries on from its last frames."}),
                "seconds": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 20.0, "step": 0.5, "tooltip": "How much new video, after the carried opening. 5 to 10 s holds best."}),
                "seed": ("INT", {"default": 8675309, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True, "tooltip": "Passed through to your sampler. Change it for another take."}),
                "overlap": (list(OVERLAPS), {"default": "39 frames (1.6 s)", "tooltip": "How much of the clip's ending H3 sees and carries on from. 39 frames is the Showrunner default. Longer = smoother motion, shorter = more room for something new."}),
                "carry_on_line": ("BOOLEAN", {"default": True, "tooltip": "Adds a line telling H3 the opening is the previous moment carrying straight on. Keep it on."}),
                "color_match": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Pulls the carried frames' color toward the start of the clip. Use 0.2 to 0.4 when a chain of extensions starts drifting in color."}),
                "memory": (["auto", "always", "off"], {"default": "auto", "tooltip": "A short face clip (and voice) cut from the source, so the person stays the same. auto: only when the clip's ending shows no clear face (they turned away), because on a plain carry-on it pulls the opening away from the carried frames. always: every time."}),
                "max_resolution": ("INT", {"default": 1344, "min": 512, "max": MAX_SIDE, "step": 32, "tooltip": "Highest resolution the new part renders at (long side). Smaller clips render at their own size. Join scales it back to the clip's size."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "The clip's sound. Without it H3 makes the sound from scratch."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.001, "forceInput": True, "tooltip": "The clip's frame rate (LC Load Video's fps). Not wired = 24. Other rates are converted to 24, H3's rate."}),
                "latent": ("LATENT", {"tooltip": "Optional: the sampled H3 latent the clip was decoded from. The ending is then cut straight from the latent (the cleanest join) instead of re-encoding the frames."}),
                "line": ("AUDIO", {"tooltip": "Optional: a recorded line (Voice Studio, LC Save Audio) locked into the sound at speech_start. Quote the same words in the prompt."}),
                "speech_start": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 20.0, "step": 0.05, "tooltip": "Seconds after the carried opening where the recorded line starts."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "LATENT", "INT", EXTEND_TYPE, "STRING", "STRING")
    RETURN_NAMES = ("positive", "latent", "seed", "extend", "info", "prompt")
    OUTPUT_TOOLTIPS = ("For your sampler.", "The empty H3 AV latent, with the recorded line locked in when one is wired.", "The seed, for your sampler.",
                       "For LC H3 Extend Join.", "What went in.", "The prompt H3 gets.")
    FUNCTION = "build"
    CATEGORY = "LC AV/H3 Long Video"
    DESCRIPTION = ("Extends any clip with MiniMax H3: its ending is pinned at the start of a new clip so the motion and sound carry "
                   "straight on (the Showrunner's keep-rolling join). Wire positive + latent into your sampler, then LC H3 Extend Join.")

    def build(self, images, clip, vae, audio_vae, prompt, seconds, seed, overlap, carry_on_line, color_match, memory, max_resolution,
              audio=None, fps=None, latent=None, line=None, speech_start=0.6):
        src_fps = float(fps) if fps else float(FPS)
        frames = _to_24(images, src_fps)
        n_src = frames.shape[0]
        ovl = OVERLAPS[overlap]
        if n_src < ovl:
            raise ValueError(f"[LC H3 Extend] The clip has {n_src} frames at 24 fps; the overlap needs {ovl}. Use a shorter overlap.")
        sh, sw = frames.shape[1], frames.shape[2]
        width, height = _canvas(sh, sw, max_resolution)
        want = ovl + seconds * FPS  # H3 lengths sit on a 17k + 5 grid: the nearest one, so 5 s stays about 5 s
        k = max(int(round((want - 5) / 17)), -(-(ovl + FPS - 5) // 17))  # at least 1 s of new video
        lat, frame_count = _empty_av_latent(width, height, 17 * k + 5)
        notes = []
        wave, sr = _wave(audio)

        # the clip's ending: from its own latent when that matches, else the frames (and sound) VAE encoded
        kf = None
        if latent is not None and src_fps == FPS and isinstance(latent, dict) and getattr(latent.get("samples"), "is_nested", False):
            v, a = latent["samples"].unbind()[:2]
            kf = _tail_from_latent(v, a, ovl, width, height, n_src)
            notes.append("ending cut from the latent" if kf else "latent didn't match the clip (size or length), ending re-encoded")
        if kf is None:
            tail = _resize(frames[-ovl:], width, height, "center")
            if color_match > 0:
                tail = _color_match(tail, _resize(frames[:ovl], width, height, "center"), color_match)
            kf = {"resolved_frame_index": 0, "latent": vae.encode(tail)}
            if wave is not None:
                spf = sr / FPS
                piece = _fit(wave[:, int(round((n_src - ovl) * spf)):], int(round(ovl * spf)))
                a_lat, _ = _encode_ref_audio(audio_vae, {"waveform": torch.from_numpy(piece)[None], "sample_rate": sr})
                kf["audio_latent"] = a_lat
        elif color_match > 0:
            notes.append("color_match skipped (it needs the re-encoded ending)")

        # the prompt: Segment's CONTINUE wording, H3's trained layout
        action = prompt.strip()
        cam = re.search(r"^Camera:\s*(.*)$", action, re.M)
        cam_moves = bool(cam and _CAM_MOVE.search(_NO_MOVE.sub("", cam.group(1))))
        if carry_on_line:
            keep = "the same pose and position; then the camera moves as described below" if cam_moves else "the same pose, position and camera"
            action = (f"From 0.00 to {ovl / FPS:.2f} seconds, the shot carries straight on from the previous moment with {keep}." + NL) + action
        spoken = bool(_SPOKEN.search(action))
        if not spoken:
            action = _silent(action)

        # memory: the clearest face in the clip (head clip for one person, the frame for two), with its sound when someone speaks
        mem_clip, people = None, 1
        if memory != "off":
            u8 = _u8(frames)
            if memory == "always" or not any(_frontal_faces(u8[k]) for k in range(n_src - ovl, n_src, 4)):
                bi = _best_face_frame(u8)
                if bi is not None:
                    people = len(_frontal_faces(u8[bi]))
                    c0 = min(max(0, bi - 11), max(0, n_src - 22))
                    piece = u8[c0:c0 + 22]
                    if people == 1:
                        head = _head_crop(piece)
                        clip_frames = torch.from_numpy(head.astype(np.float32) / 255.0) if head is not None else None
                    elif people == 2:
                        clip_frames = _resize(frames[c0:c0 + 22], width, height, "center")
                    else:
                        clip_frames = None
                        notes.append(f"memory skipped: {people} faces in the clip")
                    if clip_frames is not None:
                        k = clip_frames.shape[0]
                        while k > 5 and k % 17 != 5:
                            k -= 1
                        mem_audio = None
                        if wave is not None and spoken:
                            spf = sr / FPS
                            mem_audio = {"waveform": torch.from_numpy(wave[:, int(c0 * spf):int((c0 + k) * spf)].copy())[None], "sample_rate": sr}
                        mem_clip = (clip_frames[:k], mem_audio)
                        notes.append(f"memory: frame {bi} of the clip" + (" with its sound" if mem_audio is not None else ""))
                else:
                    notes.append("memory: no clear face in the clip")

        ref_kind = ("video_audio" if mem_clip[1] is not None else "video") if mem_clip is not None else None
        text = _h3_sections("", action, ref_kind, people)
        text = _line_edges(text, frame_count / FPS, {"shots": []}, 1)
        if mem_clip is not None:  # the memory lines are written for cuts: here the place carries on
            text = re.sub(r"the place, the poses? and the framing are new",
                          "the place carries straight on from the opening frames; the pose and the framing follow the text", text)
        if line is not None:
            text = re.sub(r"<d>\[English\]\s*(.*?)\s*</d>", lambda m: f'"{m.group(1)}"', text, count=1)
            lat = _lock_line(lat, audio_vae, line, ovl / FPS + float(speech_start))
            notes.append(f"line locked at {ovl / FPS + float(speech_start):.2f} s")

        ref_items, refs_out = [], []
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
                             "lc_time_gap": MEMORY_GAP * TIME_PER_SECOND})
        tokens = clip.tokenize(text, minimax_ref_items=ref_items) if ref_items else clip.tokenize(text)
        cond = clip.encode_from_tokens_scheduled(tokens)
        cond = node_helpers.conditioning_set_values(cond, {"minimax_keyframes": [kf]})
        if refs_out:
            cond = node_helpers.conditioning_set_values(cond, {"minimax_refs": refs_out})

        ext = {"n24": n_src, "audio": (wave, sr), "overlap": ovl, "frames": frame_count, "width": width, "height": height,
               "src_size": (sw, sh), "fps_in": src_fps, "raw": images}
        info = (f"Extend: {n_src} frames ({n_src / FPS:.1f} s) + {(frame_count - ovl) / FPS:.1f} s new | {width}x{height} | "
                f"carries the last {ovl} frames | seed {seed}" + (f" | converted from {src_fps:g} fps" if src_fps != FPS else "")
                + ("".join(" | " + x for x in notes)))
        return {"ui": {"text": [info]}, "result": (cond, lat, int(seed), ext, info, text)}


def _rate_pick(n_in: int, nf: float, rate: float) -> list:
    """Frame index in a clip at nf fps for each frame at `rate` (nearest frame, no blending)."""
    if abs(nf - rate) <= 0.01:
        return list(range(n_in))
    n_out = max(1, int(round(n_in * rate / nf)))
    return [min(n_in - 1, int(round(k * nf / rate))) for k in range(n_out)]


class _StreamNew:
    """The new part from LC Relay VSR Upscale's relay output, one frame at a time at the original's rate and size, so
    the upscaled clip never sits in RAM. iter() starts a fresh decode each time."""

    def __init__(self, relay: dict, idx: list, size: tuple, batch: int = 8):
        self.relay, self.idx, self.size, self.batch = relay, idx, size, batch

    def _fit(self, f) -> torch.Tensor:
        x = (torch.from_numpy(np.ascontiguousarray(f)) if isinstance(f, np.ndarray) else f)[None].float() / 255.0
        if (x.shape[2], x.shape[1]) != self.size:
            x = _resize(x, self.size[0], self.size[1], "center")
        return x[0]

    def iter(self):
        n, k, j, last = len(self.idx), 0, -1, None
        for chunk in self.relay["frames"](self.batch):
            for f in chunk:
                j += 1
                if k < n and self.idx[k] == j:
                    last = self._fit(f)
                    while k < n and self.idx[k] == j:
                        yield last
                        k += 1
            if k >= n:
                return
        while k < n and last is not None:  # the stream ran short: hold the last frame
            yield last
            k += 1


class LCH3ExtendJoin:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "extend": (EXTEND_TYPE, {"tooltip": "From LC H3 Extend."}),
                "images": ("IMAGE", {"tooltip": "The new clip, decoded (VAE Decode after your sampler), or the new clip after your own interpolation / color match / upscale (wire its fps too)."}),
                "blend_frames": ("INT", {"default": 8, "min": 0, "max": 22, "tooltip": "Frames crossfaded where the old ending and the new opening show the same moment. 8 is the Showrunner default (counted at 24 fps)."}),
                "color_fix": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "H3 drifts into its own look (more contrast, warmer skin) after the carried opening. The difference to your clip is measured just after the seam and taken out of the whole new part, so it keeps your clip's grade. 1 = full fix, 0 = off. Matters most on clips that were upscaled or graded."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "The new clip's sound (the audio decode of the same latent)."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.001, "forceInput": True,
                                  "tooltip": "For a finished clip (already interpolated / upscaled): finish the new clip the same way, wire it into images and its frame rate here. The original is then kept exactly as loaded (its frames and size) and the new part is joined on at the original's frame rate. If the frame count disagrees (a bypassed interpolation passes its target rate), the count wins. Not wired = everything at 24 fps."}),
                "relay": ("LC_RELAY", {"tooltip": "With fps wired: LC Relay VSR Upscale's relay output. The upscaled new part is joined a few frames at a time and handed on through the relay output to LC Save Video, so it never sits in RAM. Wire images from before Relay: it is used when Relay is bypassed."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "IMAGE", "AUDIO", "FLOAT", "STRING", "LC_RELAY")
    RETURN_NAMES = ("images", "audio", "new_images", "new_audio", "fps", "info", "relay")
    OUTPUT_TOOLTIPS = ("The whole clip: the original and the extension joined, at the original's size (24 fps, or the original's frame rate when fps is wired). Wire it into a save node, or into another LC H3 Extend to keep going. Empty when relay is used (the clip goes out through relay).",
                       "The whole clip's sound.", "Only the new part (after the carried opening). Empty when relay is used.", "Only the new part's sound.",
                       "The output frame rate, for your save node.", "How smooth the join is.",
                       "With relay wired in: the joined clip for LC Save Video's relay input, saved a few frames at a time.")
    FUNCTION = "join"
    CATEGORY = "LC AV/H3 Long Video"
    DESCRIPTION = "Joins an LC H3 Extend clip onto the original with the Showrunner's crossfade and a color fix at the seam."

    def join(self, extend, images, blend_frames, color_fix=1.0, audio=None, fps=None, relay=None):
        ovl24 = int(extend["overlap"])
        sw, sh = extend["src_size"]
        notes = []
        finished = fps is not None and extend.get("raw") is not None
        stream = relay if finished and isinstance(relay, dict) and callable(relay.get("frames")) else None
        if finished:
            # keep the original as loaded: join at its own rate, the new part brought to that rate and size
            rate = float(extend["fps_in"])
            src = extend["raw"][..., :3]
            n_raw, n24 = src.shape[0], int(extend["n24"])
            i0 = min(n_raw - 1, max(0, int(round((n24 - ovl24) / FPS * rate))))  # where the carried opening starts
            ovl = n_raw - i0
            nf = float(fps)
            n_in = int(stream["count"]) if stream is not None else images.shape[0]
            # the frames tell their own rate: H3 made extend["frames"] at 24 fps. A bypassed Interpolate passes its
            # target_fps out as fps (bypass matches FLOAT to FLOAT) while the frames are still 24 fps: trust the count.
            n24f = int(extend.get("frames") or 0)
            if n24f > 0:
                counted = n_in / n24f * FPS
                if abs(counted - nf) > 0.15 * nf:
                    notes.append(f"fps input says {nf:g}, the frames say {counted:.3g}: used the frame count")
                    nf = FPS if abs(counted - FPS) < 0.05 * FPS else counted
            idx = _rate_pick(n_in, nf, rate)
            if abs(nf - rate) > 0.01:
                notes.append(f"new part {nf:g} fps -> {rate:g}" + (" (frames repeat: interpolate it to the original's rate)" if nf < rate - 0.01 else ""))
            in_w = int(stream["size"][0]) if stream is not None else images.shape[2]
            if in_w < 0.9 * sw:
                notes.append(f"new part {in_w} wide stretched to {sw}x{sh}: upscale it for matching sharpness")
        else:
            rate = float(FPS)
            src = _to_24(extend["raw"], float(extend["fps_in"]))  # made here, not held by Extend: one less clip copy in RAM
            ovl = ovl24
            idx = None
        r = rate / FPS  # frame counts below are tuned at 24 fps
        n_new = len(idx) if idx is not None else images.shape[0]
        if n_new <= ovl:
            raise ValueError(f"[LC H3 Extend Join] The new clip has {n_new} frames, no more than the {ovl} carried ones.")
        m_max = int(round(JOIN_SMOOTH_AFTER * r))
        ctx = int(round(11 * r))
        owned = False  # True once `new` is our own copy, safe to change in place
        rest_iter = []
        if stream is not None:
            # only the opening is pulled now (crossfade, color fix, join check); the rest streams on into the save
            need = min(n_new, ovl + max(int(round(rate)), m_max + ctx + 4))
            sn = _StreamNew(stream, idx, (sw, sh))
            it = sn.iter()
            new, owned = torch.stack([next(it) for _ in range(need)]), True
            rest_iter.append(it)
            notes.append("streamed to the save through relay")
        else:
            new = images[..., :3]
            if idx is not None and idx != list(range(new.shape[0])):
                new = new[torch.tensor(idx)]
            if (new.shape[2], new.shape[1]) != (sw, sh):
                new, owned = _resize(new, sw, sh, "center").float(), True
        fix = None
        if color_fix > 0:
            # H3 drifts into its own look (more contrast, warmer skin) once it runs free after the carried opening.
            # Per channel mean / contrast of the clip's ending vs the first free second: the whole difference is taken
            # out of the whole new part, so the extension keeps your clip's grade.
            # Limited, so a real change (a cut, a light switched on) isn't flattened.
            a = src[-ovl:, ::4, ::4, :3].float()
            b = new[ovl:min(new.shape[0], ovl + int(round(rate))), ::4, ::4].float()
            am, asd = a.mean(dim=(0, 1, 2)), a.std(dim=(0, 1, 2)) + 1e-4
            bm, bsd = b.mean(dim=(0, 1, 2)), b.std(dim=(0, 1, 2)) + 1e-4
            gain = torch.clamp(asd / bsd, 0.75, 1.33)
            shift = torch.clamp(am - bm * gain, -0.1, 0.1)
            # held for the whole new part: easing it off brought H3's brighter faces back in (dinner test)
            cf = float(color_fix)
            fix = (1 + (gain.view(1, 1, 1, 3) - 1) * cf, shift.view(1, 1, 1, 3) * cf)
            if not owned:
                new, owned = new.float().clone(), True
            new.mul_(fix[0]).add_(fix[1]).clamp_(0, 1)  # in place: no second full-size copy
            notes.append(f"color fix at the seam: mean {', '.join(f'{x * 255:+.1f}' for x in (am - bm))}, "
                         f"contrast x{', '.join(f'{x:.2f}' for x in gain)} (R, G, B)")
        n_old = src.shape[0]
        n_out = n_old + n_new - ovl

        # the Assemble join: hold back the old clip's last frames, crossfade them with the new opening's same moments,
        # and smooth the brightness from a few frames before the blend into the first new frames.
        nb = min(int(round(int(blend_frames) * r)), ovl, n_old)
        pre = min(int(round(JOIN_SMOOTH_BEFORE * r)), n_old - nb)
        keep = n_old - nb - pre if nb else n_old
        win = np.zeros((0, sh, sw, 3), np.uint8)
        m = 0
        if nb:
            held = _u8(src[keep:]).astype(np.float32)
            t = (np.arange(1, nb + 1, dtype=np.float32) / (nb + 1))[:, None, None, None]
            blend = held[pre:] * (1 - t) + _u8(new[ovl - nb:ovl]).astype(np.float32) * t
            m = max(0, min(m_max, n_new - ovl - nb))
            win = _smooth_light(np.concatenate([held[:pre], blend, _u8(new[ovl:ovl + m]).astype(np.float32)]),
                                size=int(round(9 * r)) | 1)
        start = ovl + m  # first new frame after the window

        def frame_u8(k):  # frame k of the joined clip, 8 bit
            if k < keep:
                return _u8(src[k:k + 1])[0]
            if k < keep + len(win):
                return win[k - keep]
            return _u8(new[start + k - keep - len(win)][None])[0]

        out = new_only = out_relay = None
        if stream is None:
            # written straight into one output tensor: no whole-clip 8 bit copies (RAM on long, finished clips)
            out = torch.empty((n_out, sh, sw, 3), dtype=torch.float32)
            out[:keep] = src[:keep, ..., :3]
            if len(win):
                out[keep:keep + len(win)] = torch.from_numpy(win).float() / 255.0
            out[keep + len(win):] = new[start:]
            new_only = new[ovl:]
        else:
            head = new
            need = head.shape[0]

            def frames(batch=8):
                for a in range(0, keep, batch):
                    yield _u8(src[a:min(keep, a + batch)])
                for a in range(0, len(win), batch):
                    yield win[a:a + batch]
                for a in range(start, need, batch):
                    yield _u8(head[a:min(need, a + batch)])
                if rest_iter:
                    rest = rest_iter.pop()  # the decode already started for the opening
                else:  # called again: decode again from the top, past the opening
                    rest = sn.iter()
                    for _ in range(need):
                        next(rest, None)
                pending = []
                for f in rest:
                    pending.append(f)
                    if len(pending) >= batch:
                        x = torch.stack(pending)
                        pending = []
                        if fix is not None:
                            x.mul_(fix[0]).add_(fix[1]).clamp_(0, 1)
                        yield _u8(x)
                if pending:
                    x = torch.stack(pending)
                    if fix is not None:
                        x.mul_(fix[0]).add_(fix[1]).clamp_(0, 1)
                    yield _u8(x)

            out_relay = {"frames": frames, "count": n_out, "size": (sw, sh)}
        seam = n_old - nb  # first frame of the crossfade

        # sound: an equal-power crossfade over the same frames
        (ow, osr), (nw, nsr) = extend["audio"], _wave(audio)
        out_audio = new_audio = None
        sr = nsr or osr
        if sr:
            spf = sr / rate
            old_a = _fit(_resample(ow, osr, sr), int(round(n_old * spf))) if ow is not None else np.zeros((1, int(round(n_old * spf))), np.float32)
            new_a = _fit(_resample(nw, nsr, sr), int(round(n_new * spf))) if nw is not None else np.zeros((old_a.shape[0], int(round(n_new * spf))), np.float32)
            ch = max(old_a.shape[0], new_a.shape[0])
            old_a, new_a = (np.repeat(x, ch, 0) if x.shape[0] < ch else x for x in (old_a, new_a))
            a0, a_ovl = int(round((n_old - nb) * spf)), int(round(ovl * spf))
            fade_new = new_a[:, int(round((ovl - nb) * spf)):a_ovl]
            fade_old = old_a[:, a0:]
            ln = min(fade_new.shape[1], fade_old.shape[1])
            ta = np.linspace(0, 1, ln, dtype=np.float32)
            cross = fade_old[:, :ln] * np.cos(ta * np.pi / 2) + fade_new[:, :ln] * np.sin(ta * np.pi / 2)
            whole = np.concatenate([old_a[:, :a0], cross, new_a[:, a_ovl:]], axis=1)
            out_audio = {"waveform": torch.from_numpy(np.ascontiguousarray(whole))[None], "sample_rate": sr}
            new_audio = {"waveform": torch.from_numpy(np.ascontiguousarray(new_a[:, a_ovl:]))[None], "sample_rate": sr}

        # join check: the biggest frame-to-frame step across the crossfade vs the normal motion either side
        lo, hi = max(1, seam - pre), min(n_out - 1, seam + nb + 2)
        g = [_gray(frame_u8(k)) for k in range(max(0, lo - ctx), min(n_out, hi + ctx))]
        steps = [float(np.abs(g[k + 1] - g[k]).mean()) for k in range(len(g) - 1)]
        cut = lo - max(0, lo - ctx)
        inside, before, after = steps[cut:cut + (hi - lo)], steps[:cut], steps[cut + (hi - lo):]
        # against the busier side: a still clip that starts moving in the new part is motion, not a jump
        norm = max(float(np.median(before)) if before else 0.0, float(np.median(after)) if after else 0.0, 0.5)
        ratio = max(inside) / norm if inside else 0.0
        verdict = "smooth" if ratio < 2.0 else "a small jump, check it" if ratio < 3.5 else "a visible jump: try another seed"
        if not finished and abs(extend["fps_in"] - FPS) > 0.01:
            notes.insert(0, f"the original was {extend['fps_in']:g} fps, now 24")
        if finished:
            notes.insert(0, "original kept as loaded")
        info = (f"Joined: {n_old / rate:.1f} s + {(n_new - ovl) / rate:.1f} s new = {n_out / rate:.1f} s at {sw}x{sh}, {rate:g} fps | "
                f"join {ratio:.1f}x the motion around it ({verdict})" + "".join(" | " + x for x in notes))
        print(f"[LC H3 Extend] {info}")
        return {"ui": {"text": [info]}, "result": (out, out_audio, new_only, new_audio, float(rate), info, out_relay)}


NODE_CLASS_MAPPINGS = {"LCH3Extend": LCH3Extend, "LCH3ExtendJoin": LCH3ExtendJoin}
NODE_DISPLAY_NAME_MAPPINGS = {"LCH3Extend": "LC H3 Extend 🔗 (BETA)", "LCH3ExtendJoin": "LC H3 Extend Join 🔗 (BETA)"}
