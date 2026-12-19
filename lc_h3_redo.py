"""LC H3 Redo / LC H3 Redo Join (2026-12-01): remake one range of a finished movie with MiniMax H3.

- Redo: a window is cut around the range (hold_frames of real footage each side, then out to H3's 17k+5 length grid),
  VAE encoded with its sound, and masked so only the range is sampled. Everything else in the window is held, and
  the redo mode picks what changes: picture + sound, picture only, sound only (picture held exactly) or voice swap
  (nothing renders: positive / latent go out as ExecutionBlockers, Join swaps the voice, 2026-12-18). Wire positive + latent into your own sampler (denoise 1.0: under that the range comes
  back nearly unchanged, bench 2026-11-17).
- Redo Join: the decoded window goes back into the movie at the movie's own size and frame rate. The held frames each
  side are cross-dissolved original -> take -> original (a re-decode has its own grain and ~1 level of brightness, so
  a hard switch reads as a jump: stitch rule confirmed 2026-11-17). The rest of the movie is the loaded frames as is.

- Movie cuts (2026-12-19): a cut just outside the range (inside the held frames) stays a clean cut. The remade part runs
  up to it and Join switches there instead of dissolving two shots into each other. A cut inside the range is remade.

- Her own voice (2026-12-19): H3 only hears ~0.5 s of the movie each side, so a new line came back in another voice every
  take. The speaker's other lines in the movie now ride along as a voice reference (<Audio 1>); bench redo_voice_1219.
- Pauses (2026-12-19): a range edge inside a word chopped it ("Sixty", bench redo_blind_1219). When the sound is remade,
  each edge moves to the nearest pause in the speech (up to 0.6 s).

Lessons from the benches: give a big change ~4 s of room, and room for the whole action plus its exit; put a quoted
line in the prompt when someone talks in the range, else lips stop.
"""
from __future__ import annotations

import re

import numpy as np
import torch

from . import lc_h3_extend as E
from . import lc_h3_segment as S

EDIT_TYPE = "LC_H3_REDO"
MODES = ["picture + sound", "picture only", "sound only", "voice swap"]


def _take_audio(audio, i0, n_win, rate):
    """The window's part of the movie sound (frames i0 .. i0 + n_win at rate), for previewing the take."""
    if audio is None:
        return None
    w, sr = audio["waveform"], audio["sample_rate"]
    a, b = int(round(i0 / rate * sr)), int(round((i0 + n_win) / rate * sr))
    return {"waveform": w[..., a:b], "sample_rate": sr}


def _movie_cuts(frames, lo, hi):
    """Frames in lo..hi that start a new shot (frame c - 1 -> c is a hard cut)."""
    from .lc_frame_interpolate import find_cuts

    lo, hi = max(0, lo), min(frames.shape[0], hi)
    return sorted(lo + i + 1 for i in find_cuts(frames[lo:hi], 0.12))


def _raw_cut(raw, c, k):
    """The same cut in the movie's own frames: at other rates than 24 the 24 fps pick can be a frame or two off."""
    if abs(k - 1.0) < 1e-6:
        return c
    from .lc_frame_interpolate import _thumb

    mid, reach = int(round(c * k)), int(np.ceil(k)) + 1
    lo, hi = max(1, mid - reach), min(raw.shape[0] - 1, mid + reach)
    if hi < lo:
        return mid
    th = [_thumb(raw[j]) for j in range(lo - 1, hi + 1)]
    return lo + int(np.argmax([float((th[j + 1] - th[j]).abs().mean()) for j in range(len(th) - 1)]))


_SAYS = re.compile(r"\b(?:says?|said|asks?|asked|shouts?|yells?|screams?|whispers?|murmurs?|mutters?|mumbles?|repl(?:y|ies)|answers?|"
                   r"adds?|calls?|tells?|speaks?|sings?|announces?|exclaims?|jokes?|snaps?|continues?)\b", re.I)
VOICE_TAG = " in the voice from <Audio 1>"


def _name_voice(text):
    """Every quoted line gets "in the voice from <Audio 1>", before the first comma or colon after its verb ("she says in
    the voice from <Audio 1>, annoyed: ..."). A line with no verb gets one sentence at its end instead."""
    out, plain = text, False
    quotes = list(S._SPOKEN.finditer(text))
    for k in range(len(quotes) - 1, -1, -1):
        q = quotes[k].start()
        lo = max(quotes[k - 1].end() if k else 0, text.rfind("\n", 0, q) + 1)
        verb = None
        for verb in _SAYS.finditer(text, lo, q):
            pass
        if verb is None:
            plain = True
            continue
        stop = re.search(r"[,:]|\s*$", text[verb.end():q])
        at = verb.end() + stop.start()
        out = out[:at] + VOICE_TAG + out[at:]
    if plain:
        end = out.find("\n", S._SPOKEN.search(out).end())
        end = len(out) if end < 0 else end
        out = out[:end].rstrip() + " The voice is the one from <Audio 1>." + out[end:]
    return out


def _own_voice(wave, sr, t0, t1, reach=14.0, most=20.0, least=1.5):
    """What is said in the movie around the range (t0..t1 s), as a voice clip: speech split off the music and effects,
    silences closed up, the nearest lines first. -> (AUDIO or None, seconds)."""
    from .lc_audio_split import LCAudioSplit

    n, sides = wave.shape[-1], []
    for a, b in ((max(0.0, t0 - reach), t0), (t1, t1 + reach)):
        a, b = int(a * sr), min(n, int(b * sr))
        if b - a < sr // 2 or float(np.abs(wave[:, a:b]).max()) < 1e-4:
            sides.append(None)
            continue
        piece = torch.from_numpy(np.ascontiguousarray(wave[:, a:b])).float()[None]
        sides.append(LCAudioSplit().split({"waveform": piece, "sample_rate": sr}, "TIGER (best)")[0]["waveform"][0].mean(0).numpy())
    hop = max(1, int(sr * 0.02))
    level = [np.sqrt((x[:len(x) // hop * hop].reshape(-1, hop) ** 2).mean(1)) if x is not None else np.zeros(0) for x in sides]
    both = np.concatenate(level)
    if both.size == 0:
        return None, 0.0
    floor = max(0.004, 0.12 * float(np.percentile(both, 95)))
    kept = []
    for x, lv in zip(sides, level):
        on = lv > floor
        wide = np.convolve(on.astype(np.float32), np.ones(15), "same") > 0 if len(on) >= 15 else on  # 0.14 s kept around speech
        kept.append((x[:len(lv) * hop].reshape(-1, hop)[wide].reshape(-1) if x is not None else np.zeros(0, np.float32), float(on.sum()) * 0.02))
    (before, sb), (after, sa) = kept
    if sb + sa < least:
        return None, sb + sa
    room = int(most * sr)
    nb = min(len(before), max(room // 2, room - len(after)))
    clip = np.concatenate([before[len(before) - nb:], after[:room - nb]]).astype(np.float32)
    return {"waveform": torch.from_numpy(clip)[None, None], "sample_rate": sr}, len(clip) / sr


def _to_pause(wave, sr, t0, t1, reach=0.6, gap=0.2, pad=0.1):
    """Range edges (seconds) moved off any word they cut into, to the nearest pause. -> (t0, t1, notes)."""
    from .lc_audio_split import LCAudioSplit

    n = wave.shape[-1]
    dur, side = n / sr, reach + 2.0
    a, b = int(max(0.0, t0 - side) * sr), min(n, int((t1 + side) * sr))
    if b - a < sr // 2 or float(np.abs(wave[:, a:b]).max()) < 1e-4:
        return t0, t1, []
    piece = torch.from_numpy(np.ascontiguousarray(wave[:, a:b])).float()[None]
    x = LCAudioSplit().split({"waveform": piece, "sample_rate": sr}, "TIGER (best)")[0]["waveform"][0].mean(0).numpy()
    hop = max(1, int(sr * 0.02))
    lv = np.sqrt((x[:len(x) // hop * hop].reshape(-1, hop) ** 2).mean(1))
    on = lv > max(0.004, 0.06 * float(np.percentile(lv, 95)))
    at = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(np.int8), [0]])))
    runs = []
    for p, q in at.reshape(-1, 2) * hop / sr + a / sr:  # stretches of speech: short breaks between words don't count as a pause
        if runs and p - runs[-1][1] < gap:
            runs[-1][1] = q
        else:
            runs.append([p, q])
    runs = [x for x in runs if x[1] - x[0] >= 0.06]
    out, notes = [], []
    for t, name in ((t0, "start"), (t1, "end")):
        new = t
        hit = next((x for x in runs if x[0] - pad < t < x[1] + pad), None) if 0.05 < t < dur - 0.05 else None
        if hit:
            near = min((max(0.0, hit[0] - pad), min(dur, hit[1] + pad)), key=lambda v: abs(v - t))
            if abs(near - t) <= reach:
                new = near
                if abs(new - t) >= 0.04:
                    notes.append(f"{name} moved {t:.2f} -> {new:.2f} s, to the pause next to a word")
            else:
                notes.append(f"the {name} ({t:.2f} s) is inside a line with no pause within {reach} s: a word may get cut")
        out.append(new)
    return (*out, notes) if out[1] - out[0] >= 0.5 else (t0, t1, ["the pauses are too close together: the range stays as picked"])


class LCH3Redo:
    @classmethod
    def INPUT_TYPES(cls):
        sec = lambda d, t: ("FLOAT", {"default": d, "min": 0.0, "max": 3600.0, "step": 0.01, "tooltip": t})
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The whole movie (LC Load Video)."}),
                "clip": ("CLIP", {"lazy": True, "tooltip": "MiniMax H3 text encoder (not loaded for voice swap)."}),
                "vae": ("VAE", {"lazy": True, "tooltip": "MiniMax H3 video VAE (not loaded for voice swap)."}),
                "audio_vae": ("VAE", {"lazy": True, "tooltip": "MiniMax H3 audio VAE (not loaded for voice swap)."}),
                "prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "What happens in the range, written like a shot: cast line, Place:, Camera:, the action, Sound:. Times are counted from the start of the range (\"At 0.50 seconds\" = half a second in)."}),
                "start": sec(2.0, "Where the remade range starts, in seconds of the movie. Do not start in the middle of speech or motion."),
                "end": sec(6.0, "Where it ends. Do not end in the middle of speech or motion. A big change needs about 4 s, enough for the whole action and its exit."),
                "hold_frames": ("INT", {"default": 12, "min": 4, "max": 48, "tooltip": "Real frames held each side of the range so the take lines up with the movie. They are also the cross-dissolve in Join. 12 had no seams in the bench. A movie cut inside them stays a clean cut."}),
                "seed": ("INT", {"default": 811, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True, "tooltip": "Passed through to your sampler. Change it for another take."}),
                "redo": (MODES, {"default": "picture only", "tooltip": "What gets remade in the range. picture + sound: new action and a new line. picture only: the movie's sound is kept exactly. sound only: the picture is kept exactly, H3 redoes the sound to it (re-roll a line's tone, same words in the prompt). voice swap: nothing renders, Join swaps the voice in the range for the one on its voice input."}),
                "max_resolution": ("INT", {"default": 1344, "min": 512, "max": 2048, "step": 32, "tooltip": "Highest resolution the take renders at (long side). Join scales it back to the movie's size."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "The movie's sound."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.001, "forceInput": True, "tooltip": "The movie's frame rate (LC Load Video's fps). Not wired = 24."}),
                "voice": ("AUDIO", {"tooltip": "Optional: a clip of the person talking (10 to 20 s, one voice). New lines in the range are said in this voice. Wire it when the movie has little other speech, or more than one person talks."}),
                "keep_voice": ("BOOLEAN", {"default": True, "tooltip": "On: new lines keep the speaker's voice, taken from what is said in the 14 s each side of the range. A clip on voice is used instead. Off: H3 makes up the voice. Used by picture + sound and sound only."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "LATENT", "INT", EDIT_TYPE, "STRING", "STRING")
    RETURN_NAMES = ("positive", "latent", "seed", "redo", "info", "prompt")
    FUNCTION = "build"
    CATEGORY = "LC AV/H3 Long Video"
    DESCRIPTION = ("Remakes one range of a finished movie with MiniMax H3: the picture, the sound, both, or swaps the voice. "
                   "Wire LC Load Video (selection mark) start_time / end_time into start / end, positive + latent into your "
                   "sampler (denoise 1.0), then LC H3 Redo Join. voice swap renders nothing: the sampler chain is skipped.")

    def check_lazy_status(self, redo="picture only", clip=None, vae=None, audio_vae=None, **kw):
        """voice swap renders nothing: the text encoder and the VAEs are never asked for (nothing loads)."""
        if redo == "voice swap":
            return []
        return [k for k, v in (("clip", clip), ("vae", vae), ("audio_vae", audio_vae)) if v is None]

    def build(self, images, prompt, start, end, hold_frames, seed, redo, max_resolution, clip=None, vae=None, audio_vae=None,
              audio=None, fps=None, voice=None, keep_voice=True):
        mode = redo if redo in MODES else ("picture + sound" if redo is True else "picture only")  # old saved edit_sound
        edit_sound = mode in ("picture + sound", "sound only")
        edit_picture = mode in ("picture + sound", "picture only")
        import comfy.ldm.minimax.model as mm_model
        import comfy.nested_tensor
        from comfy_extras.nodes_minimax_h3 import _empty_av_latent, _encode_ref_audio, _resize

        F = S.FPS
        rate = float(fps) if fps else float(F)
        frames = E._to_24(images, rate)
        n = frames.shape[0]
        pause_notes = []
        if edit_sound and audio is not None and end > start:
            w_, r_ = E._wave(audio)
            if w_ is not None:
                start, end, pause_notes = _to_pause(w_, r_, float(start), min(float(end), n / F))
        f0, f1 = int(round(start * F)), int(round(end * F))
        f0, f1 = max(0, min(f0, n - 1)), max(0, min(f1, n))
        if f1 - f0 < 5:
            raise ValueError(f"[LC H3 Redo] The range {start:.2f}-{end:.2f} s is too short (the movie is {n / F:.2f} s).")
        hold = int(hold_frames)
        s0, s1 = f0, f1  # the range as picked
        cut_in = cut_out = None
        cut_notes = []
        if edit_picture:
            cuts = _movie_cuts(frames, f0 - hold - 17, f1 + hold + 17)
            cut_in = max((c for c in cuts if f0 - hold < c <= f0), default=None)
            cut_out = min((c for c in cuts if f1 <= c < f1 + hold), default=None)
            for c in cuts:
                if f0 < c < f1:
                    cut_notes.append(f"movie cut at {c / F:.2f} s is inside the range: remade"
                                     + (f". To keep it, {'start' if c - f0 <= hold else 'end'} the range there" if min(c - f0, f1 - c) <= hold else ""))
            for c, side in ((cut_in, "before"), (cut_out, "after")):
                if c is not None:
                    cut_notes.append(f"movie cut at {c / F:.2f} s, just {side} the range: kept as a clean cut. To redo the cut itself, select past it")
            f0, f1 = cut_in if cut_in is not None else f0, cut_out if cut_out is not None else f1
        # the other shot's frames are left out of the window, so H3 doesn't drift toward them. Cuts on both sides = a whole
        # shot: the neighbors stay in as the only footage that shows who is in it.
        both = cut_in is not None and cut_out is not None
        lo = cut_in if cut_in is not None and not both else 0
        hi = cut_out if cut_out is not None and not both else n
        a, b = max(lo, f0 - hold), min(hi, f1 + hold)
        # a cut past the held frames: the window grows away from it when there is enough footage on this side of it
        near = cuts if edit_picture and not both else []
        lo2, hi2 = max([lo] + [c for c in near if c <= a]), min([hi] + [c for c in near if c >= b])
        if hi2 - lo2 >= 17 * max(1, -(-(b - a - 5) // 17)) + 5:
            lo, hi = lo2, hi2
        # H3 lengths sit on a 17k + 5 grid: the window grows to the next one with more real footage (after, then before)
        want = b - a
        size = 17 * max(1, -(-(want - 5) // 17)) + 5
        grow = size - want
        extra_b = min(grow, hi - b)
        b += extra_b
        extra_a = min(grow - extra_b, a - lo)
        a -= extra_a
        pad = size - (b - a)  # a movie shorter than the grid: the last frame repeats
        sh, sw = frames.shape[1], frames.shape[2]
        r0, r1 = f0 - a, f1 - a
        m1 = size if cut_out is not None and not both else r1  # no footage held after it: padding is free too, Join drops it
        wave, sr = E._wave(audio)
        if mode == "voice swap":
            # nothing to render: the sampler chain gets an ExecutionBlocker, so it and everything after it
            # (cache clears, decodes, Final Output) is skipped. Join does the swap.
            from comfy_execution.graph import ExecutionBlocker
            if wave is None:
                raise ValueError("[LC H3 Redo] voice swap needs the movie's sound (wire LC Load Video's audio).")
            redo_d = {"raw": images, "rate": rate, "a": a, "frames": size, "pad": pad, "hold": hold, "r0": r0, "r1": r1,
                      "mode": mode, "edit_sound": False, "audio": (wave, sr), "src_size": (sw, sh), "n24": n}
            info = (f"Voice swap {f0 / F:.2f}-{f1 / F:.2f} s ({(f1 - f0) / F:.1f} s), crossfades over {hold} frames each "
                    f"side | nothing renders: wire a voice into LC H3 Redo Join")
            print("[LC H3 Redo]", info, flush=True)
            cond = latent = ExecutionBlocker(None)
            return {"ui": {"text": [info]}, "result": (cond, latent, int(seed), redo_d, info, "")}
        width, height = E._canvas(sh, sw, max_resolution)
        lat, frame_count = _empty_av_latent(width, height, size)
        v_e, a_e = lat["samples"].unbind()[:2]
        win = frames[a:b]
        if pad > 0:
            win = torch.cat([win, win[-1:].expand(pad, -1, -1, -1)])
        win = _resize(win[..., :3], width, height, "center")
        v = vae.encode(win[:frame_count]).to(v_e)

        t = a_e.shape[-1]
        if wave is not None:
            spf = sr / F
            piece = E._fit(wave[:, int(round(a * spf)):], int(round(frame_count * spf)))
            a_lat, _ = _encode_ref_audio(audio_vae, {"waveform": torch.from_numpy(np.ascontiguousarray(piece))[None], "sample_rate": sr})
            a_lat = a_lat[..., :t] if a_lat.shape[-1] >= t else torch.cat([a_lat, a_lat[..., -1:].repeat_interleave(t - a_lat.shape[-1], -1)], -1)
            a_lat = a_lat.to(a_e)
        else:
            a_lat = a_e.clone()

        # mask: free the latents that hold the range (H3 packs 1, 4, 4, 4, 4 frames per latent), a one-latent ramp each side
        starts = [0]
        for k in range(v.shape[2]):
            starts.append(starts[-1] + mm_model.FRAME_PER_TOKEN[k % 5])
        l0 = max(k for k in range(v.shape[2]) if starts[k] <= r0)
        l1 = min(v.shape[2], max(k for k in range(v.shape[2]) if starts[k] < m1) + 1)
        vm = torch.zeros_like(v)
        if edit_picture:  # sound only: every video latent held, H3 redoes the sound to the picture as it is
            vm[:, :, l0:l1] = 1.0
            if l0 - 1 >= 0:
                vm[:, :, l0 - 1] = 0.5
            if l1 < v.shape[2]:
                vm[:, :, l1] = 0.5
        am = torch.zeros_like(a_lat)
        afps = t / (frame_count / F)
        if edit_sound or wave is None:
            am[..., int(r0 / F * afps):int(np.ceil(m1 / F * afps)) if m1 != r1 else int(r1 / F * afps)] = 1.0
        latent = {"samples": comfy.nested_tensor.NestedTensor((v, a_lat)), "noise_mask": comfy.nested_tensor.NestedTensor((vm, am))}

        # prompt: times move by the lead, so "At 0.50 seconds" lands half a second into the range
        lead = (s0 - a) / F
        text = re.sub(r"\b(At|at|From|from|to|until)\s+(\d+(?:\.\d+)?)\s+seconds",
                      lambda m: f"{m.group(1)} {float(m.group(2)) + lead:.2f} seconds", prompt.strip())
        spoken = bool(S._SPOKEN.search(text))
        if not spoken:
            text = S._silent(text)
        if mode == "picture + sound" and "no music" not in text.lower():  # H3 slipped music in under a redone line (2026-11-16)
            text = re.sub(r"(\nSound:[^\n]*)", lambda m: m.group(1).rstrip() + " No music.", text, count=1) if "\nSound:" in text else text + "\nSound: No music."
        notes = pause_notes + cut_notes
        # the speaker's voice as a reference, only on a range with a line (a voice clip on a silent shot makes H3 babble)
        said = None
        if edit_sound and spoken and "<audio" not in text.lower():
            if voice is not None:
                said = voice
                notes.append("voice from the voice input")
            elif keep_voice and wave is not None:
                said, secs = _own_voice(wave, sr, s0 / F, s1 / F)
                notes.append(f"voice kept: {secs:.1f} s of the movie's speech as the reference" if said is not None else
                             "voice not kept: under 1.5 s of speech around the range. Wire a clip into voice")
            if said is not None:
                text = _name_voice(text)
        cond = clip.encode_from_tokens_scheduled(clip.tokenize(text))
        if said is not None:
            from .lc_h3_refmod import _block, _voice_item

            refs = [_block(_voice_item(said, audio_vae, 20.0), 1.0)]
            cond = [[c, {**d, "minimax_refs": list(d.get("minimax_refs") or []) + refs}] for c, d in cond]

        if frame_count > 362:
            notes.append(f"window {frame_count / F:.1f} s is past H3's trained ~15 s: shorten the range")
        if (cut_in is None and f0 - a < hold and a == 0) or (cut_out is None and b - f1 < hold and b == n):
            notes.append("the range touches the movie's start or end: less footage held there")
        if edit_picture and (f1 - f0) / F < 4.0:
            notes.append("under 4 s: a big change tends to copy the footage around it (bench 11-17)")
        if mode == "sound only" and not spoken:
            notes.append("no quoted line in the prompt: H3 may go quiet in the range")
        redo_d = {"raw": images, "rate": rate, "a": a, "frames": frame_count, "pad": pad, "hold": hold, "r0": r0, "r1": r1,
                  "mode": mode, "edit_sound": bool(edit_sound) and wave is not None, "audio": (wave, sr), "src_size": (sw, sh),
                  "n24": n, "cut_in": None if cut_in is None else _raw_cut(images, cut_in, rate / F),
                  "cut_out": None if cut_out is None else _raw_cut(images, cut_out, rate / F)}
        info = (f"Redo {mode} {f0 / F:.2f}-{f1 / F:.2f} s ({(f1 - f0) / F:.1f} s) | window {a / F:.2f}-{(a + frame_count) / F:.2f} s, "
                f"{frame_count} frames at {width}x{height} | holds {r0} before, {frame_count - pad - r1} after | sound "
                f"{'remade' if redo_d['edit_sound'] else 'kept'} | seed {seed}" + "".join(" | " + x for x in notes))
        print("[LC H3 Redo]", info, flush=True)
        return {"ui": {"text": [info]}, "result": (cond, latent, int(seed), redo_d, info, text)}


class LCH3RedoJoin:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "redo": (EDIT_TYPE, {"tooltip": "From LC H3 Redo."}),
                "images": ("IMAGE", {"lazy": True, "tooltip": "The take, decoded (VAE Decode after your sampler), or after your own color match / interpolation / upscale (wire its fps too)."}),
            },
            "optional": {
                "audio": ("AUDIO", {"lazy": True, "tooltip": "The take's sound (the audio decode of the same latent). Used for picture + sound and sound only."}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.001, "forceInput": True, "tooltip": "The take's frame rate after your interpolation. Not wired = 24. If it disagrees with the frame count (a bypassed interpolation), the count wins."}),
                "voice": ("AUDIO", {"lazy": True, "tooltip": "voice swap only: who the range should sound like, one person talking (LC Voice Changer uses the first 10 s; longer, livelier clips swap cleaner)."}),
                "passes": ("INT", {"default": 1, "min": 1, "max": 5, "tooltip": "voice swap only: LC Voice Changer passes. Past 3 it starts to smear."}),
                "split_speech": ("BOOLEAN", {"default": True, "tooltip": "voice swap only. On: LC Audio Split takes the speech off first and only that is swapped, music and effects go back untouched. Off: the whole range's sound goes through the voice changer (quiet scenes only)."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "IMAGE", "FLOAT", "STRING", "AUDIO")
    RETURN_NAMES = ("images", "audio", "take", "fps", "info", "take_audio")
    OUTPUT_TOOLTIPS = ("The whole movie with the range remade, at the movie's size and frame rate.", "The whole movie's sound.",
                       "Only the window (take) at the movie's size and rate, to look at.", "The movie's frame rate, for your save node.",
                       "What was joined.", "Only the window's sound, to go with take.")
    FUNCTION = "join"
    CATEGORY = "LC AV/H3 Long Video"
    DESCRIPTION = ("Puts an LC H3 Redo take back into the movie with a cross-dissolve over the held frames each side. "
                   "sound only keeps the movie's frames and fades in the take's sound; voice swap runs the range's speech "
                   "through LC Voice Changer with the voice input. take + take_audio are just the range, for a preview.")

    def check_lazy_status(self, redo, **kw):
        """Only what the mode needs is asked for: voice swap just the voice (no sampler, no decode, no Final Output chain),
        sound only the take's sound, picture modes the take's frames (and its sound for picture + sound). The other modes
        never load the voice, so a missing voice file can't stop them. An input that isn't wired isn't in kw."""
        mode = redo.get("mode", "picture + sound" if redo.get("edit_sound") else "picture only")
        want = {"voice swap": ("voice",), "sound only": ("audio",), "picture only": ("images",)}.get(mode, ("images", "audio"))
        return [k for k in want if k in kw and kw[k] is None]

    def join(self, redo, images=None, audio=None, fps=None, voice=None, passes=1, split_speech=True):
        from comfy_extras.nodes_minimax_h3 import _resize

        F = float(S.FPS)
        src = redo["raw"]
        rate = float(redo["rate"])
        sw, sh = redo["src_size"]
        n_src = src.shape[0]
        notes = []
        mode = redo.get("mode", "picture + sound" if redo.get("edit_sound") else "picture only")
        if mode in ("sound only", "voice swap"):
            return self._sound(redo, audio, voice, passes, split_speech, F, mode)
        # the take at the movie's rate: its frames tell their own rate (H3 made redo["frames"] at 24 fps)
        n_in = images.shape[0]
        nf = float(fps) if fps else F
        counted = n_in / redo["frames"] * F
        if abs(counted - nf) > 0.15 * nf:
            notes.append(f"fps input says {nf:g}, the frames say {counted:.3g}: used the frame count")
            nf = F if abs(counted - F) < 0.05 * F else counted
        idx = E._rate_pick(n_in, nf, rate)
        take = images[..., :3]
        if idx != list(range(n_in)):
            take = take[torch.tensor(idx)]
        if (take.shape[2], take.shape[1]) != (sw, sh):
            if take.shape[2] < 0.9 * sw:
                notes.append(f"take {take.shape[2]} wide stretched to {sw}x{sh}: upscale it for matching sharpness")
            take = _resize(take, sw, sh, "center")
        k = rate / F
        i0 = int(round(redo["a"] * k))  # window start in the movie's frames
        n_win = min(int(round((redo["frames"] - redo["pad"]) * k)), take.shape[0], n_src - i0)
        h_in, h_out = self._holds(redo, k, i0, n_win, n_src)  # cross-dissolve in / out
        cut_in, cut_out = redo.get("cut_in"), redo.get("cut_out")
        if cut_in is not None or cut_out is not None:  # a movie cut on this side: switch on it, no dissolve across two shots
            end = i0 + n_win if cut_out is None else min(cut_out, n_src)
            at = i0 if cut_in is None else max(0, cut_in)
            pick = [min(max(j - i0, 0), take.shape[0] - 1) for j in range(at, end)]
            take = take[torch.tensor(pick)]
            lead_s = (at - i0) / rate  # the take's sound starts this much later than its file
            i0, n_win = at, end - at
            h_in = 0 if cut_in is not None else min(h_in, n_win // 2)
            h_out = 0 if cut_out is not None else min(h_out, n_win // 2)
        else:
            lead_s = 0.0

        out = src[..., :3].clone()
        part = take[:n_win].float()
        w = torch.ones(n_win)
        w[:h_in] = torch.arange(1, h_in + 1, dtype=torch.float32) / (h_in + 1)
        if h_out:
            w[n_win - h_out:] = torch.arange(h_out, 0, -1, dtype=torch.float32) / (h_out + 1)
        w = w.view(-1, 1, 1, 1)
        out[i0:i0 + n_win] = part * w + out[i0:i0 + n_win] * (1 - w)

        # sound: kept, or the range's new sound with equal-power crossfades over the same frames
        wave, sr = redo["audio"]
        out_audio = None
        if wave is not None:
            whole = wave.copy()
            if redo["edit_sound"] and audio is not None:
                tw, tsr = E._wave(audio)
                if tw is not None:
                    tw = E._resample(tw, tsr, sr)
                    if lead_s:
                        j = int(round(lead_s * sr))
                        tw = tw[:, j:] if j > 0 else np.pad(tw, ((0, 0), (-j, 0)))
                    ch = max(whole.shape[0], tw.shape[0])
                    whole, tw = (np.repeat(x, ch, 0) if x.shape[0] < ch else x for x in (whole, tw))
                    spf = sr / rate
                    s0, sn = int(round(i0 * spf)), int(round(n_win * spf))
                    sn = min(sn, whole.shape[1] - s0, tw.shape[1])
                    ga = np.ones(sn, np.float32)
                    fi, fo = int(round(h_in * spf)), int(round(h_out * spf))
                    if cut_in is not None:  # 30 ms on a cut, so the sound doesn't click
                        fi = int(0.03 * sr)
                    if cut_out is not None:
                        fo = int(0.03 * sr)
                    ga[:fi] = np.sin(np.linspace(0, 1, fi, dtype=np.float32) * np.pi / 2)
                    if fo:
                        ga[sn - fo:] = np.cos(np.linspace(0, 1, fo, dtype=np.float32) * np.pi / 2)
                    gb = np.sqrt(np.clip(1 - ga ** 2, 0, 1))
                    whole[:, s0:s0 + sn] = tw[:, :sn] * ga + whole[:, s0:s0 + sn] * gb
                    notes.append("range sound remade")
            out_audio = {"waveform": torch.from_numpy(np.ascontiguousarray(whole))[None], "sample_rate": sr}

        return self._finish(out, out_audio, i0, n_win, h_in, h_out, rate, sw, sh, n_src, notes, cut_in is not None, cut_out is not None)

    @staticmethod
    def _holds(redo, k, i0, n_win, n_src):
        """Dissolve lengths (frames) at the movie's rate. A range that touches the movie's first or last frame has nothing
        held there, so the take starts (or ends) clean: a forced 1-frame dissolve left a ghosted first frame."""
        h_in, h_out = int(round(redo["r0"] * k)), n_win - int(round(redo["r1"] * k))
        h_in = 0 if i0 <= 0 and h_in < 1 else max(1, h_in)
        h_out = 0 if i0 + n_win >= n_src and h_out < 1 else max(1, h_out)
        return min(h_in, n_win // 2), min(h_out, n_win // 2)

    @staticmethod
    def _xfade(whole, new, s0, sn, fi, fo):
        """new sound over whole[:, s0:s0+sn], equal-power crossfades fi in / fo out (samples)."""
        ch = max(whole.shape[0], new.shape[0])
        whole, new = (np.repeat(x, ch, 0) if x.shape[0] < ch else x for x in (whole, new))
        sn = min(sn, whole.shape[1] - s0, new.shape[1])
        ga = np.ones(sn, np.float32)
        ga[:fi] = np.sin(np.linspace(0, 1, fi, dtype=np.float32) * np.pi / 2)
        if fo:
            ga[sn - fo:] = np.cos(np.linspace(0, 1, fo, dtype=np.float32) * np.pi / 2)
        gb = np.sqrt(np.clip(1 - ga ** 2, 0, 1))
        whole = whole.copy()
        whole[:, s0:s0 + sn] = new[:, :sn] * ga + whole[:, s0:s0 + sn] * gb
        return whole

    def _sound(self, redo, audio, voice, passes, split_speech, F, mode):
        """sound only / voice swap: the movie's frames come out untouched, only the range's sound changes."""
        src = redo["raw"]
        rate = float(redo["rate"])
        n_src = src.shape[0]
        k = rate / F
        i0 = int(round(redo["a"] * k))
        n_win = min(int(round((redo["frames"] - redo["pad"]) * k)), n_src - i0)
        h_in, h_out = self._holds(redo, k, i0, n_win, n_src)
        wave, sr = redo["audio"]
        if wave is None:
            raise ValueError("[LC H3 Redo Join] The movie has no sound to work on.")
        spf = sr / rate
        s0, sn = int(round(i0 * spf)), int(round(n_win * spf))
        sn = min(sn, wave.shape[1] - s0)
        notes = []
        if mode == "sound only":
            if audio is None:
                raise ValueError("[LC H3 Redo Join] sound only: wire the take's sound (the audio decode) into audio.")
            tw, tsr = E._wave(audio)
            new = E._resample(tw, tsr, sr)  # the take's sound starts at the window start, like its frames
            notes.append("range sound redone by H3, picture untouched")
        else:
            if voice is None:
                raise ValueError("[LC H3 Redo Join] voice swap: wire a voice clip into voice.")
            from .lc_audio_split import LCAudioSplit
            from .lc_voice_changer import LCVoiceChanger

            piece = {"waveform": torch.from_numpy(np.ascontiguousarray(wave[:, s0:s0 + sn]))[None], "sample_rate": sr}
            rest = None
            speech = piece
            if split_speech:
                sp, sfx, mu, _ = LCAudioSplit().split(piece, "TIGER (best)")
                speech = sp
                parts = [E._wave(x) for x in (sfx, mu)]
                rest = sum(E._fit(E._resample(w_, r_, sr), sn) for w_, r_ in parts if w_ is not None)
            vc, vinfo = LCVoiceChanger().change(speech, voice, int(passes))
            vw, vsr = E._wave(vc)
            new = E._fit(E._resample(vw, vsr, sr), sn)
            # the voice changer peaks near full scale: bring the new voice back to the old speech's level
            sw_, ssr = E._wave(speech)
            rms = lambda x: float(np.sqrt(np.mean(np.square(x)))) if x is not None and x.size else 0.0
            old_r, new_r = rms(sw_), rms(new)
            if old_r > 0 and new_r > 0:
                new = new * (old_r / new_r)
            if rest is not None:
                ch = max(new.shape[0], rest.shape[0])
                new = (np.repeat(new, ch, 0) if new.shape[0] < ch else new) + (np.repeat(rest, ch, 0) if rest.shape[0] < ch else rest)
            notes.append(f"voice swapped ({'speech split off first' if split_speech else 'whole range sound'}; {vinfo})")
        whole = self._xfade(wave, new, s0, sn, int(round(h_in * spf)), int(round(h_out * spf)))
        out = src[..., :3]
        out_audio = {"waveform": torch.from_numpy(np.ascontiguousarray(whole))[None], "sample_rate": sr}
        info = (f"Joined {mode} {i0 / rate:.2f}-{(i0 + n_win) / rate:.2f} s, sound crossfades {h_in} + {h_out} frames | picture "
                f"untouched" + "".join(" | " + x for x in notes))
        print("[LC H3 Redo Join]", info, flush=True)
        return {"ui": {"text": [info]}, "result": (out, out_audio, out[i0:i0 + n_win], rate, info, _take_audio(out_audio, i0, n_win, rate))}

    def _finish(self, out, out_audio, i0, n_win, h_in, h_out, rate, sw, sh, n_src, notes, cut_in=False, cut_out=False):
        # seam check: the biggest frame step across each dissolve vs the motion around it
        def check(c):
            lo, hi = max(1, c - 12), min(n_src - 1, c + 12)
            g = [S._gray(E._u8(out[j:j + 1])[0]) for j in range(lo, hi)]
            st = [float(np.abs(g[j + 1] - g[j]).mean()) for j in range(len(g) - 1)]
            return max(st) / max(float(np.median(st)), 0.5) if st else 0.0
        seams = [check(i0 + h_in), check(i0 + n_win - h_out)]
        verdict = lambda r: "smooth" if r < 2.0 else "small jump" if r < 3.5 else "visible jump"
        info = (f"Joined {i0 / rate:.2f}-{(i0 + n_win) / rate:.2f} s at {sw}x{sh}, {rate:g} fps | dissolves {h_in} + {h_out} frames | "
                + (f"seams {seams[0]:.1f}x / {seams[1]:.1f}x the motion around them ({verdict(seams[0])}, {verdict(seams[1])})"
                   if not (cut_in or cut_out) else "seams " + ", ".join(
                       "clean movie cut" if c else f"{q:.1f}x the motion around it ({verdict(q)})" for c, q in zip((cut_in, cut_out), seams)))
                + "".join(" | " + x for x in notes))
        print("[LC H3 Redo Join]", info, flush=True)
        return {"ui": {"text": [info]}, "result": (out, out_audio, out[i0:i0 + n_win], rate, info, _take_audio(out_audio, i0, n_win, rate))}


NODE_CLASS_MAPPINGS = {"LCH3Redo": LCH3Redo, "LCH3RedoJoin": LCH3RedoJoin}
NODE_DISPLAY_NAME_MAPPINGS = {"LCH3Redo": "LC H3 Redo ✂️", "LCH3RedoJoin": "LC H3 Redo Join ✂️"}
