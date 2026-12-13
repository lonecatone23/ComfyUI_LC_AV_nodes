"""
LC H3 Line Cuts
---------------
One long recording performed over a chain of H3 clips: LC H3 Audio Sync on the first clip, LC H3 Extend for every clip
after it. LC Transcribe's word times decide the cuts: at a sentence end when there is one in reach, else in a pause,
else between two words, never inside a word. Each part gets its stretch of the recording plus locked silence up to the
end of its clip (H3 clip lengths come in 17-frame steps), so every seam is a short natural pause and no line is split.

Part 1: line -> LC H3 Audio Sync's audio (start_seconds 0), length -> the first clip's length, prompt -> the first clip.
Part 2 and on: line -> LC H3 Extend's line (speech_start 0), seconds -> its seconds, prompt -> its prompt.
The same recording, words and settings go into every Line Cuts node; only part changes.
"""

from __future__ import annotations

import json
import math
import re

import torch

from .lc_av_media import audio_parts
from .lc_transcribe import segments

FPS = 24
OVERLAPS = {"22 frames (0.9 s)": 22, "39 frames (1.6 s)": 39, "56 frames (2.3 s)": 56}
TAIL = 0.5        # seconds kept after the last word
SCRAP = 2.5       # max_seconds is a hard cap; cuts move earlier so the last part gets at least this much
LEAD = 0.12       # a cut sits this long after the word it follows (less when the next word comes sooner)
PAUSE = 0.25      # a gap this long counts as a pause
SENTENCE = re.compile(r"[.?!]['\")\]]*$")


def _clip_frames(k: int) -> int:
    return 17 * k + 5


def _first_lengths():
    return [(_clip_frames(k) / FPS, k) for k in range(1, 60)]


def _later_lengths(ovl: int):
    k0 = -(-(ovl + FPS - 5) // 17)  # LC H3 Extend's smallest k (at least 1 s of new video)
    return [((_clip_frames(k) - ovl) / FPS, k) for k in range(k0, 60)]


def _fit_length(need: float, lengths: list):
    """The shortest clip length (seconds, k) that holds `need` seconds."""
    return next((x for x in lengths if x[0] >= need - 1e-6), lengths[-1])


def _cuts(ws: list) -> list:
    """[(time, rank)] after every word: rank 0 = sentence end, 1 = pause, 2 = between two words."""
    out = []
    for i, w in enumerate(ws):
        nxt = ws[i + 1]["start"] if i + 1 < len(ws) else w["end"] + 1.0
        gap = max(0.0, nxt - w["end"])
        t = w["end"] + min(LEAD, gap / 2)
        rank = 0 if SENTENCE.search(w["word"]) else 1 if gap >= PAUSE else 2
        out.append((t, rank, nxt - min(LEAD, gap / 2)))  # the clip may end anywhere up to the last value: still silent
    return out


def plan(ws: list, max_seconds: float, ovl: int, limit: int = 40) -> list:
    """[(rec_start, rec_end, clip_seconds, k)] per part. rec_* = the recording's seconds this part plays, clip_seconds =
    the new video it gets (part 1: the whole clip; later: Extend's new video after the overlap), the rest is silence."""
    end_all = (max(w["end"] for w in ws) if ws else 0.0) + TAIL
    cuts = _cuts(ws)
    parts, pos = [], 0.0
    while len(parts) < limit and pos < end_all - 1e-3:
        lengths = _first_lengths() if not parts else _later_lengths(ovl)
        room = max(lengths[0][0], max_seconds)
        if _fit_length(end_all - pos, lengths)[0] <= room + 1e-6:  # the rest fits in one more part
            s, k = _fit_length(end_all - pos, lengths)
            parts.append((pos, end_all, s, k))
            break
        def snug(t, until):  # a clip length that ends inside the pause after t: no silence added mid-film
            return next(((x, k) for x, k in lengths if t - pos - 1e-6 <= x <= min(room, until - pos) + 1e-6), None)

        best = None
        # sentence end or pause the clip can end inside > padded sentence end / pause > between words
        tiers = ((0.4, 0, True), (0.4, 1, True), (0.4, 0, False), (0.4, 1, False), (0.25, 2, True), (0.25, 2, False))
        for left in (SCRAP, 0.0):  # first try to leave the last part a real length
            for floor, rank, tight in tiers:
                ok = [(t, u) for t, r, u in cuts if r <= rank and pos + floor * room <= t and end_all - t >= left
                      and _fit_length(t - pos, lengths)[0] <= room + 1e-6 and (not tight or snug(t, u))]
                if ok:
                    best = max(ok)
                    break
            if best is not None:
                break
        if best is None:  # no word edge in reach (one very long word): cut at the room's end
            s, k = next((x, k) for x, k in reversed(lengths) if x <= room + 1e-6)
            end = pos + s
        else:
            fit = snug(*best)
            s, k = fit or _fit_length(best[0] - pos, lengths)
            end = pos + s if fit else best[0]  # snug: the recording runs on to the clip's end
        parts.append((pos, end, s, k))
        pos = end
    return parts


# LC Dialogue's feelings (IndexTTS emotions) as the way the line is said: the face follows the voice
HOW = {"happy": "happily, smiling", "angry": "angrily", "sad": "sadly, close to tears", "afraid": "fearfully",
       "surprised": "in surprise", "disgusted": "in disgust", "melancholic": "wistfully", "calm": "calmly"}


# words in an LC H3 Dialogue tone -> the feeling (the most named one wins, ties go to the first named)
FEEL_WORDS = {
    "sad": r"hurt|sad|tear|cry|cries|crying|sob|tremb|shak|broken|grie|wistful|melanchol|heartbr|upset|sorrow",
    "angry": r"angr|sharp|furious|rage|bitter|shout|yell|snap|harsh|fierce|irritat|annoy|frustrat|resent",
    "afraid": r"afraid|scared|fear|nervous|anxious|panic|terrif|frighten|worried",
    "surprised": r"surpris|startl|disbelief|shock|gasp|astonish|amaz",
    "disgusted": r"disgust|revuls|gross",
    "happy": r"happ|smil|laugh|chuckl|giggl|warm|teas|playful|cheer|bright|bubbl|joy|delight|grin|relie|excit|flirt|friendl|grateful",
}
CALM = r"calm|gentle|soft|steady|relaxed|soothing"  # only when no other feeling is named


def _tone(text: str) -> str:
    """LC H3 Dialogue's tone ("A quiet, hurt whisper on 'I waited', then a trembling 'In the cold'") -> "sadly, close to tears"."""
    t = re.sub(r"(?<![a-z])'.*?'(?![a-z])|\".*?\"", " ", str(text or "").lower())  # quoted words are the line, not the feeling
    best, key = "", None
    for feel, pat in FEEL_WORDS.items():
        hits = [m.start() for m in re.finditer(r"\b(?:" + pat + r")", t)]
        if hits and (key is None or (len(hits), -hits[0]) > key):
            best, key = feel, (len(hits), -hits[0])
    if not best and re.search(r"(?:" + CALM + r")", t):
        best = "calm"
    return HOW.get(best, "")


def _cue_lines(timings) -> list:
    """[{start, end, how, who}] from LC Dialogue's timings (feeling) or LC H3 Dialogue's cues (name, tone)."""
    try:
        data = json.loads(timings) if timings else []
    except (TypeError, ValueError):
        return []
    if isinstance(data, dict):  # LC H3 Dialogue: {"seconds": .., "cues": [{name, tone, start, seconds}]}
        cues = [c for c in data.get("cues", []) if isinstance(c, dict)]
        names = {str(c.get("name") or "").strip() for c in cues}
        many = len(names - {""}) > 1  # one voice: the speaker widget says who; two or more: each line names its speaker
        return [{"start": float(c.get("start", 0)), "end": float(c.get("start", 0)) + float(c.get("seconds", 0)),
                 "how": _tone(c.get("tone")), "who": str(c.get("name") or "").strip() if many else ""} for c in cues]
    return [{"start": float(x.get("start", 0)), "end": float(x.get("end", 0)), "how": HOW.get(str(x.get("feeling") or ""), ""),
             "who": ""} for x in data if isinstance(x, dict)]


def _cue(seg: dict, lines: list) -> dict:
    """The cue this sentence overlaps most ({} when none)."""
    best, most = {}, 0.0
    for ln in lines:
        o = min(seg["end"], ln["end"]) - max(seg["start"], ln["start"])
        if o > most:
            best, most = ln, o
    return best


def _lines(ws: list, a: float, b: float, offset: float, speaker: str, lines: list = ()) -> str:
    mine = [w for w in ws if a - 1e-6 <= (w["start"] + w["end"]) / 2 < b]
    out = []
    for s in segments(mine):
        c = _cue(s, lines)
        who = c.get("who") or speaker.strip() or "she"
        how = c.get("how", "")
        out.append(f"At {offset + s['start'] - a:.1f} seconds, {who} says{' ' + how if how else ''}, \"{s['text']}\"")
    return " ".join(out)


_SAYS = re.compile(r"At (\d+(?:\.\d+)?) seconds, ([^,\"]{1,60}?) (says|say|asks|replies|answers|adds|whispers|shouts)(,|:)")


def _add_tones(text: str, lines: list, a_s: float, offset: float) -> str:
    """Moviemaker's pinned lines ('At 2.40 seconds, she says, "..."') get the cue's feeling: 'she says angrily, "..."'."""
    if not lines:
        return text

    def one(m):
        rec = float(m.group(1)) - offset + a_s
        how = _cue({"start": rec, "end": rec + 0.6}, lines).get("how", "")
        return f"At {m.group(1)} seconds, {m.group(2)} {m.group(3)} {how}{m.group(4)}" if how else m.group(0)
    return _SAYS.sub(one, text)


def plan_dict(parts: list, lead: float, ovl: int) -> dict:
    """The plan every section (and LC Vision Moviemaker) reads: each part's stretch of the recording (lead_in included),
    the new video it gets and its clip frames."""
    return {"fps": FPS, "lead_in": round(lead, 3), "overlap_frames": ovl,
            "parts": [{"part": i + 1, "start": round(a, 3), "end": round(b, 3), "seconds": round(s, 3), "frames": _clip_frames(k)}
                      for i, (a, b, s, k) in enumerate(parts)]}


def read_words(words_json) -> list:
    try:
        return [w for w in json.loads(words_json or "[]") if "start" in w and "end" in w]
    except (TypeError, ValueError):
        raise ValueError("[LC H3 Line Cuts] words_json isn't LC Transcribe's word list. Wire its words_json output.")


def _silences(audio, hop: float = 0.01, min_len: float = 0.08) -> list:
    """[(start, end)] of the recording's quiet stretches (35 dB under its speech level)."""
    wave, sr = audio_parts(audio) if audio is not None else (None, None)
    if wave is None or not sr:
        return []
    x = torch.as_tensor(wave, dtype=torch.float32).reshape(-1, torch.as_tensor(wave).shape[-1]).mean(0)
    h = max(1, int(sr * hop))
    n = x.shape[-1] // h
    if n < 2:
        return []
    rms = x[: n * h].reshape(n, h).pow(2).mean(1).sqrt()
    quiet = (rms < torch.quantile(rms, 0.95) * 10 ** (-35 / 20)).tolist()
    out, a = [], None
    for i, q in enumerate(quiet + [False]):
        if q and a is None:
            a = i
        elif not q and a is not None:
            if (i - a) * hop >= min_len:
                out.append((a * hop, i * hop))
            a = None
    return out


def _retime(ws: list, quiet: list) -> list:
    """Whisper's word times run back to back (pauses go inside the words): move each word edge to the real pause."""
    ws = [dict(w) for w in ws]
    for i in range(len(ws) - 1):
        a, b = ws[i], ws[i + 1]
        edge = (float(a["end"]) + float(b["start"])) / 2
        near = [(q0, q1) for q0, q1 in quiet if q1 > edge - 0.35 and q0 < edge + 0.35
                and q0 > float(a["start"]) and q1 < float(b["end"])]
        if near:
            q0, q1 = max(near, key=lambda q: q[1] - q[0])
            a["end"], b["start"] = q0, q1
    if ws and quiet:  # the last word ends where the sound does
        tail = [q0 for q0, q1 in quiet if q0 > float(ws[-1]["start"]) and q0 < float(ws[-1]["end"]) + 0.35]
        if tail:
            ws[-1]["end"] = min(tail)
    return ws


def make_plan(words_json, max_seconds: float, overlap: str, lead_in: float, audio=None) -> dict:
    ws = read_words(words_json)
    if audio is not None:
        ws = _retime(ws, _silences(audio))
    lead = max(0.0, float(lead_in or 0.0))
    ws = [dict(w, start=float(w["start"]) + lead, end=float(w["end"]) + lead) for w in ws]
    ovl = OVERLAPS[overlap] if overlap in OVERLAPS else int(overlap)
    parts = plan(ws, float(max_seconds), ovl) or [(0.0, TAIL + lead, _first_lengths()[0][0], 1)]
    return plan_dict(parts, lead, ovl)


def cut_part(audio, words_json, part: int, pl: dict, speaker: str, timings=None, prompts=None):
    """One part of a plan: (line AUDIO, clip frames, new seconds, prompt, parts, info)."""
    parts = pl["parts"]
    lead, ovl = float(pl.get("lead_in", 0.0)), int(pl.get("overlap_frames", 39))
    ws = [dict(w, start=float(w["start"]) + lead, end=float(w["end"]) + lead) for w in read_words(words_json)]
    p = max(1, min(int(part), len(parts)))
    pp = parts[p - 1]
    a_s, b_s, clip_s, frames = float(pp["start"]), float(pp["end"]), float(pp["seconds"]), int(pp["frames"])
    wave, sr = audio_parts(audio)
    if wave is None or not sr:
        raise ValueError("[LC H3 Line Cuts] The audio is empty.")
    wave = torch.as_tensor(wave, dtype=torch.float32)
    if wave.ndim == 1:
        wave = wave[None]
    if lead:
        wave = torch.cat([torch.zeros(wave.shape[0], int(round(lead * sr))), wave], dim=-1)
    a, b, n = int(round(a_s * sr)), int(round(b_s * sr)), int(math.ceil(clip_s * sr))
    piece = wave[:, a:min(b, a + n)]
    if piece.shape[-1] < n:
        piece = torch.cat([piece, torch.zeros(wave.shape[0], n - piece.shape[-1])], dim=-1)
    offset = 0.0 if p == 1 else ovl / FPS
    lines = [dict(c, start=c["start"] + lead, end=c["end"] + lead) for c in _cue_lines(timings)]
    story = prompts[p - 1] if isinstance(prompts, list) and p - 1 < len(prompts) and str(prompts[p - 1]).strip() else ""
    prompt = _add_tones(story, lines, a_s, offset) if story else _lines(ws, a_s, b_s, offset, speaker, lines)
    rows = " | ".join(f"{x['part']}: {x['start']:.2f}-{x['end']:.2f} s in a {x['seconds']:.2f} s clip" for x in parts)
    info = (f"Part {p} of {len(parts)}: {a_s:.2f} to {b_s:.2f} s of the recording, {frames} frames"
            + ("" if p == int(part) else f" (part {part} asked, the recording needs only {len(parts)})") + f". Parts: {rows}")
    return {"waveform": piece[None], "sample_rate": int(sr)}, frames, clip_s, prompt, len(parts), info


class LCH3LineCuts:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "part": ("INT", {"default": 1, "min": 1, "max": 400, "tooltip": "1 = the first clip (LC H3 Audio Sync). 2 and on = each LC H3 Extend, in order. Wire after_part instead and it counts itself."}),
                "max_seconds": ("FLOAT", {"default": 9.0, "min": 3.0, "max": 15.0, "step": 0.5, "tooltip": "Longest new video per part. Cuts land on a sentence end when one is in reach, else in a pause. 8 to 10 s holds best; 6 to 8 for low VRAM."}),
                "overlap": (list(OVERLAPS), {"default": "39 frames (1.6 s)", "tooltip": "The same overlap as your LC H3 Extend nodes."}),
                "speaker": ("STRING", {"default": "she", "tooltip": "Who says the lines in the prompt: she, he, the old man, Lisa..."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "The whole recording, the same one LC Transcribe heard. Not needed with sound_pipe."}),
                "words_json": ("STRING", {"forceInput": True, "tooltip": "LC Transcribe's words_json: every word's time. Not needed with sound_pipe."}),
                "timings": ("STRING", {"forceInput": True, "tooltip": "Optional: LC H3 Dialogue's cues (or LC Dialogue's timings). Each line's tone goes into the prompt (she says sadly, close to tears, ...) so the face acts what the voice does. With two or more voices, each line names its speaker."}),
                "lead_in": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 3.0, "step": 0.1, "tooltip": "Silence before the first word. Players and Bluetooth audio wake up late and clip the first word without it, and she gets a beat before she speaks."}),
                "sound_pipe": ("LC_SOUND_PIPE", {"tooltip": "LC Sound Pipe: the recording, its words, cues and plan in one wire. Wired, it replaces audio, words_json, timings, speaker, lead_in, max_seconds and overlap, so every part reads the same plan."}),
                "after_part": ("INT", {"forceInput": True, "tooltip": "The part number of the clip before this one (the previous Line Cuts' part output). Wired, this part counts itself: paste a section and it just works."}),
            },
        }

    RETURN_TYPES = ("AUDIO", "INT", "FLOAT", "STRING", "INT", "STRING", "BOOLEAN", "INT", "STRING")
    RETURN_NAMES = ("line", "length", "seconds", "prompt", "parts", "info", "needed", "part", "plan")
    OUTPUT_TOOLTIPS = ("This part's stretch of the recording, with silence to the end of its clip. Part 1: LC H3 Audio Sync's "
                       "audio (start_seconds 0). Part 2 and on: LC H3 Extend's line (speech_start 0).",
                       "This part's clip length in frames (part 1: the H3 Image to Video / latent length).",
                       "Part 2 and on: LC H3 Extend's seconds.",
                       "This part's timed lines (At 1.2 seconds, she says, \"...\") on this clip's own clock. With Moviemaker's "
                       "segments in the sound pipe: that segment, with each line's tone added.",
                       "How many parts the recording needs: that many clips in the chain.",
                       "Where every part starts and ends in the recording.",
                       "True when the recording needs this part. Wire it into an LC Boolean Switch (on_true = this part's Join, on_false = the clip before it): a short recording then skips the parts it doesn't need.",
                       "This part's number: wire it into the next Line Cuts' after_part.",
                       "Every part's cut as JSON: wire it into LC Vision Moviemaker's plan.")
    FUNCTION = "cut"
    CATEGORY = "LC AV/H3 Long Video"
    DESCRIPTION = ("Splits one recording over a chain of H3 clips (LC H3 Audio Sync, then LC H3 Extend) using LC Transcribe's word "
                   "times. Cuts land on sentence ends or pauses, never inside a word, so the lips follow the whole recording.")

    def cut(self, part, max_seconds, overlap, speaker, audio=None, words_json=None, timings=None, lead_in=0.6,
            sound_pipe=None, after_part=None):
        prompts = None
        if isinstance(sound_pipe, dict):
            audio, words_json = sound_pipe.get("audio"), sound_pipe.get("words_json")
            timings, speaker = sound_pipe.get("cues") or timings, sound_pipe.get("speaker") or speaker
            pl, prompts = sound_pipe.get("plan"), sound_pipe.get("prompts")
        else:
            pl = None
        if audio is None or not words_json:
            raise ValueError("[LC H3 Line Cuts] Wire a sound_pipe, or audio + words_json.")
        if not pl:
            pl = make_plan(words_json, max_seconds, overlap, lead_in, audio)
        want = int(after_part) + 1 if after_part is not None else int(part)
        line, frames, secs, prompt, n, info = cut_part(audio, words_json, want, pl, speaker, timings, prompts)
        print(f"[LC H3 Line Cuts] {info}")
        return {"ui": {"text": [info]},
                "result": (line, frames, secs, prompt, n, info, want <= n, want, json.dumps(pl))}


NODE_CLASS_MAPPINGS = {"LCH3LineCuts": LCH3LineCuts}
NODE_DISPLAY_NAME_MAPPINGS = {"LCH3LineCuts": "LC H3 Line Cuts 🎙"}
