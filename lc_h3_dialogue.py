"""
LC H3 Dialogue (BETA): a spoken scene made with MiniMax H3, one take per line.

Script in LC Dialogue's format, one line each: [Name|tone] words. Every line is its own 512 x 512 H3 take with that
speaker's saved voice as <Audio 1> (only the sound is kept, the video is never decoded), sized to its words, then the
takes are trimmed and joined in order. Bench 12-05: the sound line names room sounds only (naming voices there makes
H3 invent speech) and each take is sized to its line (a fixed 5 s take fills the rest with made-up words).

Optional LC Vision model: fix_tones turns a short tag ("cheeky") into a voice-only delivery line (how the voice moves
through the line, which words it lands on); fix_text corrects spelling in the line's own language, writes numbers and
symbols out as spoken and drops what is not spoken (stage directions, emoji). Words, filler and mixed languages stay.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import uuid

import numpy as np
import torch

import comfy.samplers
from comfy_extras.nodes_audio import vae_decode_audio
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo

from .lc_h3_story import LINE_LEAD, LINE_TAIL, MIN_SECONDS, WORDS_PER_SECOND
from .lc_h3_voice import LANGUAGES
from .lc_loudness import cut_h3_tones, cut_lows, gain_to_lufs, limit

NODE_ID = "LCH3Dialogue"
NODE_DISPLAY_NAME = "LC H3 Dialogue 🎭 (BETA)"
VOICES_TYPE = "LC_VOICES"
VISION_TYPE = "LC_VISION_MODEL"
FPS = 24
SIZE = 512
LEAD_TAIL_S = 1.2  # room before and after the words (Showrunner rule: 0.6 s lead + 0.7 s tail)
MIN_S, MAX_S = 3.0, 15.0
GAP_S = 0.35
LINE_RE = re.compile(r"^\s*\[([^\]|]+)(?:\|([^\]]*))?\]\s*(.+?)\s*$")
TAGS = sorted({v[0] for v in LANGUAGES.values()})
# a line's volume follows the tone it is written with
_WHISPER = re.compile(r"whisper\w*|\bhushed\b|under (?:his|her|their|the|my|your) breath|sotto voce|sus+urr\w*|chuchot\w*|flüster\w*|"
                      r"耳语|低语|悄声|ささや|囁|ひそひそ|속삭", re.I)
_SHOUT = re.compile(r"\b(?:shout|yell|scream|holler|bellow|roar)(?:s|ed|ing)?\b|at the top of (?:his|her|their|the|my|your) (?:lungs|voice)|"
                    r"\bgrit(?:o|os|a|ando|ado)\b|\bcri(?:e|ant)\b|\bschrei\w*|大喊|喊叫|尖叫|怒吼|叫ん|叫び|怒鳴|외치|외침|소리치|고함", re.I)
# "not whispering", "holding back a scream": the word is there, the volume is not
_NOT_YET = re.compile(r"(?:\bnot|\bno|\bnever|\bwithout|n't|\babout to|\balmost|\bnearly|\bclose to|\bready to|\bwants? to|\bholding (?:back|in)|"
                      r"\bhoarse from|\bfrom)\s+(?:\w+\s+){0,2}$", re.I)
# only a part of the line ("a whisper on 'Me'", "rising to a shout"): the line as a whole stays at the normal volume
_PART = re.compile(r"\bthen\b|\bris(?:es|ing)\b|\bbuild(?:s|ing)\b|\bbreak(?:s|ing) into\b|\bturn(?:s|ing) into\b|\bends? (?:in|on|with)\b|\bon ['\"‘“]", re.I)


def _loud_kind(tone: str) -> str:
    """"whisper", "shout" or "" (normal) from the tone a line is written with."""
    tone = str(tone or "")
    said = [k for k, rx in (("whisper", _WHISPER), ("shout", _SHOUT))
            if any(not _NOT_YET.search(tone[:m.start()]) for m in rx.finditer(tone))]
    return said[0] if len(said) == 1 and not _PART.search(tone) else ""


_TAKES: dict = {}  # take key -> (waveform (1, n) float32, sample rate): a changed line redoes only itself


def _frames(words: str) -> int:
    n = len(words.split()) if not re.search(r"[぀-ヿ一-鿿가-힯]", words) else len(words) / 2.4
    sec = min(MAX_S, max(MIN_S, n / WORDS_PER_SECOND + LEAD_TAIL_S))
    return 17 * math.ceil((sec * FPS - 5) / 17) + 5


def _shot(spoken: float, lead: float, tail: float) -> tuple[float, int]:
    """The picture shot a cue needs: lead + the measured speech + tail, never under 3 s, rounded UP to H3's 17k + 5
    frame grid (rounding down would clip the tail)."""
    sec = max(MIN_SECONDS, lead + spoken + tail)
    frames = 17 * math.ceil((sec * FPS - 5) / 17) + 5
    return round(frames / FPS, 3), frames


def _too_long(words: str) -> bool:
    n = len(words.split())
    return n / WORDS_PER_SECOND + LEAD_TAIL_S > MAX_S


def _split_long(words: str) -> list[str]:
    """A line longer than one take: split at sentence ends (then commas), keeping each piece inside a take."""
    parts = [p for p in re.split(r"(?<=[.!?…。！？])\s+", words) if p]
    out, cur = [], ""
    for p in parts:
        test = (cur + " " + p).strip()
        if cur and _too_long(test):
            out.append(cur)
            cur = p
        else:
            cur = test
    if cur:
        out.append(cur)
    fixed = []
    for p in out:  # one sentence still too long: split at commas
        if _too_long(p) and "," in p:
            bits, cur = p.split(","), ""
            for b in bits:
                test = (cur + "," + b).strip(", ") if cur else b.strip()
                if cur and _too_long(test):
                    fixed.append(cur.strip() + ",")
                    cur = b.strip()
                else:
                    cur = test
            fixed.append(cur.strip())
        else:
            fixed.append(p)
    return fixed


def _language(words: str, fallback: str) -> str:
    if re.search(r"[぀-ヿ]", words):
        return "Japanese"
    if re.search(r"[가-힯]", words):
        return "Korean"
    if re.search(r"[一-鿿]", words):
        return "Chinese"
    if re.search(r"[Ѐ-ӿ]", words):
        return "Russian"
    if re.search(r"[֐-׿]", words):
        return "Hebrew"
    if re.search(r"[؀-ۿ]", words):
        return "Arabic"
    return fallback


PAUSE_RE = re.compile(r"\[\s*pause\s*:\s*(\d+(?:\.\d+)?)\s*(ms|s)?\s*\]", re.I)


def _pause_s(m) -> float:
    v = float(m.group(1))
    return v / 1000.0 if (m.group(2) or "").lower() == "ms" else v


def parse(script: str) -> list[dict]:
    """Lines in order: {"name", "tone", "line"} for speech, {"pause": seconds} for [pause:1.5] / [pause:400ms], on its
    own line or inside a line (the line is split there into two takes with the pause between)."""
    lines = []
    for k, raw in enumerate((script or "").splitlines(), 1):
        if not raw.strip() or raw.strip().startswith("#"):
            continue
        only = PAUSE_RE.fullmatch(raw.strip())
        if only:
            lines.append({"pause": _pause_s(only)})
            continue
        m = LINE_RE.match(raw)
        if not m or m.group(1).strip().lower().startswith("pause"):
            raise ValueError(f"[LC H3 Dialogue] Line {k} needs a speaker: [Name|tone] words, or a [pause:1.5]. "
                             f"Got: {raw.strip()[:80]}")
        name, tone, words = m.group(1).strip(), (m.group(2) or "").strip(), m.group(3).strip()
        pos = 0
        for pm in PAUSE_RE.finditer(words):
            piece = words[pos:pm.start()].strip()
            if piece:
                lines.append({"name": name, "tone": tone, "line": piece})
            lines.append({"pause": _pause_s(pm)})
            pos = pm.end()
        rest = words[pos:].strip()
        if rest:
            lines.append({"name": name, "tone": tone, "line": rest})
    if not any("line" in ln for ln in lines):
        raise ValueError("[LC H3 Dialogue] The script is empty. One line each: [Name|tone] words.")
    return lines


def _plain_speaker(m: dict) -> str:
    """Who is speaking, facts only: 'a 20-year-old woman with an American accent'. The voice's saved description can
    carry a mood ('a bubbly, upbeat college cheerleader'); in every line's prompt that mood fought the line's own tone
    (sad lines came out cheerful) and fix_tones copied it in. The voice clip already carries the personality."""
    sex = str(m.get("sex", "")).strip().lower()
    noun = {"female": "woman", "male": "man"}.get(sex, "")
    try:
        age = int(m.get("age"))
    except (TypeError, ValueError):
        age = 0
    if age and age < 18 and noun:
        noun = "girl" if noun == "woman" else "boy"
    if not noun:
        return m.get("speaker", "")  # a voice saved without the fields: keep what it has
    who = (f"a{'n' if str(age)[:1] == '8' or age in (11, 18) else ''} {age}-year-old {noun}" if age
           else f"a {noun}")
    accent = str(m.get("accent", "")).strip()
    if accent and accent.lower() not in ("native", "none"):
        who += f" with a{'n' if accent[:1].lower() in 'aeiou' else ''} {accent} accent"
    return who


def _voice_meta(name: str, file: str = "") -> dict:
    from .lc_dialogue import _find_voice, _voice_dirs
    from .lc_h3_refs import inside_comfy

    def _ok(f):  # only a voice file in ComfyUI's folders or a voice folder
        if not f or not os.path.isfile(f):
            return False
        real = os.path.realpath(f)
        return bool(inside_comfy(f)) or any(real.startswith(os.path.realpath(d) + os.sep) for d in _voice_dirs())

    p = file if _ok(file) else _find_voice(name)
    j = os.path.splitext(p)[0] + ".json" if p else ""
    if j and os.path.isfile(j):
        try:
            with open(j, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


# ---------------------------------------------------------------- LC Vision pass
SYSTEM_TONES = ("You help a voice actor. For each numbered line you get the speaker, a short tone tag and the words. Write "
                "the tone as ONE voice-only delivery line, 12 to 30 words: pace, pitch, warmth, laughs, sighs, pauses, and "
                "how the voice changes through the line, naming at most three exact words where it changes (in single "
                "quotes, copied from the line). Only what can be heard: never body actions, looks, gestures or props (no "
                "wink, smirk, nod, glance, shrug, lean, slide), even when the tag has them. Keep the tag's feeling.")
SYSTEM_TEXT = ("Also fix the words for speech, in the line's own language: correct spelling mistakes, write numbers, "
               "symbols, units and abbreviations out the way they are said, and remove what is not spoken (stage "
               "directions in brackets or asterisks, emoji, parentheticals). Never translate, never reword, never drop "
               "or add spoken words, keep filler words and keep every language exactly as mixed in the line.")
EXAMPLE = {"in": [{"n": 1, "speaker": "a playful bartender", "tag": "teasing, wiping the bar",
                   "line": "Honestly? Me. But I'm not on the menu, sweetie."}],
           "out": [{"n": 1, "line": "Honestly? Me. But I'm not on the menu, sweetie.", "language": "English",
                    "tone": "a quick teasing laugh on 'Honestly?', bright and flirty on 'Me', then a mock-serious, "
                            "sing-song 'sweetie'", "changed": ""}]}


def _vision_module(name: str):
    for key, mod in list(sys.modules.items()):
        if key.endswith(name) and mod is not None:
            return mod
    return None


VISION_BATCH = 6  # lines per LC Vision answer: 26 lines in one answer ran past the token budget and cut the JSON


def _ask_vision_batch(vm, gen, items: list[dict], fix_text: bool, seed: int) -> list[dict]:
    system = SYSTEM_TONES + (" " + SYSTEM_TEXT if fix_text else " Copy the words exactly as given.") + (
        " language = the language the line is spoken in, one of: " + ", ".join(TAGS) + " (the main one if mixed). "
        "changed = a few words on what you fixed in the words, empty if nothing. Answer JSON only: "
        '{"lines": [{"n", "line", "language", "tone", "changed"}]}, one entry per input line, same order.')
    user = ("Example input: " + json.dumps(EXAMPLE["in"], ensure_ascii=False) + "\nExample answer: " +
            json.dumps({"lines": EXAMPLE["out"]}, ensure_ascii=False) + "\n\nInput: " + json.dumps(items, ensure_ascii=False))
    if getattr(vm, "is_qwen3_family", False):
        user = "/no_think\n" + user
    # each answer line repeats the words and adds a 12-30 word tone: about 2.5 tokens a word, plus the JSON around it
    budget = sum(int(len(str(it.get("line", "")).split()) * 2.5) + 110 for it in items) + 80
    kw = dict(messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
              max_tokens=budget, temperature=0.4, top_p=0.9, repeat_penalty=1.05, seed=int(seed) % (2 ** 31))
    r = gen.generate_with_recovery(vm, **kw) if gen else vm.llm.create_chat_completion(**kw)
    text = (r["choices"][0].get("message", {}).get("content") or "").strip()
    text = text.split("</think>")[-1].strip()
    try:
        data = json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        data = json.loads(m.group(0)) if m else {}
    out = data.get("lines") if isinstance(data, dict) else None
    if not isinstance(out, list) or len(out) != len(items):
        raise ValueError(f"LC Vision answered {len(out) if isinstance(out, list) else 'no'} lines for {len(items)}")
    return out


def _ask_vision(vm, items: list[dict], fix_text: bool, seed: int) -> tuple[list[dict], list[str]]:
    """Every line's answer ({} for a line whose batch failed twice: it is used as written), and what failed."""
    gen = _vision_module("lc_vision_generate")
    out, failed = [], []
    try:
        for k in range(0, len(items), VISION_BATCH):
            chunk = items[k:k + VISION_BATCH]
            ans = None
            for attempt in range(2):
                try:
                    ans = _ask_vision_batch(vm, gen, chunk, fix_text, seed + k + attempt * 7919)
                    break
                except Exception as e:
                    err = e
            if ans is None:
                failed.append(f"lines {k + 1}-{k + len(chunk)} ({err})")
                ans = [{} for _ in chunk]
            out += ans
    finally:
        if gen:
            try:
                gen.release(vm)
            except Exception:
                pass
    return out, failed


def _words_kept(a: str, b: str) -> float:
    """Share of the original's words still in the fix: a fix that reworded the line is not used."""
    wa = re.findall(r"\w+", a.lower())
    wb = set(re.findall(r"\w+", b.lower()))
    return 1.0 if not wa else sum(w in wb for w in wa) / len(wa)


# ---------------------------------------------------------------- one take
def _prompt(desc: str, tone: str, words: str, language: str, room: str) -> str:
    who = desc.strip().rstrip(".") or "a character"
    delivery = f" spoken with the exact tone and line delivery: {tone.strip().rstrip('.')}" if tone.strip() else ""
    return ("subject_definitions:\n<Subject 1> is a character: " + who + ".\n\nsummary:\n[audio reference] A scene featuring "
            "<Subject 1> with high quality cinematic dialogue.\n\nretention_analysis:\n<Audio 1>: reference - its vocal timbre "
            "guides the vocal delivery of <Subject 1> without copying the original signal.\n\ndetailed_description:\n"
            "[Shot 1] a shot establishing <Subject 1>, talking to someone off camera. <Subject 1> says using <Audio 1> as "
            f"their vocal timbre reference: <d>[{language}] {words}</d>{delivery}.\n\noverall_soundscape:\n{room}\n\n"
            "non_diegetic_music:\nN/A")


def _model_key(obj) -> str:
    """A name for this very model, encoder or VAE. id() won't do: Python gives a freed model's id to the next one."""
    if obj is None:
        return ""
    tag = obj.__dict__.get("_lc_take_stamp") if hasattr(obj, "__dict__") else None
    if not tag:
        tag = uuid.uuid4().hex
        try:
            obj._lc_take_stamp = tag
        except AttributeError:
            pass  # can't be marked: its takes are made again each time
    return f"{tag}:{getattr(obj, 'patches_uuid', '')}"


def _render(p: dict, model, voice, prompt: str, frames: int, seed: int):
    from comfy_extras import nodes_custom_sampler as cs

    out = MiniMaxH3ReferenceToVideo.execute(p["fl2va_clip"], prompt, SIZE, SIZE, frames, "match", p["video_vae"],
                                            p["audio_vae"], ref_audios={"ref_audio_0": voice})
    positive, latent = (out.args if hasattr(out, "args") else out)[:2]
    guider = cs.Guider_Basic(model)
    guider.set_conds(positive)
    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), p.get("scheduler") or "simple",
                                             int(p.get("total_steps") or 8)).cpu()
    res = cs.SamplerCustomAdvanced.execute(cs.Noise_RandomNoise(seed), guider,
                                           comfy.samplers.sampler_object(p.get("sampler_name") or "res_multistep"), sigmas, latent)
    samples = (res.args if hasattr(res, "args") else res)[0]
    lat = samples["samples"]
    audio_lat = lat.unbind()[1] if getattr(lat, "is_nested", False) else lat
    audio = vae_decode_audio(p["audio_vae"], {"samples": audio_lat})
    w = audio["waveform"][0].float().cpu().numpy()
    return w.mean(axis=0, keepdims=True).astype(np.float32), int(audio["sample_rate"])  # voices are mono


def _trim(w: np.ndarray, sr: int, lead=0.1, tail=0.2, floor_db=-30.0) -> np.ndarray:
    x = w[0]
    hop = max(1, int(sr * 0.01))
    n = len(x) // hop
    if n == 0:
        return w
    rms = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-12)
    loud = np.nonzero(20 * np.log10(rms / (rms.max() + 1e-12)) > floor_db)[0]
    if len(loud) == 0:
        return w
    a = max(0, loud[0] * hop - int(lead * sr))
    b = min(len(x), (loud[-1] + 1) * hop + int(tail * sr))
    return w[:, a:b]


def _quiet(w: np.ndarray, sr: int, floor_db=-30.0) -> np.ndarray:
    """The take's room tone: every 10 ms stretch more than floor_db under its loudest, joined (edges skipped)."""
    x = w[0]
    hop = max(1, int(sr * 0.01))
    n = len(x) // hop
    if n < 10:
        return np.zeros(0, np.float32)
    rms = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms / (rms.max() + 1e-12))
    quiet = db < floor_db - 6.0  # a margin under the trim floor keeps breaths and word tails out
    quiet[:3] = quiet[-3:] = False  # the decoder's first and last frames click
    idx = np.nonzero(quiet)[0]
    if len(idx) == 0:
        return np.zeros(0, np.float32)
    return np.concatenate([x[i * hop:(i + 1) * hop] for i in idx]).astype(np.float32)


def _room_bed(pool: np.ndarray, n: int, sr: int, rng) -> np.ndarray:
    """n samples of room tone looped from pool with short crossfades; silence when there is too little of it."""
    if n <= 0:
        return np.zeros((1, 0), np.float32)
    if len(pool) < int(0.25 * sr):
        return np.zeros((1, n), np.float32)
    fade = int(0.03 * sr)
    seg = max(fade * 4, min(len(pool), int(0.6 * sr)))
    out = np.zeros(n + seg, np.float32)
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    pos = 0
    while pos < n:
        a = int(rng.integers(0, len(pool) - seg + 1))
        piece = pool[a:a + seg].copy()
        piece[:fade] *= ramp
        piece[-fade:] *= ramp[::-1]
        out[pos:pos + seg] += piece
        pos += seg - fade
    bed = out[:n]
    edge = min(fade, n // 2)
    if edge:
        bed[:edge] *= ramp[:edge] if edge == fade else np.linspace(0, 1, edge, dtype=np.float32)
        bed[n - edge:] *= (ramp[:edge] if edge == fade else np.linspace(0, 1, edge, dtype=np.float32))[::-1]
    return bed[None]


def _voice_key(voice) -> str:
    wf = voice["waveform"]
    return hashlib.sha1(wf.float().cpu().numpy().tobytes()[:2_000_000]).hexdigest()[:12] + f"{voice['sample_rate']}"


def _stamp(s: float) -> str:
    return f"{int(s // 60)}:{s % 60:05.2f}"


class LCH3Dialogue:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The MiniMax H3 model (FL2VA), with the turbo LoRA and sigma shift if you use them. "
                                               "Takes are rendered at 512 x 512: only the sound is kept."}),
                "clip": ("CLIP", {"tooltip": "The H3 text encoder (Qwen3-VL)."}),
                "video_vae": ("VAE", {"tooltip": "The H3 video VAE."}),
                "audio_vae": ("VAE", {"tooltip": "The H3 audio VAE."}),
                "voices": (VOICES_TYPE, {"tooltip": "The cast from LC Load Voice 🎙️ (chain one per speaker). A speaker's name in "
                                                    "the script must match a voice_name here."}),
                "script": ("STRING", {"multiline": True, "default": "[Brett|smooth and confident] Evening. What's good here?\n"
                                      "[Tara|playful and teasing, a little laugh] Honestly? Me. But I'm not on the menu, sweetie.",
                                      "tooltip": "One line each: [Name|tone] words. [pause:1.5] (or [pause:400ms]) on its own line or inside a "
                                                 "line adds silence there. The tone is how it sounds, not what they do: "
                                                 "'a quick laugh, then bright and flirty on Me' beats 'cheeky, wiping the bar'. "
                                                 "Lines too long for one take (about 15 s) are split at sentence ends."}),
                "seed": ("INT", {"default": 941, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": "fixed",
                                 "tooltip": "Line n uses seed + n - 1. A changed line is made again, the others come back "
                                            "from memory. Change the seed to make every line again."}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100, "tooltip": "8 with the turbo LoRA."}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"default": "res_multistep"}),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "simple"}),
            },
            "optional": {
                "vision": (VISION_TYPE, {"tooltip": "LC Vision Loader 🔭: lets fix_tones and fix_text work. One short answer per "
                                                    "scene. Not wired: the script is used as written."}),
                "fix_tones": ("BOOLEAN", {"default": True, "tooltip": "Requires LC Vision. Turns each short tone tag into a voice-only "
                                                                     "delivery line (how the voice moves, which words it lands "
                                                                     "on). Clearly more alive in tests. Body actions are dropped."}),
                "fix_text": ("BOOLEAN", {"default": True, "tooltip": "Requires LC Vision. Fixes spelling in each line's own language, "
                                                                    "writes numbers and symbols out as spoken, removes stage "
                                                                    "directions and emoji. Never translates or rewords; filler "
                                                                    "words and mixed languages stay."}),
                "room": ("STRING", {"default": "quiet indoor room tone.", "tooltip": "What can be heard around them: room tone, a "
                                    "glass set down, rain on a window. Never name voices or speech here: it makes H3 invent words."}),
                "gap": ("FLOAT", {"default": GAP_S, "min": 0.0, "max": 3.0, "step": 0.05, "tooltip": "Silence between lines, "
                                  "seconds. A [pause:1.5] in the script takes its place there."}),
                "lead": ("FLOAT", {"default": LINE_LEAD, "min": 0.0, "max": 3.0, "step": 0.05, "tooltip": "Cue sheet only: "
                                   "seconds of picture before the voice starts in its shot. Lock the voice there, with "
                                   "nothing after it: H3 fills the rest of the shot."}),
                "tail": ("FLOAT", {"default": LINE_TAIL, "min": 0.0, "max": 3.0, "step": 0.05, "tooltip": "Cue sheet only: "
                                   "seconds of picture after the voice ends. Shots never go under 3 s."}),
                "level": ("BOOLEAN", {"default": True, "tooltip": "Sets each line's volume from its tone: normal lines "
                                      "match, whispers sit under them (whisper_db), shouts over them (shout_db). The scene "
                                      "then goes to level_lufs with a peak limiter. Off = H3's own volume."}),
                "level_lufs": ("FLOAT", {"default": -16.0, "min": -36.0, "max": -6.0, "step": 0.5,
                                         "tooltip": "-16 for online video. -23 for broadcast."}),
                "room_fill": ("BOOLEAN", {"default": True, "tooltip": "Fills the gaps and pauses with room tone taken from the "
                                          "takes, so the room does not drop to dead silence between lines. Scene only: the "
                                          "clips stay as they are."}),
                "whisper_db": ("FLOAT", {"default": -8.0, "min": -20.0, "max": 0.0, "step": 0.5,
                                         "tooltip": "With level on: how far a whispered line sits under the normal ones. A "
                                                    "line is a whisper when its tone says so ([Name|a quiet whisper])."}),
                "shout_db": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 12.0, "step": 0.5,
                                       "tooltip": "With level on: how far a shouted line sits over the normal ones. A line is "
                                                  "a shout when its tone says shouting, yelling or screaming."}),
            },
        }

    RETURN_TYPES = ("AUDIO", "AUDIO", "STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("audio", "clips", "script", "transcript", "cues", "info", "prompts")
    OUTPUT_IS_LIST = (False, True, False, False, False, False, False)
    OUTPUT_TOOLTIPS = ("The scene: every line in order with its gaps and pauses, mono. One file.",
                       "Every take on its own, trimmed, in order (a list: the next node runs once per clip, e.g. LC Save "
                       "Audio saves cue_001, cue_002 ...).",
                       "The script as made (after fix_tones / fix_text). Paste it back into script to keep or edit it.",
                       "One line per take with its time: 0:01.20 - 0:03.40  Name: words. LC Save Audio's transcript format.",
                       "The cue sheet (JSON): per take the speaker, words, start and measured seconds, and the picture "
                       "shot it needs (voice_at, shot_seconds, shot_frames), plus the total. For building a timeline "
                       "around the real speech.",
                       "Per take: seconds spoken, frames, seed, what was fixed, which takes came from memory.",
                       "The exact H3 prompt each take was rendered with (the <d> dialogue line included), one block per "
                       "take. For checking or copying into your own H3 prompt.")
    FUNCTION = "make"
    CATEGORY = "LC AV/voice"
    DESCRIPTION = ("A spoken scene from a script, one MiniMax H3 take per line with each speaker's saved voice, joined in order. "
                   "Wire an LC Vision model to have short tone tags written out as delivery lines and the words cleaned up "
                   "for speech.")

    def make(self, model, clip, video_vae, audio_vae, voices, script, seed, steps=8, sampler_name="res_multistep",
             scheduler="simple", vision=None, fix_tones=True, fix_text=True, room="quiet indoor room tone.",
             gap=GAP_S, lead=LINE_LEAD, tail=LINE_TAIL, level=True, level_lufs=-16.0, room_fill=True,
             whisper_db=-8.0, shout_db=7.0):
        p = {"fl2va_clip": clip, "video_vae": video_vae, "audio_vae": audio_vae, "total_steps": int(steps),
             "sampler_name": sampler_name, "scheduler": scheduler}
        room = (room or "").strip() or "quiet indoor room tone."
        if re.search(r"\b(voice|voices|speak|speaks|speech|talk|talking|says|dialogue|nobody)\b", room, re.I):
            print("[LC H3 Dialogue] room names speech: H3 tends to invent words then. Name only sounds (room tone, rain).")

        cast = {k.lower(): v for k, v in (voices or {}).items()}
        items_all = parse(script)
        lines = [ln for ln in items_all if "line" in ln]
        unknown = sorted({ln["name"] for ln in lines if ln["name"].lower() not in cast})
        if unknown:
            have = ", ".join(v.get("name", k) for k, v in cast.items()) or "none"
            raise ValueError(f"[LC H3 Dialogue] No voice for {', '.join(unknown)}. Cast on the voices wire: {have}.")
        meta = {k: _voice_meta(v.get("name", k), v.get("file", "")) for k, v in cast.items()}
        for ln in lines:
            m = meta[ln["name"].lower()]
            ln["desc"] = _plain_speaker(m)
            ln["language"] = _language(ln["line"], m.get("language", "English") if m.get("language") in TAGS else "English")
            ln["changed"] = ""
            ln["loud"] = _loud_kind(ln["tone"])  # from the tone as written, before fix_tones rewords it

        notes = []
        if vision is not None and (fix_tones or fix_text):
            items = [{"n": i + 1, "speaker": ln["desc"] or ln["name"], "tag": ln["tone"], "line": ln["line"]}
                     for i, ln in enumerate(lines)]
            try:
                ans, failed = _ask_vision(vision, items, fix_text, seed)
                for f in failed:
                    notes.append(f"LC Vision pass skipped {f}; those lines were used as written")
                    print(f"[LC H3 Dialogue] LC Vision pass skipped {f}")
                for ln, a in zip(lines, ans):
                    if fix_tones and str(a.get("tone", "")).strip():
                        ln["tone"] = str(a["tone"]).strip()
                    if fix_text and str(a.get("line", "")).strip():
                        new = str(a["line"]).strip()
                        if new != ln["line"]:
                            if _words_kept(ln["line"], new) >= 0.6:
                                ln["line"], ln["changed"] = new, str(a.get("changed", "")).strip() or "fixed"
                            else:
                                notes.append(f"kept {ln['name']}'s words as written (the fix reworded them)")
                    if str(a.get("language", "")) in TAGS:
                        ln["language"] = str(a["language"])
            except Exception as e:
                notes.append(f"LC Vision pass skipped ({e}); the script was used as written")
                print(f"[LC H3 Dialogue] LC Vision pass skipped: {e}")

        # the run in order: ("take", line, words) and ("pause", seconds); a pause stands in for the gap where it sits
        run = []
        for it in items_all:
            if "pause" in it:
                run.append(("pause", it["pause"], None))
            else:
                for piece in (_split_long(it["line"]) if _too_long(it["line"]) else [it["line"]]):
                    run.append(("take", it, piece))
        n_takes = sum(1 for r in run if r[0] == "take")

        import comfy.utils
        pbar = comfy.utils.ProgressBar(n_takes)
        mid = [_model_key(model)] + [_model_key(p.get(k)) for k in ("fl2va_clip", "video_vae", "audio_vae")]
        sr_out, parts, clips, rows, info, cues, prompts = None, [], [], [], [], [], []
        levels, pool = [], []
        t, k, after_take = 0.0, 0, False
        pending_pause = None
        for kind, ln, words in run:
            if kind == "pause":
                pending_pause = (pending_pause or 0.0) + float(ln)
                continue
            voice = cast[ln["name"].lower()]["audio"]
            frames = _frames(words)
            s = int(seed) + k
            prompt = _prompt(ln["desc"], ln["tone"], words, ln["language"], room)
            prompts.append(f"--- take {k + 1}: {ln['name']} ---\n{prompt}")
            key = hashlib.sha1(json.dumps([prompt, frames, s, mid, _voice_key(voice),
                                           p.get("total_steps"), p.get("sampler_name"), p.get("scheduler")]).encode()).hexdigest()
            cached = key in _TAKES
            if cached:
                w, sr = _TAKES[key]
            else:
                w, sr = _render(p, model, voice, prompt, frames, s)
                _TAKES[key] = (w, sr)
                while len(_TAKES) > 96:
                    _TAKES.pop(next(iter(_TAKES)))
            pbar.update(1)
            w = raw = cut_h3_tones(w, sr)
            w = _trim(w, sr)
            if ln["loud"] == "whisper" and w.shape[1]:
                w = cut_lows(w, sr)
            g_db = 0.0
            if level and w.shape[1]:
                step = {"whisper": float(whisper_db), "shout": float(shout_db)}.get(ln["loud"], 0.0)
                g_db = gain_to_lufs(w, sr, float(level_lufs) + step)
                w = w * np.float32(10 ** (g_db / 20.0))
                levels.append(f"{ln['loud']} {step:+g} dB" if ln["loud"] else "normal")
            if room_fill:
                pool.append(_quiet(raw, sr) * 10 ** (g_db / 20.0))
            if sr_out is None:
                sr_out = sr
            space = pending_pause if pending_pause is not None else (float(gap) if after_take else 0.0)
            if space > 0:
                parts.append(("gap", int(round(space * sr_out))))
                t += space
            pending_pause, after_take = None, True
            parts.append(w)
            dur = w.shape[1] / sr
            clips.append(w)
            rows.append(f"{_stamp(t)} - {_stamp(t + dur)}  {ln['name']}: {words}")
            shot_s, shot_f = _shot(dur, float(lead), float(tail))
            cues.append({"n": k + 1, "name": ln["name"], "words": words, "tone": ln["tone"], "language": ln["language"],
                         "start": round(t, 3), "seconds": round(dur, 3), "voice_at": round(float(lead), 3),
                         "shot_seconds": shot_s, "shot_frames": shot_f, "seed": s})
            info.append(f"{k + 1}. {ln['name']} ({ln['language']}) {dur:.2f} s spoken (shot {shot_s:g} s), {frames} frames, seed {s}"
                        + (", from memory" if cached else "") + (f", fixed: {ln['changed']}" if ln["changed"] else ""))
            t += dur
            k += 1
        if pending_pause:  # a pause at the very end: the track keeps it
            parts.append(("gap", int(round(pending_pause * sr_out))))
            t += pending_pause

        if level and levels:
            # one volume change for the whole scene, then the peaks. Shouts push the scene up, so it comes down as one;
            # it never goes up: a scene of only whispers stays quiet
            scene_db = min(0.0, gain_to_lufs(np.concatenate(clips, axis=1), sr_out, float(level_lufs)))
            done = [limit(c * np.float32(10 ** (scene_db / 20.0)), sr_out, -1.0)[0] if c.shape[1] else c for c in clips]
            left = iter(done)
            parts = [x if isinstance(x, tuple) else next(left) for x in parts]
            clips, pool = done, [q * np.float32(10 ** (scene_db / 20.0)) for q in pool]
        bed_pool = np.concatenate(pool) if pool else np.zeros(0, np.float32)
        rng = np.random.default_rng(int(seed))
        filled = room_fill and len(bed_pool) >= int(0.25 * (sr_out or 1))
        wave = np.concatenate([(_room_bed(bed_pool, x[1], sr_out, rng) if filled else np.zeros((1, x[1]), np.float32))
                               if isinstance(x, tuple) else x for x in parts], axis=1)
        if level and levels:
            notes.append(f"Volume by tone, scene at {float(level_lufs):g} LUFS: " + ", ".join(levels))
        if room_fill:
            notes.append(f"Gaps filled with room tone ({len(bed_pool) / (sr_out or 1):.1f} s gathered from the takes)." if filled
                         else "Too little room tone in the takes: gaps left silent.")
        peak = float(np.abs(wave).max()) or 1.0
        gain = 0.98 / peak if peak > 0.98 else 1.0
        audio = {"waveform": torch.from_numpy(wave * gain).unsqueeze(0), "sample_rate": sr_out}
        clip_list = [{"waveform": torch.from_numpy(c * gain).unsqueeze(0), "sample_rate": sr_out} for c in clips]
        used = []
        for it in items_all:
            if "pause" in it:
                used.append(f"[pause:{it['pause']:g}]")
            else:
                used.append(f"[{it['name']}|{it['tone']}] {it['line']}")
        text = "\n".join(info + ([""] + notes if notes else []) + [f"\n{n_takes} takes, {t:.1f} s"])
        cue_sheet = json.dumps({"seconds": round(t, 3), "cues": cues}, ensure_ascii=False, indent=1)
        return {"ui": {"text": [text]},
                "result": (audio, clip_list, "\n".join(used), "\n".join(rows), cue_sheet, text, "\n\n".join(prompts))}


NODE_CLASS_MAPPINGS = {NODE_ID: LCH3Dialogue}
NODE_DISPLAY_NAME_MAPPINGS = {NODE_ID: NODE_DISPLAY_NAME}
