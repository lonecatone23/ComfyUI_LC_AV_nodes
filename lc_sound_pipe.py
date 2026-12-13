"""
LC Sound Pipe / LC Sound Pipe Edit / LC Sound Pipe Out
------------------------------------------------------
One wire for a recording and everything known about its speech: the sound, every word's time, the timed lines, each
line's tone (LC H3 Dialogue's cues), who speaks, the lead-in and the Line Cuts plan (where every clip starts and ends).

Rules that keep it valid everywhere:
- every time in the pipe is on the pipe's own audio clock. A node that trims or pads the audio moves the times with
  it; level / clean-up nodes swap the audio and keep the rest (LC Sound Pipe Edit).
- lead_in is applied by the readers (Line Cuts, Moviemaker's plan), never baked into the audio.

On disk the pipe is LC Save Audio's file set (.flac + .txt + .srt + .cues.json); LC Load Audio reads it back.
"""

from __future__ import annotations

import json

from .lc_h3_line_cuts import OVERLAPS, make_plan, read_words

PIPE_TYPE = "LC_SOUND_PIPE"


def _secs(audio) -> float:
    try:
        w = audio["waveform"]
        return float(w.shape[-1]) / float(audio["sample_rate"])
    except Exception:
        return 0.0


def _prompts(segments_json):
    if not segments_json:
        return None
    try:
        data = json.loads(segments_json)
    except (TypeError, ValueError):
        return None
    return [str(s) for s in data] if isinstance(data, list) else None


class LCSoundPipe:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO", {"tooltip": "The whole recording (LC Load Audio, LC H3 Dialogue, your own)."}),
                "words_json": ("STRING", {"forceInput": True, "tooltip": "LC Transcribe's words_json: every word's time."}),
                "speaker": ("STRING", {"default": "she", "tooltip": "Who says the lines when there is one voice: she, he, the old man, Lisa..."}),
                "max_seconds": ("FLOAT", {"default": 8.0, "min": 3.0, "max": 15.0, "step": 0.5, "tooltip": "Longest new video per clip. 8 to 10 s holds best; 6 to 8 for low VRAM."}),
                "overlap": (list(OVERLAPS), {"default": "39 frames (1.6 s)", "tooltip": "The same overlap as your LC H3 Extend / Showrunner segments."}),
                "lead_in": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 3.0, "step": 0.1, "tooltip": "Silence before the first word, so players don't clip it and she gets a beat before she speaks."}),
            },
            "optional": {
                "transcript": ("STRING", {"forceInput": True, "tooltip": "Timed lines (LC Transcribe's transcript or LC Load Audio's). LC Vision Moviemaker reads them."}),
                "cues": ("STRING", {"forceInput": True, "tooltip": "LC H3 Dialogue's cues (or LC Load Audio's cues): each line's tone and speaker."}),
            },
        }

    RETURN_TYPES = (PIPE_TYPE, "STRING", "INT")
    RETURN_NAMES = ("sound_pipe", "plan", "parts")
    OUTPUT_TOOLTIPS = ("The recording, its words, cues and plan in one wire.",
                       "Every clip's cut as JSON: wire it into LC Vision Moviemaker's plan.",
                       "How many clips the recording needs.")
    FUNCTION = "pack"
    CATEGORY = "LC AV/pipe"
    DESCRIPTION = ("Packs a recording and its speech (word times, lines, tones, speaker) into one wire and works out where "
                   "every clip starts and ends once, so every lip sync section reads the same plan.")

    def pack(self, audio, words_json, speaker, max_seconds, overlap, lead_in, transcript=None, cues=None):
        read_words(words_json)
        pl = make_plan(words_json, max_seconds, overlap, lead_in, audio)
        pipe = {"_type": PIPE_TYPE, "audio": audio, "duration": _secs(audio), "words_json": words_json,
                "transcript": transcript or "", "cues": cues or "", "speaker": speaker, "lead_in": float(lead_in),
                "max_seconds": float(max_seconds), "overlap": overlap, "plan": pl, "prompts": None}
        n = len(pl["parts"])
        print(f"[LC Sound Pipe] {_secs(audio):.2f} s recording, {n} clip{'s' if n != 1 else ''} at up to {max_seconds:g} s.")
        return (pipe, json.dumps(pl), n)


class LCSoundPipeEdit:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"sound_pipe": (PIPE_TYPE, {"tooltip": "The sound pipe to change."})},
            "optional": {
                "audio": ("AUDIO", {"tooltip": "Same length and timing only (leveled, cleaned): every time in the pipe stays."}),
                "transcript": ("STRING", {"forceInput": True, "tooltip": "New timed lines."}),
                "cues": ("STRING", {"forceInput": True, "tooltip": "New cues (tones)."}),
                "segments_json": ("STRING", {"forceInput": True, "tooltip": "LC Vision Moviemaker's segments_json: one prompt per clip. Line Cuts then uses them (with each line's tone added) instead of plain timed lines."}),
            },
        }

    RETURN_TYPES = (PIPE_TYPE,)
    RETURN_NAMES = ("sound_pipe",)
    FUNCTION = "edit"
    CATEGORY = "LC AV/pipe"
    DESCRIPTION = "Changes only what you wire on a sound pipe: cleaned audio of the same length, lines, tones, or Moviemaker's prompts."

    def edit(self, sound_pipe, audio=None, transcript=None, cues=None, segments_json=None):
        out = dict(sound_pipe or {})
        if audio is not None:
            if abs(_secs(audio) - float(out.get("duration") or 0.0)) > 0.05:
                raise ValueError("[LC Sound Pipe Edit] The new audio is a different length: its word times would be wrong. "
                                 "Make a new LC Sound Pipe for it.")
            out["audio"] = audio
        if transcript:
            out["transcript"] = transcript
        if cues:
            out["cues"] = cues
        prompts = _prompts(segments_json)
        if prompts is not None:
            out["prompts"] = prompts
            n = len(out.get("plan", {}).get("parts", []))
            if n and len(prompts) != n:
                print(f"[LC Sound Pipe Edit] Moviemaker wrote {len(prompts)} segments for {n} clips: clips without one get plain timed lines.")
        return (out,)


class LCSoundPipeOut:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"sound_pipe": (PIPE_TYPE, {"tooltip": "The sound pipe to unpack."})}}

    RETURN_TYPES = (PIPE_TYPE, "AUDIO", "FLOAT", "STRING", "STRING", "STRING", "STRING", "FLOAT", "STRING", "INT")
    RETURN_NAMES = ("sound_pipe", "audio", "duration", "words_json", "transcript", "cues", "speaker", "lead_in", "plan", "parts")
    FUNCTION = "unpack"
    CATEGORY = "LC AV/pipe"
    DESCRIPTION = "Unpacks a sound pipe: the recording, its word times, lines, tones, speaker, lead-in and plan."

    def unpack(self, sound_pipe):
        p = sound_pipe or {}
        pl = p.get("plan") or {}
        return (p, p.get("audio"), float(p.get("duration") or 0.0), p.get("words_json") or "", p.get("transcript") or "",
                p.get("cues") or "", p.get("speaker") or "", float(p.get("lead_in") or 0.0), json.dumps(pl),
                len(pl.get("parts", [])))


NODE_CLASS_MAPPINGS = {"LCSoundPipe": LCSoundPipe, "LCSoundPipeEdit": LCSoundPipeEdit, "LCSoundPipeOut": LCSoundPipeOut}
NODE_DISPLAY_NAME_MAPPINGS = {"LCSoundPipe": "LC Sound Pipe 🔊", "LCSoundPipeEdit": "LC Sound Pipe Edit 🔊",
                              "LCSoundPipeOut": "LC Sound Pipe Out 🔊"}
