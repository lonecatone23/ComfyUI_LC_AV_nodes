"""
LC H3 Make (BETA, working name): the engine for LC H3 Story in one node. It builds the next shot (LC H3 Segment),
samples it (the same Basic Guider + Basic Scheduler + Sampler Custom Advanced the workflows used) and saves it
(LC H3 Segment Save: the takes, the tail the next shot starts from, the joined movie).

The model, VAEs, size, steps and sampler come in on one LC MiniMax H3 Pipe V2; every shot gets a random seed (saved
with its take). make: all remaining chains
shot after shot like the Segment did (Stop ends it); the Story board's ↻ points it at one shot.
"""
from __future__ import annotations

import json
import os
import random

import comfy.samplers
from comfy_execution.graph import ExecutionBlocker

from . import lc_h3_background as _background
from .lc_h3_refs import REFS_TYPE
from .lc_load_video import _view_info
from .lc_h3_segment import (MAKING, PLAN_TYPE, LCH3Segment, LCH3SegmentSave, _is_done, _locked, _seg_path, _warn_ui, left_out_words, note_first_size,
                            project_dir)
from .lc_h3_story import changed_since_made

NODE_ID = "LCH3Make"
NODE_DISPLAY_NAME = "LC H3 Make (BETA) 🎥"
PIPE_TYPE_V2 = "LC_H3_PIPE_V2"
MAX_SEED = 2 ** 53 - 1  # the biggest number a browser holds exactly: a take's seed can be typed back into fixed_seed


_LORA_CACHE: dict = {}  # (path, date, size) -> state dict: the next shot with the same LoRA doesn't read the file again


def _lora_path(name: str) -> str:
    """The file for a LoRA name, written with either slash (a project from another computer)."""
    import folder_paths

    for n in dict.fromkeys((name, name.replace("\\", "/"), name.replace("/", "\\"))):
        path = folder_paths.get_full_path("loras", n)
        if path:
            return path
    return ""


def _patch_count(model) -> int:
    return sum(len(v) for v in (getattr(model, "patches", None) or {}).values())


def with_shot_loras(model, loras: list, left_out: list | None = None, used: list | None = None):
    """The pipe's model (base LoRAs already on it) plus this shot's own LoRAs, on a patched copy: the base model is
    left as it is, so the next shot starts without them. used / left_out: filled with what went on and what didn't."""
    if not loras:
        return model
    import comfy.sd
    import comfy.utils

    def skip(x, why):
        print(f"[LC H3] Make: ⚠️ LoRA {x['lora']} {why}: this shot is made without it.")
        if left_out is not None:
            left_out.append({"k": "lora", "n": x["lora"], "why": why})

    for x in loras:
        path = _lora_path(x["lora"])
        if not path:
            skip(x, "isn't in models/loras")
            continue
        key = (path, os.path.getmtime(path), os.path.getsize(path))  # trained again under the same name: read again
        sd = _LORA_CACHE.get(key)
        if sd is None:
            sd = comfy.utils.load_torch_file(path, safe_load=True)
            while len(_LORA_CACHE) >= 3:
                _LORA_CACHE.pop(next(iter(_LORA_CACHE)))
            _LORA_CACHE[key] = sd
        patched, _ = comfy.sd.load_lora_for_models(model, None, sd, float(x["strength"]), 0)
        if _patch_count(patched) <= _patch_count(model):  # nothing in it matches: a LoRA for another model
            skip(x, "doesn't fit this model")
            continue
        model = patched
        if used is not None:
            used.append({"k": "lora", "n": x["lora"], "s": float(x["strength"])})
        print(f"[LC H3] Make: shot LoRA {x['lora']} at {float(x['strength']):g}")
    return model


class LCH3Make:
    @classmethod
    def INPUT_TYPES(cls):
        seg = LCH3Segment.INPUT_TYPES()
        req, opt = seg["required"], seg["optional"]
        return {
            "required": {
                "plan": (PLAN_TYPE, {"tooltip": "From LC H3 Story 🎬."}),
                "pipe": (PIPE_TYPE_V2, {"tooltip": "LC MiniMax H3 Pipe V2 with the H3 model (fl2va_model), its text encoder, the video "
                                                   "and audio VAEs, width / height, steps, sampler and scheduler. The seed is random "
                                                   "for every shot and every redo (saved with the take)."}),
                "make": opt["make"],
                "index": req["index"],
                "crf": ("INT", {"default": 16, "min": 0, "max": 40, "tooltip": "mp4 quality. Lower = better and bigger. 16 is close to lossless."}),
            },
            "optional": {
                "refs": (REFS_TYPE, {"tooltip": "From LC H3 Story 🎬: the cast and place pictures."}),
                "redo_after": opt["redo_after"],
                "refs_on": opt["refs_on"],
                "hold_scene": opt["hold_scene"],
                "memory": req["memory"],
                "memory_gap": req["memory_gap"],
                "color_match": req["color_match"],
                "carry_on_line": req["carry_on_line"],
                "prompt_format": opt["prompt_format"],
                "fixed_seed": ("INT", {"default": 0, "min": 0, "max": MAX_SEED,
                                       "tooltip": "0 = a new random seed for every shot and every redo. Any other number: every shot uses "
                                                  "it, redos too, so you can change one thing and compare. A take's seed is in Make's info."}),
                "background": ("BOOLEAN", {"default": False, "tooltip": "Runs each place's own sound (rain, waves, a room) under all of its shots, recorded lines 🎙 included. "
                                           "The sound comes from the place's shots without a line, so a place needs one. No shot is made again."}),
                "background_volume": ("FLOAT", {"default": _background.VOLUME_DB, "min": -50.0, "max": -10.0, "step": 1.0,
                                                "tooltip": "How far the background sits under the voices, in dB. -30 = soft but there, "
                                                           "-27 = clearly heard. A new number only joins the movie again."}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ("STRING", "AUDIO", "STRING")
    RETURN_NAMES = ("video", "audio", "info")
    OUTPUT_TOOLTIPS = ("The finished movie, every shot joined. Sent once the last shot is made, so the nodes after it (post processing, save) run once at the end.", "This shot's sound.",
                       "What was made and saved, the face match and how smooth each join is.")
    FUNCTION = "make_shot"
    OUTPUT_NODE = True
    CATEGORY = "LC AV/H3 Long Video"
    DESCRIPTION = ("Makes the shots of an LC H3 Story: builds the next one, samples it and saves it (takes, the tail the next "
                   "shot starts from, the joined movie). make: all remaining chains every shot not made yet.")

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")  # the next shot depends on what is saved on disk, never on the inputs alone

    def make_shot(self, *args, **kwargs):
        try:
            return self._make_shot(*args, **kwargs)
        finally:
            MAKING.clear()

    def _make_shot(self, plan, pipe, make, index, crf, refs=None, redo_after="this + the CONTINUE ones after it", refs_on="cuts only",
                  hold_scene=True, memory="clip", memory_gap=5.0, color_match=0.5, carry_on_line=True,
                  prompt_format="sections (H3 trained)", fixed_seed=0, background=False, background_volume=_background.VOLUME_DB, prompt=None, extra_pnginfo=None):
        p = pipe if isinstance(pipe, dict) else {}
        need = {"fl2va_model": "the H3 model", "fl2va_clip": "the H3 text encoder", "video_vae": "the video VAE", "audio_vae": "the audio VAE"}
        missing = [v for k, v in need.items() if p.get(k) is None]
        if missing:
            raise ValueError(f"[LC H3] Make: the pipe has no {', '.join(missing)}. Wire them into the LC MiniMax H3 Pipe V2.")
        if plan.get("missing_refmods"):  # a shot made without it is of somebody else
            raise ValueError("[LC H3] Make stopped before using the GPU:\n" + "\n".join(plan["missing_refmods"]))
        model = p["fl2va_model"]
        width, height = int(p.get("width") or 960), int(p.get("height") or 544)
        steps = int(p.get("total_steps") or 8)
        sampler_name = p.get("sampler_name") or "res_multistep"
        scheduler = p.get("scheduler") or "simple"
        fixed_seed = int(fixed_seed or 0)
        seed = fixed_seed or random.randrange(1, MAX_SEED)  # every shot and every redo gets its own (saved with the take)

        # all remaining with every shot made: the shots edited since they were made are made again (Run = "make my
        # changes"), one after another; nothing edited: the finished movie is shown
        more = []
        # the size this Run makes at, written before anything is checked: shots made at another size count as changed
        note_first_size(project_dir(plan.get("project", "")), width, height)
        _background.set_for(project_dir(plan.get("project", "")), background, background_volume)
        if make == "all remaining":
            folder = project_dir(plan.get("project", ""))
            shots = plan.get("shots") or []
            if shots and all(_is_done(folder, k) for k in range(1, len(shots) + 1)):
                with open(os.path.join(folder, "plan.json"), encoding="utf-8") as f:
                    disk = json.load(f)
                edited = sorted(changed_since_made(folder, disk) - _locked(folder))
                if not edited:
                    movie = os.path.join(folder, f"{os.path.basename(folder)}.mp4")
                    msg = (f"🎬 Every shot of {plan.get('project')} is made, and none was changed since. Edit a shot (its tile "
                           "on the Story turns ✏️) and Run to make it again, or ↻ a tile.")
                    from . import lc_h3_takes as takes

                    if not takes.movie_is_current(folder, disk):  # shots moved or removed, or another background
                        try:
                            takes.join_movie(folder, crf, extra_pnginfo)
                            msg += "\n🎬 The movie was joined again: the order, the shots or the background sound had changed."
                        except (ValueError, OSError) as exc:
                            msg += f"\n⚠️ {exc}"
                    print(f"[LC H3] Make: {msg}")
                    return {"ui": {"text": [msg]}, "result": (movie if os.path.exists(movie) else "", None, msg)}
                make, index, more = "redo", edited[0], edited[1:]
                print(f"[LC H3] Make: shots changed since made: segment {', '.join(map(str, edited))}. Making segment {index} again.")
            elif shots:
                # shots still to make (new ones, or the keep-rolling ones a redo set aside): the edited ones that are
                # made stay on the list, so the chain comes back for them once the rest is made
                with open(os.path.join(folder, "plan.json"), encoding="utf-8") as f:
                    disk = json.load(f)
                more = sorted(changed_since_made(folder, disk) - _locked(folder))

        elif make == "next segment":  # nothing left to make, but a shot was moved or removed: the movie is joined again
            from . import lc_h3_takes as takes

            folder = project_dir(plan.get("project", ""))
            shots = plan.get("shots") or []
            if shots and all(_is_done(folder, k) for k in range(1, len(shots) + 1)):
                with open(os.path.join(folder, "plan.json"), encoding="utf-8") as f:
                    disk = json.load(f)
                if not takes.movie_is_current(folder, disk):
                    try:
                        movie = takes.join_movie(folder, crf, extra_pnginfo)
                        msg = "🎬 The movie was joined again: the order, the shots or the background sound had changed."
                    except (ValueError, OSError) as exc:
                        movie, msg = "", f"⚠️ {exc}"
                    print(f"[LC H3] Make: {msg}")
                    return {"ui": {"text": [msg]}, "result": (movie, None, msg)}

        maker = LCH3Segment()
        maker.making = more  # says which shot this is, before the GPU starts
        maker.keep_seed = bool(fixed_seed)  # a redo reseeds a repeated seed; with fixed_seed the repeat is the point
        built = maker.build(plan, p["fl2va_clip"], p["video_vae"], p["audio_vae"], index, width, height, seed, carry_on_line,
                            color_match, memory, memory_gap, None, None, prompt_format, redo_after, refs, refs_on, make, hold_scene)
        res = built["result"] if isinstance(built, dict) else built
        seg_text = (built.get("ui", {}).get("text") or [""])[0] if isinstance(built, dict) else ""
        if isinstance(res[0], ExecutionBlocker):  # every shot is made: nothing to do
            msg = res[4]
            return {"ui": {"text": [msg]}, "result": ("", None, msg)}
        positive, latent, seed, segment, info, _prompt = res
        bench = os.environ.get("LC_H3_BENCH_SEEDS")  # benches only: a json list, segment n gets seed n (fair A/B runs)
        if bench and segment.get("index"):
            with open(bench, encoding="utf-8") as f:
                seeds = json.load(f)
            if int(segment["index"]) <= len(seeds):
                seed = int(seeds[int(segment["index"]) - 1])
                segment["seed"] = seed  # saved with the take

        from comfy_extras import nodes_custom_sampler as cs

        shot = (plan.get("shots") or [{}])[segment["index"] - 1] if segment.get("index") else {}
        # this shot's own LoRAs, on top of the base ones; what went in and what didn't is saved with the take
        segment["loras"] = list((shot or {}).get("loras") or [])
        if (shot or {}).get("label"):
            segment["_shot_label"] = shot["label"]
        model = with_shot_loras(model, segment["loras"], segment.setdefault("left_out", []), segment.setdefault("used", []))
        if segment["left_out"]:  # said before the GPU starts, so you can Stop
            lost = left_out_words(segment["left_out"])
            _warn_ui(segment.get("project", ""), f"Shot {(shot or {}).get('label') or (shot or {}).get('shot') or segment['index']} is being made without {lost}.",
                     title="LC H3: something was left out", life=20000)
            info = f"⚠️ Made without {lost}." + (f"\n{info}" if info else "")
        guider = cs.Guider_Basic(model)
        guider.set_conds(positive)
        sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), scheduler, steps).cpu()
        out = cs.SamplerCustomAdvanced.execute(cs.Noise_RandomNoise(seed), guider, comfy.samplers.sampler_object(sampler_name), sigmas, latent)
        samples = out.args[0] if hasattr(out, "args") else out[0]

        segment["_more"] = more  # Save tells the chain these edited ones are still to make
        saved = LCH3SegmentSave().save(segment, samples, p["video_vae"], p["audio_vae"], crf, prompt=prompt, extra_pnginfo=extra_pnginfo)
        audio, text, video = saved["result"]
        text = f"{info}\n\n{text}" if info else text
        # the post chain (De-stutter, interpolate, upscale, save) hangs off video: hand it over only when the movie is
        # finished, or it re-processes the whole movie after every shot (12-12: 21 shots, 5 -> 9 min a shot)
        folder = project_dir(plan.get("project", ""))
        shots = plan.get("shots") or []
        movie = video
        if more or not all(_is_done(folder, k) for k in range(1, len(shots) + 1)):
            video = ExecutionBlocker(None)
        ui = {"text": [text or seg_text]}
        part = _seg_path(folder, segment["index"], "_part.mp4") if segment.get("index") else ""
        if isinstance(video, ExecutionBlocker):
            # for the LC Preview Video wired to this output (lc_save_video_preview.js plays it): the wire itself waits for
            # the last shot. The whole movie so far, joined with the new shot; the shot alone when nothing was joined
            show = next((f for f in (movie, part) if isinstance(f, str) and f and os.path.isfile(f)), "")
            if show:
                ui["lc_shot"] = [_view_info(show)]
        return {"ui": ui, "result": (video, audio, text)}


NODE_CLASS_MAPPINGS = {NODE_ID: LCH3Make}
NODE_DISPLAY_NAME_MAPPINGS = {NODE_ID: NODE_DISPLAY_NAME}
