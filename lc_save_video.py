"""
LC Save Video + LC Save Video Metadata
--------------------------------------
Video does not get PNG text chunks. Write container tags when the encoder
allows it: prompt + workflow (CivitAI reads these) and the A1111 settings
comment. No sidecar file.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

import folder_paths

from .lc_av_media import audio_duration_sec, audio_parts
from .lc_av_meta import (
    META_TYPE,
    as_meta,
    build_parameters,
    civitai_resources_payload,
    pipe_get,
    sidecar_fields,
    txt,
)
from .lc_av_pipe import PIPE_TYPE
from .lc_av_types import LC_H3_PIPE, LC_H3_PIPE_V2, LC_PIPE, copy_shared_from_lc_pipe, meta_in


def _join_path(*parts: str) -> str:
    chunks = []
    for p in parts:
        s = txt(p).replace("\\", "/").strip("/")
        if s:
            chunks.append(s)
    return "/".join(chunks)


class LCSaveVideoMetadata:
    """Collect save metadata. Optional LC_AV_PIPE in; widgets override. No pipe out."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {},
            "optional": {
                "pipe": (
                    f"{LC_PIPE},{LC_H3_PIPE},{LC_H3_PIPE_V2}",
                    {
                        "tooltip": "LC123 LC_PIPE or MiniMax H3 Pipe / V2. Prompts/seed/steps/size only.",
                    },
                ),
                "av_pipe": (
                    PIPE_TYPE,
                    {
                        "tooltip": "LC_AV_PIPE. Widgets override both pipes.",
                    },
                ),
                "target": (
                    ["auto", "image", "video"],
                    {
                        "default": "auto",
                        "tooltip": "auto = include video extras when fps/duration exist. Same metadata dict works on LC Save Image and LC Save Video.",
                    },
                ),
                "positive": (
                    "STRING",
                    {"default": "", "multiline": True, "tooltip": "Override pipe positive prompt."},
                ),
                "negative": (
                    "STRING",
                    {"default": "", "multiline": True, "tooltip": "Override pipe negative prompt."},
                ),
                "seed_value": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "control_after_generate": False,
                        "tooltip": "Seed. -1 = use pipe seed if present. Plain INT — no control-after-generate.",
                    },
                ),
                "steps": (
                    "INT",
                    {"default": 0, "min": 0, "max": 10000, "tooltip": "0 = use pipe steps."},
                ),
                "sampler": (
                    "STRING",
                    {"default": "", "tooltip": "Empty = use pipe sampler_name."},
                ),
                "scheduler": (
                    "STRING",
                    {"default": "", "tooltip": "Empty = use pipe scheduler."},
                ),
                "cfg": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 100.0,
                        "step": 0.05,
                        "tooltip": "0 = use pipe cfg_1.",
                    },
                ),
                "width": (
                    "INT",
                    {"default": 0, "min": 0, "max": 65536, "tooltip": "0 = use pipe width."},
                ),
                "height": (
                    "INT",
                    {"default": 0, "min": 0, "max": 65536, "tooltip": "0 = use pipe height."},
                ),
                "denoise": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "0 = use pipe denoise.",
                    },
                ),
                "models": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Model names. One field, comma-separated. Not a second widget.",
                    },
                ),
                "civitai_air": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "CivitAI AIR or model URL, several comma-separated (e.g. your workflow page). Fill it to link your workflow/model on CivitAI. Pictures and videos still read as an external generator.",
                    },
                ),
                "extra_params": (
                    "STRING",
                    {"default": "", "tooltip": "Appended to the parameters line."},
                ),
            },
        }

    RETURN_TYPES = (META_TYPE, "STRING")
    RETURN_NAMES = ("metadata", "parameters")
    FUNCTION = "build"
    CATEGORY = "LC AV/io"
    DESCRIPTION = (
        "Same metadata dict as LC123 Save Metadata (type LC_SAVE_META). "
        "Wire to LC Save Image or LC Save Video. Pipe accepts LC_PIPE, LC MiniMax H3 Pipe / V2, "
        "or LC_AV_PIPE (av_pipe)."
    )

    def build(
        self,
        pipe=None,
        av_pipe=None,
        target="auto",
        positive="",
        negative="",
        seed_value=-1,
        steps=0,
        sampler="",
        scheduler="",
        cfg=0.0,
        width=0,
        height=0,
        denoise=0.0,
        models="",
        civitai_air="",
        extra_params="",
    ):
        meta = {"_type": META_TYPE, "target": target or "auto"}

        merged = {}
        if isinstance(pipe, dict):
            merged.update(copy_shared_from_lc_pipe(pipe))
        if isinstance(av_pipe, dict):
            merged.update(av_pipe)
        pipe = merged

        pos = txt(positive) or txt(pipe_get(pipe, "positive_prompt", "positive", "prompt"))
        neg = txt(negative) or txt(pipe_get(pipe, "negative_prompt", "negative"))
        if pos:
            meta["positive"] = pos
        if neg:
            meta["negative"] = neg

        seed = int(seed_value) if seed_value is not None else -1
        if seed < 0:
            pseed = pipe_get(pipe, "seed")
            try:
                seed = int(pseed) if pseed is not None else -1
            except (TypeError, ValueError):
                seed = -1
        if seed >= 0:
            meta["seed"] = seed

        st = int(steps or 0)
        if st <= 0:
            pst = pipe_get(pipe, "steps", "total_steps")
            try:
                st = int(pst) if pst is not None else 0
            except (TypeError, ValueError):
                st = 0
        if st > 0:
            meta["steps"] = st
            meta["total_steps"] = st

        samp = txt(sampler) or txt(pipe_get(pipe, "sampler_name", "sampler"))
        if samp:
            meta["sampler"] = samp
            meta["sampler_name"] = samp

        sched = txt(scheduler) or txt(pipe_get(pipe, "scheduler", "scheduler_name"))
        if sched:
            meta["scheduler"] = sched

        cf = float(cfg or 0.0)
        if cf == 0.0:
            pcf = pipe_get(pipe, "cfg_1", "cfg")
            try:
                cf = float(pcf) if pcf is not None else 0.0
            except (TypeError, ValueError):
                cf = 0.0
        if cf:
            meta["cfg"] = cf

        w = int(width or 0)
        h = int(height or 0)
        if w <= 0:
            try:
                w = int(pipe_get(pipe, "width") or 0)
            except (TypeError, ValueError):
                w = 0
        if h <= 0:
            try:
                h = int(pipe_get(pipe, "height") or 0)
            except (TypeError, ValueError):
                h = 0
        if w > 0:
            meta["width"] = w
        if h > 0:
            meta["height"] = h

        dn = float(denoise or 0.0)
        if dn == 0.0:
            pdn = pipe_get(pipe, "denoise")
            try:
                dn = float(pdn) if pdn is not None else 0.0
            except (TypeError, ValueError):
                dn = 0.0
        if dn:
            meta["denoise"] = dn

        mods = txt(models) or txt(pipe_get(pipe, "models"))
        if mods:
            parts = [p.strip() for p in mods.split(",") if p.strip()]
            meta["models"] = ", ".join(parts)

        air = txt(civitai_air) or txt(pipe_get(pipe, "civitai_air"))
        if air:
            meta["civitai_air"] = air

        extra = txt(extra_params)
        if extra:
            meta["extra_params"] = extra

        for k in ("width", "height", "frame_rate", "fps", "duration", "frame_count", "sample_rate"):
            v = pipe_get(pipe, k)
            if v is not None:
                meta[k] = v
        if "frame_rate" not in meta and meta.get("fps") not in (None, ""):
            meta["frame_rate"] = meta["fps"]

        params = build_parameters(
            meta,
            meta.get("width") or 0,
            meta.get("height") or 0,
            meta.get("frame_rate") or meta.get("fps"),
            meta.get("duration"),
        )
        meta["parameters"] = params
        return (meta, params)



def _ffmpeg_bin():
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    # no ffmpeg on PATH (common on portable installs): the copy imageio-ffmpeg ships (VHS installs it)
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


_ENCODERS = {}


def _has_encoder(ff, name):
    """True when this ffmpeg build has the encoder (essentials builds have no libsvtav1)."""
    if ff not in _ENCODERS:
        try:
            out = subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20).stdout
        except (OSError, subprocess.SubprocessError):
            out = ""
        _ENCODERS[ff] = {line.split()[1] for line in out.splitlines() if len(line.split()) > 1 and line.startswith(" ")}
    return name in _ENCODERS[ff]


def _av1_fallback(ff, vcodec):
    """libsvtav1 missing: libaom-av1 at a usable speed (row threads, crf as constant quality)."""
    if "libsvtav1" not in vcodec or _has_encoder(ff, "libsvtav1") or not _has_encoder(ff, "libaom-av1"):
        return vcodec
    print("[LC Save Video] this ffmpeg has no libsvtav1: using libaom-av1 (slower)")
    i = vcodec.index("libsvtav1")
    return vcodec[:i] + ["libaom-av1", "-cpu-used", "6", "-row-mt", "1", "-b:v", "0"] + vcodec[i + 1:]


def _write_wav(path, wave, sr):
    import wave as wavmod

    arr = np.asarray(wave)
    if arr.ndim == 1:
        arr = arr[None, :]
    ch, n = arr.shape
    pcm = np.clip(arr, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    interleaved = pcm.T.reshape(-1)
    with wavmod.open(path, "wb") as w:
        w.setnchannels(int(ch))
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(interleaved.tobytes())


_FORMATS = {
    "video/h264-mp4": {
        "ext": "mp4",
        "vcodec": ["-c:v", "libx264", "-pix_fmt", "PIX", "-movflags", "+faststart"],
        "acodec": ["-c:a", "aac"],
    },
    "video/h265-mp4": {
        "ext": "mp4",
        "vcodec": ["-c:v", "libx265", "-pix_fmt", "PIX", "-tag:v", "hvc1", "-movflags", "+faststart"],
        "acodec": ["-c:a", "aac"],
    },
    "video/hevc-mp4": {
        "ext": "mp4",
        "vcodec": ["-c:v", "libx265", "-pix_fmt", "PIX", "-tag:v", "hvc1", "-movflags", "+faststart"],
        "acodec": ["-c:a", "aac"],
    },
    "video/av1-mp4": {
        "ext": "mp4",
        "vcodec": ["-c:v", "libsvtav1", "-pix_fmt", "PIX", "-movflags", "+faststart"],
        "acodec": ["-c:a", "aac"],
    },
    "video/vp9-webm": {
        "ext": "webm",
        "vcodec": ["-c:v", "libvpx-vp9", "-pix_fmt", "PIX"],
        "acodec": ["-c:a", "libopus"],
    },
    "video/av1-webm": {
        "ext": "webm",
        "vcodec": ["-c:v", "libsvtav1", "-pix_fmt", "PIX"],
        "acodec": ["-c:a", "libopus"],
    },
}


# RGB -> YUV with the BT.709 matrix, and the file says so. ffmpeg's own default is BT.601 with no tag, and players
# read untagged HD video as BT.709: the colours shift (reds and greens most). Same flags VHS uses.
BT709_FILTER = ("scale=out_color_matrix=bt709:out_range=tv,"
                "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709")
BT709_TAGS = ["-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]


def bt709_vf(extra=None):
    """The -vf value: an optional filter (e.g. the even-size pad) then the BT.709 conversion."""
    return ",".join([f for f in (extra, BT709_FILTER) if f])


def _frame_u8(src, i):
    """One frame of an IMAGE batch (tensor or array, [B,H,W,C]) as H x W x 3 uint8, converted on its own: a whole long
    clip at once is many GB."""
    f = src[i]
    if hasattr(f, "detach"):
        f = f.detach()
        if f.dtype != torch.uint8:
            f = (f.float().clamp(0, 1) * 255.0).round().to(torch.uint8)
        f = f.cpu().numpy()
    else:
        f = np.asarray(f)
        if f.dtype != np.uint8:
            f = np.clip(f.astype(np.float32) * 255.0, 0, 255).astype(np.uint8)
    if f.shape[-1] > 3:
        f = f[..., :3]
    elif f.shape[-1] == 1:
        f = np.repeat(f, 3, axis=-1)
    return np.ascontiguousarray(f)


def _frame_order(n, pingpong, loop_count):
    """Frame indices to write: pingpong appends the reversed frames (no endpoints), loops repeat the lot."""
    order = list(range(n))
    if pingpong and n >= 2:
        order += list(range(n - 2, 0, -1))
    return order * (max(0, int(loop_count or 0)) + 1)


_AIR_RE = re.compile(r"urn:air:[A-Za-z0-9_.:\-]+@\d+|urn:air:[A-Za-z0-9_.:\-]+")
_STOCK_LOADERS = {"UNETLoader", "UnetLoaderGGUF", "CheckpointLoaderSimple", "CheckpointLoader",
                  "CheckpointLoaderSimple|pysssss", "CheckpointLoader|pysssss",
                  "easy fullLoader", "easy a1111Loader", "easy comfyLoader"}
_MODEL_KEYS = ("unet_name", "ckpt_name", "model_name", "diffusion_model", "model")
_MODEL_EXT = (".safetensors", ".gguf", ".ckpt", ".sft", ".pt", ".pth", ".bin")


def _prompt_airs(prompt):
    """AIRs typed into a civitai_air widget anywhere in the graph (LC Save Metadata and friends)."""
    out = []
    for node in (prompt or {}).values():
        v = (node.get("inputs") or {}).get("civitai_air") if isinstance(node, dict) else None
        if isinstance(v, str):
            out += _AIR_RE.findall(v)
    return out


_NOT_MAIN = re.compile(r"upscal|rife|vfi|interp|esrgan|vae|clip|text_enc|lora|depth|sam|segm|face|vsr|relay|"
                       r"mmaudio|foley|synchformer|bigvgan|whisper|maya|indextts|umt5|t5xxl", re.I)


def _prompt_model(prompt):
    """The main model a loader in the graph names: unet/ckpt widgets first, then other model widgets. Upscalers,
    frame interpolation, VAEs, encoders and helpers are left out."""
    nodes = [n for n in (prompt or {}).values() if isinstance(n, dict)]
    for keys in (("unet_name", "ckpt_name"), _MODEL_KEYS):
        for node in nodes:
            if _NOT_MAIN.search(str(node.get("class_type", ""))):
                continue
            inputs = node.get("inputs") or {}
            for k in keys:
                v = inputs.get(k)
                if isinstance(v, str) and v.lower().endswith(_MODEL_EXT) and not _NOT_MAIN.search(os.path.basename(v)):
                    return v
    return ""


def _prompt_lookup_on(prompt):
    """True when an LC Save Video in the graph has civitai_lookup switched on (the H3 join reads it from there)."""
    return any(isinstance(n, dict) and (n.get("inputs") or {}).get("civitai_lookup") is True for n in (prompt or {}).values())


def _lookup_links(prompt, extra_pnginfo):
    """LC123's hash -> CivitAI AIR lookup ([{air, name, kind, strength}]); [] without LC123."""
    for name, mod in list(sys.modules.items()):
        if name.endswith("lc_civitai_lookup") and hasattr(mod, "lookup_links"):
            try:
                return mod.lookup_links(prompt, extra_pnginfo)
            except Exception as e:
                print(f"[LC AV] CivitAI lookup failed: {e}")
                return []
    print("[LC AV] civitai_lookup needs the LC123 pack; skipped")
    return []


_SAMPLER_CLASSES = {"KSampler", "KSamplerAdvanced", "KSampler (Efficient)"}
_SAMPLER_VALUES = ("seed", "noise_seed", "steps", "cfg", "sampler_name", "scheduler", "denoise")


def _literal_samplers(prompt):
    """CivitAI reads seed / steps / cfg / sampler / scheduler straight off the first KSampler-like node. When one of
    them is wired in (a pipe, a switch, a show node) it gets a whole node where it expects a value, its schema check
    fails and the upload loses ALL its metadata. In the tag copy those wired values are left out (CivitAI shows that
    field empty); literal values and everything else stay. The run and the workflow tag are untouched."""
    out = None
    for key, node in prompt.items():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs") or {}
        shaped = all(k in inputs for k in ("positive", "negative", "latent_image", "sampler_name"))
        if node.get("class_type") not in _SAMPLER_CLASSES and not shaped:
            continue
        wired = [k for k in _SAMPLER_VALUES if isinstance(inputs.get(k), list)]
        if not wired:
            continue
        if out is None:
            out = dict(prompt)
        out[key] = dict(node, inputs={k: v for k, v in inputs.items() if k not in wired})
    return prompt if out is None else out


def _num(v, kind):
    try:
        return kind(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _run_summary(prompt, run):
    """What actually ran (prompt text, seed, steps, cfg, sampler, size from LC Save Video Metadata), as one plain
    KSampler + text encodes + empty latent in the tag copy. CivitAI picks the KSampler fed by an EmptyLatentImage, so
    this one is read even when the real samplers get their values through pipes and switches."""
    run = run if isinstance(run, dict) else {}
    pos, neg = txt(run.get("positive")), txt(run.get("negative"))
    vals = {"seed": _num(run.get("seed"), int), "steps": _num(run.get("steps") or run.get("total_steps"), int),
            "cfg": _num(run.get("cfg"), float), "denoise": _num(run.get("denoise"), float),
            "sampler_name": txt(run.get("sampler_name") or run.get("sampler")) or None,
            "scheduler": txt(run.get("scheduler")) or None}
    if not pos and all(v is None for v in vals.values()):
        return prompt
    out = dict(prompt)
    note = {"title": "Run summary for CivitAI (LC metadata, not run)"}
    out["lc_civitai_positive"] = {"class_type": "CLIPTextEncode", "inputs": {"text": pos}, "_meta": note}
    out["lc_civitai_negative"] = {"class_type": "CLIPTextEncode", "inputs": {"text": neg}, "_meta": note}
    w, h = _num(run.get("width"), int), _num(run.get("height"), int)
    out["lc_civitai_latent"] = {"class_type": "EmptyLatentImage",
                                "inputs": {"width": w or 0, "height": h or 0, "batch_size": 1}, "_meta": note}
    inputs = {k: v for k, v in vals.items() if v is not None}
    inputs.update({"positive": ["lc_civitai_positive", 0], "negative": ["lc_civitai_negative", 0],
                   "latent_image": ["lc_civitai_latent", 0]})
    out["lc_civitai_sampler"] = {"class_type": "KSampler", "inputs": inputs, "_meta": note}
    return out


def civitai_prompt_copy(prompt, air="", model="", links=(), run=None):
    """The prompt as it goes into the video tags, with the CivitAI links added.

    CivitAI reads only the prompt + workflow tags from a video. It links a resource (the workflow page) when an AIR
    sits in a loader's name widget, and it calls the video "made on-site" when it has linked resources but no Model
    name. So this copy gets one LoRA-shaped entry per AIR (CivitAI moves those into the resource links) and, when no
    stock loader is in the graph, a UNETLoader-shaped entry naming the real model. Only this copy changes: the
    workflow tag (what loads back into ComfyUI) and the run itself are untouched."""
    if not isinstance(prompt, dict):
        return prompt
    prompt = _run_summary(_literal_samplers(prompt), run)
    rows = [(a, 1.0) for a in dict.fromkeys(_AIR_RE.findall(txt(air)) or _prompt_airs(prompt))]
    for link in links or ():
        if link.get("air") and link["air"] not in {a for a, _ in rows}:
            rows.append((link["air"], float(link.get("strength") or 1.0)))
    if not rows:
        return prompt
    out = dict(prompt)
    for i, (a, strength) in enumerate(rows):
        out[f"lc_civitai_link_{i + 1}"] = {"class_type": "LoraLoaderModelOnly",
                                           "inputs": {"lora_name": a, "strength_model": strength},
                                           "_meta": {"title": "CivitAI link (LC metadata, not run)"}}
    has_loader = any(isinstance(n, dict) and n.get("class_type") in _STOCK_LOADERS for n in prompt.values())
    # no model named anywhere (a post-process-only graph): "ComfyUI" still marks the video as made off-site
    listed = [m.strip() for m in txt(model).split(",") if m.strip() and not _NOT_MAIN.search(os.path.basename(m.strip()))]
    name = os.path.basename(((listed[0] if listed else "") or _prompt_model(prompt) or "ComfyUI").replace("\\", "/"))
    if not has_loader:
        out["lc_civitai_model"] = {"class_type": "UNETLoader", "inputs": {"unet_name": name, "weight_dtype": "default"},
                                   "_meta": {"title": "Model name for CivitAI (LC metadata, not run)"}}
    return out


def comfy_tags(prompt=None, extra_pnginfo=None, air="", model="", lookup=None, run=None):
    """The ComfyUI prompt + workflow as video tags, the way VHS and other video savers write them: CivitAI reads these
    from an uploaded video to find its models (it ignores the comment). lookup None = follow the graph's switch."""
    tags = {}
    from comfy.cli_args import args

    if args.disable_metadata:  # --disable-metadata: nothing of the workflow goes in any file
        return tags
    if prompt is not None:
        if lookup is None:
            lookup = _prompt_lookup_on(prompt)
        links = _lookup_links(prompt, extra_pnginfo) if lookup else ()
        prompt = civitai_prompt_copy(prompt, air, model, links, run)
        tags["prompt"] = json.dumps(prompt, separators=(",", ":"), ensure_ascii=False)
    for k, v in (extra_pnginfo or {}).items():
        tags[str(k)] = json.dumps(v, separators=(",", ":"), ensure_ascii=False)
    return tags


def write_ffmetadata(path, tags):
    """An ffmpeg metadata file: a workflow is far too long for a command line."""
    esc = lambda s: "".join("\\" + c if c in "=;#\\\n" else c for c in str(s))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(";FFMETADATA1\n")
        for k, v in tags.items():
            f.write(f"{esc(k)}={esc(v)}\n")


def metadata_args(tags, tmpdir, index):
    """Extra ffmpeg args that put `tags` on the file: the metadata file is input number `index`. mp4 / mov only keep
    tags other than the standard few with use_metadata_tags."""
    if not tags:
        return [], []
    path = os.path.join(tmpdir, "meta.txt")
    write_ffmetadata(path, tags)
    return ["-f", "ffmetadata", "-i", path], ["-map_metadata", str(index)]


def _with_tag_flag(args):
    return [a + "+use_metadata_tags" if a == "+faststart" else a for a in args]


def _close_quietly(pipe):
    """Close a pipe whose reader is gone: the unsent bytes in its buffer can't be flushed."""
    try:
        pipe.close()
    except OSError:
        pass


def _remove_partial(path):
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError as e:
        print(f"[LC Save Video] could not remove unfinished {path}: {e}")


def _encode_ffmpeg(src, order, dest, fps, fmt_key, crf, pix_fmt, audio=None, comment="", audio_bitrate="192k", tags=None,
                   stream=None):
    """Frames go to ffmpeg one at a time through a pipe (no raw dump on disk), with a progress bar; Cancel stops ffmpeg
    and removes the unfinished file. `tags` (prompt, workflow) go on the file as metadata tags."""
    import comfy.model_management
    import comfy.utils

    ff = _ffmpeg_bin()
    if not ff:
        raise RuntimeError("ffmpeg not on PATH")
    spec = _FORMATS[fmt_key]
    # stream = LC Relay VSR Upscale's relay output: the upscaled video arrives a few frames at a time and is never held
    if stream is not None:
        w, h = stream["size"]
        total = int(stream["count"])
    else:
        h, w = _frame_u8(src, order[0]).shape[:2]
        total = len(order)
    first = [None]
    tmpdir = tempfile.mkdtemp(prefix="lc_av_")
    try:
        vcodec = _av1_fallback(ff, [x if x != "PIX" else pix_fmt for x in spec["vcodec"]])
        cmd = [
            ff, "-y",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{w}x{h}",
            "-r", str(fps),
            "-i", "pipe:0",
        ]
        wav_path = None
        wave, sr = audio_parts(audio)
        if wave is not None and sr > 0 and wave.shape[-1] > 0:  # empty audio: video only, not a failed mux
            wav_path = os.path.join(tmpdir, "a.wav")
            _write_wav(wav_path, wave, sr)
            cmd += ["-i", wav_path]
        all_tags = dict(tags or {})
        if comment:
            clip = comment[:8000]
            all_tags.update({"comment": clip, "description": clip, "comment_lang": "eng"})
        meta_in, meta_map = metadata_args(all_tags, tmpdir, 2 if wav_path else 1)
        cmd += meta_in + ["-map", "0:v"] + (["-map", "1:a"] if wav_path else []) + meta_map
        pad = None
        if pix_fmt.startswith("yuv420") and (w % 2 or h % 2):
            # 4:2:0 needs an even size (x264 refuses 65x49): pad one edge pixel
            pad = "pad=ceil(iw/2)*2:ceil(ih/2)*2"
        cmd += ["-vf", bt709_vf(pad)]
        cmd += _with_tag_flag(vcodec) + ["-crf", str(int(crf))] + BT709_TAGS
        if wav_path:
            cmd += spec["acodec"] + ["-b:a", str(audio_bitrate)]
            # cut the sound at the last frame (-shortest drops the last frame when the sound is a hair shorter)
            cmd += ["-t", f"{total / float(fps):.4f}"]
        cmd.append(dest)
        log_path = os.path.join(tmpdir, "ffmpeg.log")
        with open(log_path, "wb") as log:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
            pbar = comfy.utils.ProgressBar(total)
            try:
                if stream is not None:
                    for chunk in stream["frames"]():
                        comfy.model_management.throw_exception_if_processing_interrupted()
                        if first[0] is None:
                            first[0] = chunk[0].copy()
                        proc.stdin.write(chunk.tobytes())
                else:
                    for i in order:
                        comfy.model_management.throw_exception_if_processing_interrupted()
                        proc.stdin.write(_frame_u8(src, i).tobytes())
                        pbar.update(1)
                proc.stdin.close()
            except OSError:
                # ffmpeg stopped early (a broken pipe; Windows can say EINVAL): its log says why
                proc.wait()
                _close_quietly(proc.stdin)
            except BaseException:
                # Cancel, or a bad frame: stop ffmpeg (it would wait on stdin forever) and drop the unfinished file
                proc.kill()
                proc.wait()
                _close_quietly(proc.stdin)
                _remove_partial(dest)
                raise
            code = proc.wait()
        if code != 0:
            _remove_partial(dest)
            with open(log_path, "rb") as lf:
                tail = lf.read()[-1500:].decode("utf-8", "replace")
            raise RuntimeError(f"[LC Save Video] ffmpeg failed ({code}):\n{tail}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return first[0]


class LCSaveVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frame_rate": (
                    "FLOAT",
                    {
                        "default": 24.0,
                        "min": 0.0,
                        "max": 240.0,
                        "step": 0.01,
                        "tooltip": "Playback fps. 0 = use AV pipe fps or 24. Not an AnimateDiff default.",
                    },
                ),
                "loop_count": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 100,
                        "tooltip": "Extra full plays after the first (0 = play once).",
                    },
                ),
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "LC_AV",
                        "tooltip": "Stem under Comfy output. Subfolder/name is allowed.",
                    },
                ),
                "format": (
                    list(_FORMATS.keys()),
                    {
                        "default": "video/h264-mp4",
                        "tooltip": "VHS-style video/* only. No gif/webp, no VAE/latent.",
                    },
                ),
                "pix_fmt": (
                    ["yuv420p", "yuv420p10le", "yuv444p"],
                    {
                        "default": "yuv420p",
                        "tooltip": "VHS uses yuv420p10le with h265. yuv420p is the compatible default.",
                    },
                ),
                "crf": (
                    "INT",
                    {
                        "default": 19,
                        "min": 0,
                        "max": 51,
                        "tooltip": "Same meaning as VHS Video Combine crf.",
                    },
                ),
                "save_metadata": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "label_on": "metadata",
                        "label_off": "no metadata",
                        "tooltip": "Prompt + workflow tags (with your CivitAI links) and the settings comment inside the video.",
                    },
                ),
                "civitai_lookup": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "label_on": "look up",
                        "label_off": "off",
                        "tooltip": "Find the CivitAI pages of the models and LoRAs you used so the video links them (CivitAI reads no hashes from a video). Sends each file's hash to civitai.com once; answers are cached. Needs the LC123 pack.",
                    },
                ),
                "pingpong": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "label_on": "pingpong",
                        "label_off": "forward",
                        "tooltip": "Append reversed frames (skip endpoints) for a clean loop.",
                    },
                ),
                "save_output": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "label_on": "output",
                        "label_off": "temp",
                        "tooltip": "True = Comfy output folder. False = temp folder.",
                    },
                ),
                "prune_outputs": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "label_on": "prune",
                        "label_off": "keep previews",
                        "tooltip": "Never write intermediate/utility frame PNGs or preview GIFs. Only the video file is saved. Raw encode files stay in a temp dir that is deleted after ffmpeg.",
                    },
                ),
            },
            "optional": {
                "images": ("IMAGE", {"tooltip": "Frame batch. Used if av_pipe has no video."}),
                "audio": ("AUDIO", {"tooltip": "Optional soundtrack. Overrides av_pipe audio."}),
                "av_pipe": (PIPE_TYPE, {"tooltip": "LC_AV_PIPE with video/audio/fps."}),
                "metadata": (
                    meta_in,
                    {"tooltip": "LC123 Save Metadata or LC Save Video Metadata (LC_SAVE_META)."},
                ),
                "relay": (
                    "LC_RELAY",
                    {"tooltip": "LC Relay VSR Upscale's relay output: the upscaled video is saved a few frames at a time, so it "
                                "never sits in RAM. Used whenever it arrives. With Relay bypassed, images is saved instead. "
                                "pingpong and loop_count don't apply to it."},
                ),
                "video": (
                    "VIDEO",
                    {"tooltip": "A Comfy VIDEO (Load Video, Create Video...). Its frames, sound and fps are used when "
                                "images, audio or frame_rate (0) are left empty."},
                ),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("saved_as",)
    FUNCTION = "save"
    CATEGORY = "LC AV/io"
    OUTPUT_NODE = True
    DESCRIPTION = (
        "Save video with Video Combine-style options (frame rate, loop, format, "
        "pingpong, crf, pix_fmt, audio). No AnimateDiff, VAE, latent, gif, or webp."
    )

    def save(
        self,
        frame_rate=24.0,
        loop_count=0,
        filename_prefix="LC_AV",
        format="video/h264-mp4",
        pix_fmt="yuv420p",
        crf=19,
        save_metadata=True,
        civitai_lookup=False,
        pingpong=False,
        save_output=True,
        prune_outputs=True,
        images=None,
        audio=None,
        av_pipe=None,
        metadata=None,
        prompt=None,
        extra_pnginfo=None,
        relay=None,
        video=None,
    ):
        if video is not None and hasattr(video, "get_components"):
            comp = video.get_components()
            if images is None:
                images = comp.images
            if audio is None and getattr(comp, "audio", None) is not None:
                audio = comp.audio
            if not frame_rate and getattr(comp, "frame_rate", None):
                frame_rate = float(comp.frame_rate)
        pipe = av_pipe if isinstance(av_pipe, dict) else {}
        stream = relay if isinstance(relay, dict) and callable(relay.get("frames")) else None

        from .lc_av_media import frames_from_any

        if stream is not None:
            src, order, first = None, None, None
            n = int(stream["count"])
            w, h = stream["size"]
        else:
            frames_src = frames_from_any(images)
            if frames_src is None and isinstance(pipe, dict):
                frames_src = frames_from_any(pipe)
            if frames_src is None:
                raise ValueError(
                    "LC Save Video: no frames. Wire the IMAGE batch from VAE Decode "
                    "(or Create Video images) into images, or an LC_AV_PIPE that holds video. "
                    "A Comfy VIDEO object also works, or the relay output of LC Relay VSR Upscale. Metadata/pipe-only is not enough."
                )

            src = frames_from_any(frames_src)
            if hasattr(src, "dim") and src.dim() == 3:
                src = src[None]
            elif isinstance(src, np.ndarray) and src.ndim == 3:
                src = src[None]
            if len(src) == 0:
                raise ValueError("LC Save Video: the frame batch is empty (0 frames).")
            order = _frame_order(len(src), pingpong, loop_count)
            first = _frame_u8(src, 0)
            n, (h, w) = len(order), first.shape[:2]

        fps_f = float(frame_rate or 0.0)
        if fps_f <= 0 and isinstance(pipe, dict):
            try:
                fps_f = float(pipe.get("frame_rate") or pipe.get("fps") or 0.0)
            except (TypeError, ValueError):
                fps_f = 0.0
        if fps_f <= 0:
            fps_f = 24.0

        aud = audio
        if aud is None and isinstance(pipe, dict):
            aud = pipe.get("audio") or pipe.get("waveform")

        duration = float(n) / fps_f
        aud_dur = audio_duration_sec(aud)

        meta = as_meta(metadata)
        meta.setdefault("width", w)
        meta.setdefault("height", h)
        meta.setdefault("frame_rate", fps_f)
        meta.setdefault("duration", duration)
        meta.setdefault("frame_count", n)
        params = build_parameters(meta, w, h, fps_f, duration)
        meta["parameters"] = params

        fmt_key = format if format in _FORMATS else "video/h264-mp4"
        ext = _FORMATS[fmt_key]["ext"]
        combined = txt(filename_prefix) or "LC_AV"

        output_dir = (
            folder_paths.get_output_directory()
            if save_output
            else folder_paths.get_temp_directory()
        )
        full_dir, file_stem, counter, subfolder, _pfx = folder_paths.get_save_image_path(
            combined, output_dir, w, h
        )
        os.makedirs(full_dir, exist_ok=True)

        fname = f"{file_stem}_{counter:05d}.{ext}"
        dest = os.path.join(full_dir, fname)
        while os.path.exists(dest):
            counter += 1
            fname = f"{file_stem}_{counter:05d}.{ext}"
            dest = os.path.join(full_dir, fname)

        comment = params if save_metadata else ""
        got = _encode_ffmpeg(
            src, order, dest, fps_f, fmt_key, crf, pix_fmt, stream=stream,
            audio=aud, comment=comment, audio_bitrate="192k",
            tags=comfy_tags(prompt, extra_pnginfo, meta.get("civitai_air"), meta.get("models"),
                            bool(civitai_lookup), meta) if save_metadata else None,
        )

        if first is None:
            first = got

        rel = dest
        try:
            rel = os.path.relpath(dest, output_dir)
        except Exception:
            pass
        rel = str(rel).replace("\\", "/")
        preview = {
            "filename": fname,
            "subfolder": subfolder or "",
            "type": "output" if save_output else "temp",
            "format": fmt_key,
        }
        return {
            "ui": {
                "text": [rel],
                "gifs": [preview],
                "video": [preview],
            },
            "result": (rel,),
        }


NODE_CLASS_MAPPINGS = {
    "LCSaveVideo": LCSaveVideo,
    "LCSaveVideoMetadata": LCSaveVideoMetadata,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LCSaveVideo": "LC Save Video 💾",
    "LCSaveVideoMetadata": "LC Save Video Metadata 🏷️",
}
