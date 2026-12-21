"""
LC Load Video / LC Preview Video
--------------------------------
LC Load Video: a video file in, its frames, sound and frame rate out, at the file's own size. start_time / end_time cut
it (the node shows a bar with two handles and the start / finish frames, web/lc_load_video_trim.js): only the cut is read,
so the rest of a long video never sits in RAM. fit_to_model hands the cut over at a video model's frame rate and length. Frames stream in
through ffmpeg with a progress bar, and Cancel stops it.
LC Preview Video: plays a video file, or a batch of frames (with sound), on the node.
"""
from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import uuid

import numpy as np
import torch

import comfy.model_management
import comfy.utils
import folder_paths

from .lc_save_video import _encode_ffmpeg, _ffmpeg_bin, _frame_order


def _bases():
    return (folder_paths.get_output_directory(), folder_paths.get_input_directory(), folder_paths.get_temp_directory())


def _inside(path):
    """path as a real path when it sits in ComfyUI's output, input or temp folder, else ""."""
    real = os.path.realpath(path)
    for base in _bases():
        b = os.path.realpath(base)
        try:
            if os.path.commonpath([real, b]) == b:
                return real
        except ValueError:  # another drive
            continue
    return ""


def project_movie(project) -> str:
    """The newest movie in a Showrunner project's folder (the draft or a redo; <project>_final is left out), as a path inside output.
    "" when the project has none yet."""
    if not str(project or "").strip():
        return ""
    from .lc_h3_segment import project_dir

    folder = project_dir(project)
    try:
        movies = [os.path.join(folder, f) for f in os.listdir(folder)
                  if os.path.splitext(f)[1].lower() in _VIDEO_EXT and os.path.isfile(os.path.join(folder, f))
                  and not re.search(r"_final(_\d+)?$", os.path.splitext(f)[0], re.I)]  # a finished movie is never worked on again
    except OSError:
        return ""
    if not movies:
        return ""
    newest = max(movies, key=os.path.getmtime)
    return os.path.relpath(newest, folder_paths.get_output_directory()).replace("\\", "/")


def _resolve(path):
    """A video in ComfyUI's output, input or temp folder (absolute, or relative to one of them). Anything else is
    refused ("")."""
    p = str(path or "").strip().strip('"')
    if not p:
        return ""
    cands = [p] if os.path.isabs(p) else [os.path.join(base, p) for base in _bases()]
    for q in cands:
        real = _inside(q)
        if real and os.path.isfile(real):
            return real
    return ""


def probe(path):
    """{width, height, fps, duration, frames, sample_rate, channels} from ffmpeg's own read of the file."""
    ff = _ffmpeg_bin()
    if not ff:
        raise RuntimeError("[LC Load Video] ffmpeg not found (install it or the imageio-ffmpeg package).")
    err = subprocess.run([ff, "-hide_banner", "-i", path], capture_output=True, text=True, errors="replace").stderr
    info = {"width": 0, "height": 0, "fps": 0.0, "duration": 0.0, "frames": 0, "sample_rate": 0, "channels": 0}
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    if m:
        info["duration"] = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    v = re.search(r"Stream #\S+.*?: Video: .*", err)
    if v:
        line = v.group(0)
        s = re.search(r", (\d{2,5})x(\d{2,5})", line)
        if s:
            info["width"], info["height"] = int(s.group(1)), int(s.group(2))
        f = re.search(r"([\d.]+) fps", line) or re.search(r"([\d.]+) tbr", line)
        if f:
            info["fps"] = float(f.group(1))
        base = re.search(r"([\d.]+)(k?) tbr", line)
        if base and info["fps"] > 0:  # the average and the base rate disagree: the frame times are uneven
            info["uneven"] = abs(float(base.group(1)) * (1000 if base.group(2) else 1) / info["fps"] - 1) > 0.005
    rot = re.search(r"rotation of (-?[\d.]+) degrees", err, re.IGNORECASE)
    if rot and round(abs(float(rot.group(1)))) % 180 == 90:
        # phone video: ffmpeg turns the frames upright, so they come out with width and height swapped
        info["width"], info["height"] = info["height"], info["width"]
    a = re.search(r"Stream #\S+.*?: Audio: .*", err)
    if a:
        line = a.group(0)
        r = re.search(r"(\d+) Hz", line)
        info["sample_rate"] = int(r.group(1)) if r else 48000
        info["channels"] = 1 if "mono" in line else 2
    if not info["width"]:
        raise ValueError(f"[LC Load Video] No video in {path}.")
    if info["fps"] <= 0:
        info["fps"] = 24.0
    info["frames"] = max(1, int(round(info["duration"] * info["fps"])))
    return info


AS_IS = "Original"
# model: (frame rate, length step, length offset). A length is step * n + offset: H3 17n+5, LTX 8n+1, Wan 4n+1.
MODELS = {
    "MiniMax H3 (24 fps)": (24, 17, 5),
    "Wan 2.2 (16 fps)": (16, 4, 1),
    "Wan 2.2 5B (24 fps)": (24, 4, 1),
    "LTX (24 fps)": (24, 8, 1),
}


SELECTIONS = ["cut", "mark"]


def fit_to(images, audio, src_fps, seconds, model):
    """The first `seconds` of the frames at the model's rate, in the nearest length it accepts, the sound cut to match.
    Nearest source frame for every output frame (a blend smears motion); past the end the last frame holds."""
    fps, step, off = MODELS[model]
    n = step * max(0, round((seconds * fps - off) / step)) + off
    t = torch.arange(n, dtype=torch.float64) / fps
    images = images[torch.clamp(torch.round(t * src_fps).long(), 0, images.shape[0] - 1)]
    sr = audio["sample_rate"]
    wave = audio["waveform"][..., :round(n / fps * sr)]
    short = round(n / fps * sr) - wave.shape[-1]
    if short > 0:
        wave = torch.nn.functional.pad(wave, (0, short))
    return images, {"waveform": wave, "sample_rate": sr}, n, float(fps)


def cut_range(info, start_time=0.0, end_time=0.0):
    """(start, end) in seconds, inside the file. end 0 = to the end. Handles that crossed are swapped."""
    total = float(info["duration"])
    a, b = max(0.0, float(start_time or 0.0)), max(0.0, float(end_time or 0.0))
    a = min(a, total)  # A crossed start becomes the end, so clamp it before swapping.
    if b <= 0 or b > total:
        b = total
    if a > b:
        a, b = b, a
    return max(0.0, min(a, total - 1.0 / info["fps"])), b


def _seek(path, at):
    """ffmpeg's (before -i, after -i) arguments to start at `at` seconds. A transport stream (.ts) has no index to jump
    with, so it is read from the top up to that point."""
    ss = ["-ss", f"{at:.4f}"]
    return ([], ss) if path.lower().endswith(".ts") else (ss, [])


def _cut_args(path, cut):
    """ffmpeg's (before -i, after -i) arguments for a (start, end) cut; None = the whole file."""
    if not cut:
        return [], []
    before, after = _seek(path, cut[0])
    return before, [*after, "-t", f"{max(0.001, cut[1] - cut[0]):.4f}"]


def read_frames(path, info, cut=None):
    """Frames as IMAGE [N, H, W, 3] float 0..1, streamed one at a time (progress bar, Cancel between frames)."""
    seek, dur = _cut_args(path, cut)
    w, h = info["width"], info["height"]
    size = w * h * 3
    # phones and screen recorders save uneven frame times: without a fixed rate ffmpeg fills the gaps at its own rate
    # (30 for a clip we call 22.22 fps) and the picture plays slow against the sound. Even clips come out untouched
    rate = ["-vf", f"fps={info['fps']:g}"] if info.get("uneven") else []
    proc = subprocess.Popen([_ffmpeg_bin(), "-v", "error", *seek, "-i", path, *dur, *rate, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=size)
    pbar = comfy.utils.ProgressBar(max(1, round((cut[1] - cut[0]) * info["fps"])) if cut else info["frames"])
    frames = []
    try:
        while True:
            comfy.model_management.throw_exception_if_processing_interrupted()
            buf = proc.stdout.read(size)
            if not buf or len(buf) < size:
                break
            frames.append(torch.frombuffer(bytearray(buf), dtype=torch.uint8).view(h, w, 3))
            pbar.update(1)
    except comfy.model_management.InterruptProcessingException:
        proc.kill()
        proc.wait()
        raise
    finally:
        proc.stdout.close()  # always: after a normal finish too, or the pipe handle stays open
        if proc.poll() is None:
            proc.wait()
    if not frames:
        raise ValueError(f"[LC Load Video] Could not read any frames from {path}.")
    out = torch.empty((len(frames), h, w, 3), dtype=torch.float32)
    for i, f in enumerate(frames):  # uint8 -> float one frame at a time (no second full-size copy)
        out[i] = f.float().div_(255.0)
        frames[i] = None
    return out


def read_one_frame(path, info, at):
    """One frame at `at` seconds as IMAGE [1, H, W, 3]: ffmpeg seeks to it and decodes only that frame."""
    w, h = info["width"], info["height"]
    raw = subprocess.run([_ffmpeg_bin(), "-v", "error", "-ss", f"{max(0.0, at):.3f}", "-i", path, "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], capture_output=True).stdout
    if len(raw) < w * h * 3 and at > 0:  # past the last keyframe or a short file: take the first frame
        return read_one_frame(path, info, 0.0)
    if len(raw) < w * h * 3:
        raise ValueError(f"[LC Load Video] Could not read a frame from {path}.")
    return torch.frombuffer(bytearray(raw[:w * h * 3]), dtype=torch.uint8).view(1, h, w, 3).float().div_(255.0)


def read_audio(path, info, cut=None):
    """AUDIO {waveform [1, C, S], sample_rate} or None when the file has no sound."""
    seek, dur = _cut_args(path, cut)
    if not info["sample_rate"]:
        return None
    sr, ch = info["sample_rate"], info["channels"] or 2
    raw = subprocess.run([_ffmpeg_bin(), "-v", "error", *seek, "-i", path, *dur, "-vn", "-f", "f32le", "-ac", str(ch), "-ar", str(sr), "pipe:1"],
                         capture_output=True).stdout
    if not raw:
        return None
    wave = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy()).view(-1, ch).t().unsqueeze(0)
    return {"waveform": wave, "sample_rate": sr}


def frame_jpeg(path, info, at, width=320):
    """One small JPEG of the frame at `at` seconds, for the trim bar's start / finish pictures."""
    for back in (0.0, 0.1, 0.5):  # the last frame can sit a little before the file's stated end
        t = max(0.0, min(at, info["duration"]) - back)
        before, after = _seek(path, t)
        raw = subprocess.run([_ffmpeg_bin(), "-v", "error", *before, "-i", path, *after, "-frames:v", "1", "-vf",
                              f"scale={int(width)}:-2", "-q:v", "4", "-f", "image2pipe", "-c:v", "mjpeg", "pipe:1"],
                             capture_output=True).stdout
        if raw:
            return raw
    return b""


class LCLoadVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "path": ("STRING", {"default": "", "tooltip": "A video file: a full path, or a path inside ComfyUI's output or input folder. "
                                                              "Wire LC H3 Make's video here."}),
            },
            "optional": {
                "audio_only": ("BOOLEAN", {"default": False, "label_on": "sound only", "label_off": "video + sound",
                                           "tooltip": "On: only the sound of the part you kept, for pulling a voice out of a "
                                                      "video. Saves a lot of RAM. The images output sends one still frame."}),
                "start_time": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1e7, "step": 0.01,
                                         "tooltip": "Where the cut starts, in seconds. Drag the left handle on the bar, or type it."}),
                "end_time": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1e7, "step": 0.01,
                                       "tooltip": "Where the cut ends, in seconds. 0 = the end of the video. Drag the right handle "
                                                  "on the bar, or type it."}),
                "fit_to_model": ([AS_IS, *MODELS], {"default": AS_IS,
                                                    "tooltip": "The model the clip is for. It comes out at that model's frame rate, in the "
                                                               "nearest length it accepts, with the sound cut to match. Wire frame_count "
                                                               "into the model's length. Original = the file's own frame rate."}),
                "selection": (SELECTIONS, {"default": "cut",
                                           "tooltip": "cut: only the part between the handles comes out. mark: the whole video comes "
                                                      "out and the handles only mark a part, sent on as start_time / end_time "
                                                      "(LC H3 Redo uses them as the part to redo)."}),
                "project": ("STRING", {"default": "", "tooltip": "A Showrunner project name. With the path blank, the "
                                       "project's newest movie opens (the draft, or your latest redo). Type a path to "
                                       "use another file."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT", "INT", "FLOAT", "FLOAT", "FLOAT", "FLOAT")
    RETURN_NAMES = ("images", "audio", "fps", "frame_count", "seconds", "source_fps", "start_time", "end_time")
    OUTPUT_TOOLTIPS = ("Every frame, at the file's own size.", "The sound (silence as long as the video when the file has none).",
                       "The frames' rate: the file's own, or the model's with fit_to_model set.",
                       "How many frames come out (with audio_only on: how many the cut has).",
                       "How long the cut is, in seconds.", "The file's own frame rate, with fit_to_model set too.",
                       "Where the handles start, in seconds of the file.", "Where the handles end, in seconds of the file.")
    FUNCTION = "load"
    CATEGORY = "LC AV/io"
    DESCRIPTION = ("Loads a video file: every frame at its own size, its sound and its frame rate. Drag the two handles to keep "
                   "just a part; the start and finish frames show under the bar, and only that part is read. fit_to_model "
                   "hands it over at the frame rate and length MiniMax H3, Wan 2.2 or LTX takes. selection mark sends the whole "
                   "video and only marks the part (for LC H3 Redo). Cancel works while it loads.")

    @classmethod
    def IS_CHANGED(cls, path, audio_only=False, start_time=0.0, end_time=0.0, fit_to_model=AS_IS, selection="cut", project=""):
        p = _resolve(path if str(path or "").strip() else project_movie(project))
        try:
            st = os.stat(p)
            return f"{p}|{st.st_size}|{st.st_mtime}|{bool(audio_only)}|{start_time}|{end_time}|{fit_to_model}|{selection}"
        except OSError:
            return p

    def load(self, path, audio_only=False, start_time=0.0, end_time=0.0, fit_to_model=AS_IS, selection="cut", project=""):
        if not (path or "").strip() and str(project or "").strip():
            path = project_movie(project)
            if not path:
                raise ValueError(f"[LC Load Video] The project '{project}' has no movie yet. Make it in SR Showrunner first, "
                                 "or type a path.")
        if not (path or "").strip():
            raise ValueError("[LC Load Video] No video path came in. If it is wired to LC H3 Make, turn Make on: with "
                             "every shot made it just hands over the finished movie, nothing renders again.")
        p = _resolve(path)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"[LC Load Video] File not found: {path}")
        info = probe(p)
        src_fps = fps = float(info["fps"])
        a, b = cut_range(info, start_time, end_time)
        cut = (a, b) if a > 0 or b < info["duration"] else None  # None: the whole file, read as it always was
        if selection == "mark":  # the whole file comes out; the handles only travel on as start_time / end_time
            cut = None
        fit = fit_to_model in MODELS and not audio_only
        wide = (a, min(info["duration"], b + 0.5)) if cut and fit else cut
        if audio_only:
            images = read_one_frame(p, info, (a + b) / 2.0)
            count = max(1, int(round((b - a) * src_fps))) if cut else info["frames"]
        else:
            # model lengths go in steps (H3: 17 frames): read a little past the cut so a rounded-up length has real frames
            images = read_frames(p, info, wide)
            count = int(images.shape[0])
        audio = read_audio(p, info, wide)
        sound = audio is not None
        if not sound:  # no sound: silence as long as the video, so audio nodes after it get a real AUDIO, not None
            n = max(1, int(round(count / src_fps * 48000)))
            audio = {"waveform": torch.zeros(1, 2, n), "sample_rate": 48000}
        if fit:
            want = (b - a) if cut else count / src_fps
            images, audio, count, fps = fit_to(images, audio, src_fps, want, fit_to_model)
        what = "middle frame only (audio_only)" if audio_only else f"{count} frames"
        print(f"[LC Load Video] {os.path.basename(p)}: {what}, {info['width']} x {info['height']}, "
              f"{fps:g} fps, {'sound' if sound else 'no sound (silent track)'}"
              + (f", {a:.2f}-{b:.2f} s of {info['duration']:.2f} s" if cut else "")
              + (f", marked {a:.2f}-{b:.2f} s" if selection == "mark" else ""))
        # the bar on the node needs the file when the path came in through a wire
        return {"ui": {"lc_video": [{"path": p}]}, "result": (images, audio, fps, count, count / fps, src_fps, float(a), float(b))}


def _view_info(path):
    """/view address of a file in output / input / temp; anything else is copied into temp first."""
    full = os.path.abspath(path)
    for kind, base in (("output", folder_paths.get_output_directory()), ("input", folder_paths.get_input_directory()),
                       ("temp", folder_paths.get_temp_directory())):
        base = os.path.abspath(base)
        if full.lower().startswith(base.lower() + os.sep):
            rel = os.path.relpath(full, base)
            return {"filename": os.path.basename(rel), "subfolder": os.path.dirname(rel), "type": kind}
    tmp = folder_paths.get_temp_directory()
    os.makedirs(tmp, exist_ok=True)
    name = f"lc_preview_{uuid.uuid4().hex[:8]}{os.path.splitext(full)[1]}"
    shutil.copyfile(full, os.path.join(tmp, name))
    return {"filename": name, "subfolder": "", "type": "temp"}


class LCPreviewVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.01,
                                  "tooltip": "Frame rate for a batch of frames. A file plays at its own rate."}),
            },
            "optional": {
                "images": ("IMAGE", {"tooltip": "A batch of frames to play."}),
                "audio": ("AUDIO", {"tooltip": "Sound to play with the frames."}),
                "path": ("STRING", {"forceInput": True, "tooltip": "Or a video file to play (LC H3 Make's video, for example)."}),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "preview"
    OUTPUT_NODE = True
    CATEGORY = "LC AV/io"
    DESCRIPTION = ("Plays a video on the node: a file, or a batch of frames with its sound. Nothing is saved to your output "
                   "folder (frames are encoded to a temp file).")

    def preview(self, fps, images=None, audio=None, path=None):
        if path and str(path).strip():
            p = _resolve(path)
            if not os.path.isfile(p):
                print(f"[LC Preview Video] Nothing to play yet ({path} isn't there).")
                return {"ui": {}}
            info = _view_info(p)
        elif images is not None and len(images):
            tmp = folder_paths.get_temp_directory()
            os.makedirs(tmp, exist_ok=True)
            name = f"lc_preview_{uuid.uuid4().hex[:8]}.mp4"
            src = images if images.dim() == 4 else images[None]
            _encode_ffmpeg(src, _frame_order(len(src), False, 0), os.path.join(tmp, name), float(fps), "video/h264-mp4", 20,
                           "yuv420p", audio=audio)
            info = {"filename": name, "subfolder": "", "type": "temp"}
        else:
            return {"ui": {}}  # nothing came in (an empty path, a bypassed branch): stay quiet, don't stop the run
        info["format"] = "video/h264-mp4"
        return {"ui": {"video": [info], "gifs": [info]}}


_VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".gif", ".mpg", ".mpeg", ".wmv", ".flv", ".ts"}

try:  # the video's size before a run, for LC Size Pad 📐 (aspect: image) wired to LC Load Video
    from aiohttp import web
    from server import PromptServer

    @PromptServer.instance.routes.get("/lc_av/project_movie")
    async def _project_movie(request):
        return web.json_response({"path": project_movie(request.rel_url.query.get("project", ""))})

    @PromptServer.instance.routes.get("/lc_av/video_size")
    async def _video_size(request):
        path = _resolve(request.rel_url.query.get("path", ""))
        # video files only, and no error text back: this answers the Size Pad, nothing else
        if not path or os.path.splitext(path)[1].lower() not in _VIDEO_EXT or not os.path.isfile(path):
            return web.json_response({"error": "not found"}, status=404)
        try:
            info = probe(path)
        except Exception:
            return web.json_response({"error": "unreadable"}, status=400)
        return web.json_response({"width": info["width"], "height": info["height"], "fps": info["fps"], "frames": info["frames"],
                                  "duration": info["duration"]})

    @PromptServer.instance.routes.get("/lc_av/video_frame")
    async def _video_frame(request):
        """The trim bar's start / finish pictures: one small JPEG at t seconds."""
        path = _resolve(request.rel_url.query.get("path", ""))
        if not path or os.path.splitext(path)[1].lower() not in _VIDEO_EXT or not os.path.isfile(path):
            return web.json_response({"error": "not found"}, status=404)
        try:
            at = float(request.rel_url.query.get("t", "0"))
            jpg = await asyncio.get_running_loop().run_in_executor(None, lambda: frame_jpeg(path, probe(path), at))
        except Exception:
            jpg = b""
        if not jpg:
            return web.json_response({"error": "unreadable"}, status=400)
        return web.Response(body=jpg, content_type="image/jpeg", headers={"Cache-Control": "max-age=600"})

    @PromptServer.instance.routes.get("/lc_av/videos")
    async def _videos(request):
        """The 📂 picker on LC Load Video: video files in the output and input folders, newest first."""
        out = []
        for kind, base in (("output", folder_paths.get_output_directory()), ("input", folder_paths.get_input_directory())):
            base = os.path.abspath(base)
            for root, dirs, files in os.walk(base):
                dirs[:] = [d for d in dirs if not d.startswith(".")]
                for f in files:
                    if os.path.splitext(f)[1].lower() in _VIDEO_EXT:
                        p = os.path.join(root, f)
                        try:
                            st = os.stat(p)
                        except OSError:
                            continue
                        sub = os.path.relpath(root, base)
                        out.append({"path": p, "name": f, "subfolder": "" if sub == "." else sub.replace("\\", "/"), "type": kind,
                                    "mtime": st.st_mtime, "size": st.st_size})
        out.sort(key=lambda v: -v["mtime"])
        return web.json_response({"videos": out[:1000]})
except Exception:  # no server (tests): the node still works
    pass


NODE_CLASS_MAPPINGS = {"LCLoadVideo": LCLoadVideo, "LCPreviewVideo": LCPreviewVideo}
NODE_DISPLAY_NAME_MAPPINGS = {"LCLoadVideo": "LC Load Video 🎞️", "LCPreviewVideo": "LC Preview Video 📺"}
