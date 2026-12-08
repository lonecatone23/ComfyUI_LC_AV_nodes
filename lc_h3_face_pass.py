"""
LC H3 Face Pass: re-draws the faces of a finished MiniMax H3 shot at close-up size, then pastes them back.

Each face gets its own fixed 4:5 crop for the whole clip, scaled up to 640x800 (or 768x960 / 896x1120 when the crop is
bigger), a light H3 pass over it (the shot's own sound goes in with it, so lips stay on the words), and a feathered
paste back. Only faces from min_face_px to max_face_px are touched: bigger faces are already sharp (benched 12-07, a
face over ~220 px gets too little extra resolution and comes back softer), tiny ones get redrawn into someone else.

Run it on the raw H3 shot, before LC Relay VSR. Costs about one H3 render of a 640x800 clip per face.
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch

import comfy.model_management
import comfy.samplers
import folder_paths
import nodes
from comfy_extras.nodes_audio import VAEEncodeAudio
from comfy_extras.nodes_custom_sampler import Guider_Basic, Noise_RandomNoise, SamplerCustomAdvanced
from comfy_extras.nodes_lt import LTXVConcatAVLatent, LTXVSeparateAVLatent
from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo

from .lc_first_download import download

FPS = 24
SIZES = ((640, 800), (768, 960), (896, 1120))  # 4:5, both sides /32
FRAMING = ("Close-up of one person's face, head and shoulders, the same person, light and place as the source. "
           "One continuous shot, no cuts.")
YUNET = "face_detection_yunet_2023mar.onnx"
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
_DET = {}


def _out(node_output):
    for attr in ("args", "result"):
        v = getattr(node_output, attr, None)
        if v is not None:
            return v
    return node_output


def _detector():
    if "det" not in _DET:
        import cv2

        path = os.path.join(folder_paths.models_dir, "facerestore", YUNET)
        if not os.path.exists(path):
            download(YUNET_URL, path, "YuNet face finder", "230 KB")
        _DET["det"] = cv2.FaceDetectorYN.create(path, "", (320, 320), 0.7)
    return _DET["det"]


def _detect(frames_u8: np.ndarray, every: int = 2) -> dict:
    """{frame: [[x0, y0, x1, y1, score], ...]} on every 2nd frame (RGB uint8 in)."""
    det = _detector()
    h, w = frames_u8.shape[1:3]
    det.setInputSize((w, h))
    found = {}
    for i in range(0, frames_u8.shape[0], every):
        _, faces = det.detect(np.ascontiguousarray(frames_u8[i][..., ::-1]))
        if faces is not None and len(faces):
            found[i] = [[float(f[0]), float(f[1]), float(f[0] + f[2]), float(f[1] + f[3]), float(f[14])] for f in faces]
    return found


def _tracks(found: dict, n_frames: int, n_max: int):
    """Seeds from the sampled frame nearest the middle with the most faces, then nearest-center tracking per face."""
    keys = sorted(found)
    if not keys:
        return []
    mid = n_frames / 2
    best = max(keys, key=lambda k: (len(found[k]), -abs(k - mid)))
    seeds = []
    for b in sorted(found[best], key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True):
        if all(abs((b[0] + b[2]) / 2 - (s[0] + s[2]) / 2) > 0.8 * max(b[2] - b[0], s[2] - s[0]) for s in seeds):
            seeds.append(b)  # a second box on the same face is not a second person
        if len(seeds) == n_max:
            break
    out = []
    for s in seeds:
        cx, size = (s[0] + s[2]) / 2, s[2] - s[0]
        boxes = {}
        for k in keys:
            c = [b for b in found[k] if abs((b[0] + b[2]) / 2 - cx) < max(150, 0.8 * size)]
            if c:
                b = min(c, key=lambda b: abs((b[0] + b[2]) / 2 - cx))
                boxes[k] = b
                cx = 0.8 * cx + 0.2 * (b[0] + b[2]) / 2
        if len(boxes) >= max(2, len(keys) // 3):
            mc = float(np.median([(b[0] + b[2]) / 2 for b in boxes.values()]))
            if all(abs(mc - o[0]) > 0.6 * size for o in out):  # two tracks that merged onto one face: keep the first
                out.append((mc, boxes))
    out.sort(key=lambda t: t[0])
    return [b for _, b in out]


def _crop_box(boxes: dict, w: int, h: int):
    """One fixed 4:5 crop for the whole clip: the face's whole path, plus room around it."""
    b = np.array([v[:4] for v in boxes.values()], np.float32)
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    face = float(max(np.median(b[:, 2] - b[:, 0]), np.median(b[:, 3] - b[:, 1])))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ch = max((y1 - y0) + face * 1.2, face * 2.2 * 1.25)
    cw = max((x1 - x0) + face * 1.2, ch * 0.8)
    ch = min(cw * 1.25, h)
    cw = min(ch * 0.8, w)
    ch = cw * 1.25
    cx0 = int(round(np.clip(cx - cw / 2, 0, w - cw)))
    cy0 = int(round(np.clip(cy - ch / 2, 0, h - ch)))
    return cx0, cy0, int(cw), int(ch), (float(x0), float(y0), float(x1), float(y1)), face


def _render_size(cw: int):
    fit = [s for s in SIZES if s[0] <= cw]
    return fit[-1] if fit else SIZES[0]


def _pad_len(n: int) -> int:
    return 5 + 17 * max(0, -(-(n - 5) // 17))  # H3's 17k+5 grid


def _resize(x: torch.Tensor, w: int, h: int) -> torch.Tensor:
    """(T, H, W, C) float -> (T, h, w, C), antialiased bicubic."""
    y = torch.nn.functional.interpolate(x.permute(0, 3, 1, 2), size=(h, w), mode="bicubic", align_corners=False,
                                        antialias=True)
    return y.clamp(0, 1).permute(0, 2, 3, 1)


def _audio_for(audio, n_frames: int):
    """The shot's sound cut / padded to n_frames (silence when there is none)."""
    sr = 48000
    if audio is not None and isinstance(audio, dict) and audio.get("waveform") is not None:
        wav, sr = audio["waveform"][:1].float(), int(audio["sample_rate"])
    else:
        wav = torch.zeros(1, 2, 1)
    need = int(round(n_frames * sr / FPS))
    if wav.shape[-1] < need:
        wav = torch.nn.functional.pad(wav, (0, need - wav.shape[-1]))
    return {"waveform": wav[..., :need].contiguous(), "sample_rate": sr}


def _blend_mask(cw, ch, x, y, face_box, face_px):
    fx0, fy0, fx1, fy1 = face_box
    pad = face_px * 0.35
    m = np.zeros((ch, cw), np.float32)
    m[int(max(0, fy0 - pad - y)):int(min(ch, fy1 + pad - y)), int(max(0, fx0 - pad - x)):int(min(cw, fx1 + pad - x))] = 1
    import cv2

    m = cv2.GaussianBlur(m, (0, 0), max(2.0, face_px * 0.12))
    return torch.from_numpy(m)[None, :, :, None]


def _color_lock(orig: torch.Tensor, new: torch.Tensor, m: torch.Tensor, keep_contrast: bool = True,
                smooth: int = 9) -> torch.Tensor:
    """Matches the re-drawn face's color to the original's, frame by frame, inside the blend mask (weighted by it).
    Lab space: a and b (red-green, yellow-blue) get the original's mean and spread, so local redness (cheeks, nose) is
    pulled back too, not only an overall tint. L gets the original's mean; with keep_contrast its spread stays as the
    re-draw made it (that is the new detail). The per-frame numbers are smoothed over `smooth` frames: no flicker.
    orig/new: [n, h, w, 3] floats 0-1; m: [1, h, w, 1]. Returns the corrected `new`."""
    import cv2

    w = m[0, :, :, 0].numpy().astype(np.float64)
    w = w / max(w.sum(), 1e-6)
    lab_o = [cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2LAB) for f in orig.numpy().astype(np.float32)]
    lab_n = [cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2LAB) for f in new.numpy().astype(np.float32)]

    def stats(labs):
        mu = np.stack([(l.reshape(-1, 3) * w.reshape(-1, 1)).sum(0) for l in labs])
        sd = np.stack([np.sqrt(((l.reshape(-1, 3) - u) ** 2 * w.reshape(-1, 1)).sum(0)) for l, u in zip(labs, mu)])
        return mu, sd

    def blur(a):
        if smooth <= 1 or len(a) < 2:
            return a
        k = np.ones(smooth) / smooth
        pad = np.pad(a, ((smooth // 2, smooth // 2), (0, 0)), mode="edge")
        return np.stack([np.convolve(pad[:, c], k, mode="valid") for c in range(a.shape[1])], 1)[:len(a)]

    mu_o, sd_o = (blur(s) for s in stats(lab_o))
    mu_n, sd_n = (blur(s) for s in stats(lab_n))
    gain = np.clip(sd_o / np.maximum(sd_n, 1e-3), 0.5, 2.0)
    if keep_contrast:
        gain[:, 0] = 1.0
    out = []
    for i, l in enumerate(lab_n):
        l2 = (l - mu_n[i]) * gain[i] + mu_o[i]
        l2[..., 0] = np.clip(l2[..., 0], 0, 100)
        out.append(np.clip(cv2.cvtColor(l2.astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1))
    return torch.from_numpy(np.stack(out))


class LCH3FacePass:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The frames of one finished H3 shot, at its own size (before any upscale)."}),
                "model": ("MODEL", {"tooltip": "The H3 FL2VA model with the Turbo LoRA, the same one that made the shot."}),
                "clip": ("CLIP", {"tooltip": "The H3 text encoder."}),
                "video_vae": ("VAE", {"tooltip": "The H3 video VAE."}),
                "audio_vae": ("VAE", {"tooltip": "The H3 audio VAE."}),
                "prompt": ("STRING", {"multiline": True, "default": "",
                                      "tooltip": "The shot's own action text (place, camera, the line and its timing). "
                                                 "A close-up framing line is added in front of it."}),
                "strength": ("FLOAT", {"default": 0.60, "min": 0.20, "max": 0.90, "step": 0.05,
                                       "tooltip": "How much each face is re-drawn. 0.60 pulls the softness out and keeps "
                                                  "the person. Higher starts to change who it is."}),
                "max_face_px": ("INT", {"default": 220, "min": 64, "max": 2048, "step": 4,
                                        "tooltip": "Faces bigger than this are left alone: they are already sharp and "
                                                   "come back softer (they get too little extra resolution)."}),
                "max_face_pct": ("INT", {"default": 20, "min": 5, "max": 100, "step": 1,
                                         "tooltip": "Faces wider than this % of the frame's short side are left alone: "
                                                    "that is a close-up, and the re-draw reddens the skin. Medium and "
                                                    "wide shots sit around 10%."}),
                "min_face_px": ("INT", {"default": 80, "min": 16, "max": 1024, "step": 4,
                                        "tooltip": "Faces smaller than this are left alone: too few pixels, the re-draw "
                                                   "turns them into someone else."}),
                "max_faces": ("INT", {"default": 2, "min": 1, "max": 4,
                                      "tooltip": "The biggest faces in the shot, each one its own pass (~1 min each on a 5090)."}),
                "seed": ("INT", {"default": 811, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "The shot's sound. With it the lips stay on the words."}),
                "color_lock": ("BOOLEAN", {"default": True,
                                           "tooltip": "Matches the new face's skin color to the original, frame by frame. "
                                                      "Stops the redness a strong re-draw adds to cheeks and nose."}),
                "redraw_size": (["auto", "640x800", "768x960", "896x1120"], {
                    "default": "auto",
                    "tooltip": "The size each face is re-drawn at. auto = the smallest that fits (fast, fine for small "
                               "faces). Faces over ~100 px need about 3x to gain detail: 896x1120 gets there, at "
                               "about 2.5-3x the time."}),
                "steps": ("INT", {"default": 3, "min": 2, "max": 12,
                                  "tooltip": "Sampling steps for the re-draw (from strength down to 0). More steps make "
                                             "more new detail; the sampling part of the time grows with them."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "info")
    FUNCTION = "run"
    CATEGORY = "LC AV/H3 Long Video"
    DESCRIPTION = ("Re-draws each face of an H3 shot at close-up size and pastes it back. Only faces from min_face_px "
                   "to max_face_px (default 80 to 220), and no wider than max_face_pct of the frame, are touched: medium and wide "
                   "shots. Use it on the raw shot, before LC Relay VSR.")

    def run(self, images, model, clip, video_vae, audio_vae, prompt, strength, max_face_px, min_face_px, max_faces, seed,
            audio=None, max_face_pct=20, color_lock=True, redraw_size="auto", steps=3):
        t_all = time.time()
        n, H, W = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
        frames_u8 = (images[..., :3].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        tracks = _tracks(_detect(frames_u8), n, int(max_faces))
        out = images.clone().cpu()
        lines = []
        s = float(strength)
        st = max(2, int(steps))
        if st == 3:
            sigmas = torch.tensor([s, s * 0.7, s * 0.35, 0.0], dtype=torch.float32)  # the benched 12-07 schedule
        else:
            sigmas = torch.linspace(s, 0.0, st + 1, dtype=torch.float32)
        lp = _pad_len(n)
        for k, boxes in enumerate(tracks, 1):
            comfy.model_management.throw_exception_if_processing_interrupted()
            x, y, cw, ch, fbox, face = _crop_box(boxes, W, H)
            if face > max_face_px:
                lines.append(f"face {k}: ~{face:.0f} px, over {max_face_px}: left as it is (already sharp)")
                continue
            pct = 100.0 * face / min(W, H)
            if pct > max_face_pct:
                lines.append(f"face {k}: ~{face:.0f} px = {pct:.0f}% of the frame, over {max_face_pct}%: "
                             f"left as it is (close-up)")
                continue
            if face < min_face_px:
                lines.append(f"face {k}: ~{face:.0f} px, under {min_face_px}: left as it is (too small)")
                continue
            t0 = time.time()
            if redraw_size and redraw_size != "auto":
                rw, rh = (int(v) for v in redraw_size.split("x"))
            else:
                rw, rh = _render_size(cw)
            crop = images[:, y:y + ch, x:x + cw, :3].cpu().float()
            crop = torch.cat([crop, crop[-1:].expand(lp - n, -1, -1, -1)]) if lp > n else crop
            pixels = _resize(crop, rw, rh)
            v_lat = {"samples": video_vae.encode(pixels)}
            a_lat = _out(VAEEncodeAudio.execute(audio_vae, _audio_for(audio, lp)))[0]
            latent = _out(LTXVConcatAVLatent.execute(v_lat, a_lat))[0]
            positive = _out(MiniMaxH3ImageToVideo.execute(clip, video_vae, FRAMING + "\n\n" + (prompt or "").strip(),
                                                          rw, rh, lp))[0]
            guider = Guider_Basic(model)
            guider.set_conds(positive)
            lat = _out(SamplerCustomAdvanced.execute(Noise_RandomNoise(int(seed) + k - 1), guider,
                                                     comfy.samplers.sampler_object("euler"), sigmas, latent))[0]
            vid = _out(LTXVSeparateAVLatent.execute(lat))[0]
            dec = nodes.VAEDecodeTiled().decode(video_vae, vid, 512, 64, 64, 8)[0]
            if dec.ndim == 5:
                dec = dec.reshape(-1, *dec.shape[-3:])
            face_frames = _resize(dec[:n, :, :, :3].float().cpu(), cw, ch)
            m = _blend_mask(cw, ch, x, y, fbox, face)
            reg = out[:, y:y + ch, x:x + cw, :3]
            if color_lock:
                face_frames = _color_lock(reg.float(), face_frames, m)
            out[:, y:y + ch, x:x + cw, :3] = reg * (1 - m) + face_frames * m
            lines.append(f"face {k}: ~{face:.0f} px, crop {cw}x{ch} -> {rw}x{rh} ({rw / cw:.2f}x), {time.time() - t0:.0f} s")
        if not tracks:
            lines.append("no face found: frames passed through")
        info = f"LC H3 Face Pass, {n} frames, strength {s:g}, {st} steps, {time.time() - t_all:.0f} s\n" + "\n".join(lines)
        print("[LC H3] " + info.replace("\n", " | "))
        return (out, info)


NODE_CLASS_MAPPINGS = {"LCH3FacePass": LCH3FacePass}
NODE_DISPLAY_NAME_MAPPINGS = {"LCH3FacePass": "LC H3 Face Pass (BETA) 🙂"}
