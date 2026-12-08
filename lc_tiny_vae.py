"""LC Tiny VAE (Down)loader: the tiny video VAE for live previews / fast decodes, fetched on first use.

Looks in models/vae and models/vae_approx. Found and right: loads it. Missing: downloads it to vae_approx (LC toast +
Stop). Found but the wrong file (a renamed copy, the 2D preview version, a cut download): a "Wrong VAE" toast names it,
it is kept as <name>.wrong and the right one downloads.
"""

from __future__ import annotations

import os

import folder_paths

from .lc_first_download import _mb, download

BASE = "https://github.com/madebyollin/taehv/raw/main/safetensors/"

# name -> (bytes, what it is for). Only tiny VAEs ComfyUI's own VAE code reads.
TINY_VAES = {
    "taeh3.safetensors": (22709752, "MiniMax H3"),
    "taehv.safetensors": (22642902, "HunyuanVideo"),
    "taeltx_2.safetensors": (23531296, "LTX 2"),
}
FOLDERS = ("vae_approx", "vae")


def _notice(text):
    print(f"[LC] {text}")
    try:
        from server import PromptServer

        PromptServer.instance.send_sync("lc.notice", {"detail": text})
    except Exception:
        pass


def _is_good(path, size):
    if os.path.getsize(path) != size:
        return False
    try:
        from safetensors import safe_open

        with safe_open(path, "pt") as f:
            return "decoder.22.bias" in f.keys()
    except Exception:
        return False


def _short(path):
    """models/<folder>/<file> for the toast, the full path when it lives elsewhere."""
    p = os.path.abspath(path).replace("\\", "/")
    i = p.lower().rfind("/models/")
    return p[i + 1:] if i >= 0 else p


def ensure(name):
    size, _ = TINY_VAES[name]
    found = []
    for folder in FOLDERS:
        p = folder_paths.get_full_path(folder, name)
        if p and p not in found:
            found.append(p)
    for p in found:
        if _is_good(p, size):
            return p
    for p in found:
        wrong = p + ".wrong"
        _notice(f"Wrong VAE: {_short(p)} is not the real {name} ({_mb(os.path.getsize(p))}, should be {_mb(size)}). "
                f"Kept as {os.path.basename(wrong)}. Downloading the right one.")
        if os.path.exists(wrong):
            os.remove(wrong)
        os.replace(p, wrong)
    dest = os.path.join(folder_paths.get_folder_paths("vae_approx")[0], name)
    download(BASE + name, dest, f"{name} (tiny VAE)")
    if not _is_good(dest, size):
        raise RuntimeError(f"{name} downloaded but does not match the expected file. Delete it and try again.")
    return dest


class LCTinyVAELoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "vae_name": (list(TINY_VAES), {
                "default": "taeh3.safetensors",
                "tooltip": "Tiny VAE for live previews and fast decodes: taeh3 = MiniMax H3, taehv = HunyuanVideo, "
                           "taeltx_2 = LTX 2. Looks in models/vae and models/vae_approx; missing = downloads to "
                           "vae_approx (about 23 MB). A wrong file with the same name is kept as .wrong and replaced."}),
        }}

    RETURN_TYPES = ("VAE",)
    RETURN_NAMES = ("vae",)
    FUNCTION = "load"
    CATEGORY = "LC AV/io"
    DESCRIPTION = ("Loads a tiny video VAE (taeh3, taehv, taeltx_2) from models/vae or models/vae_approx. "
                   "Missing or wrong file: downloads the right one first, with a toast.")

    def load(self, vae_name):
        import comfy.sd
        import comfy.utils

        path = ensure(vae_name)
        sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
        vae = comfy.sd.VAE(sd=sd, metadata=metadata)
        vae.throw_exception_if_invalid()
        vae.patcher.cached_patcher_init = (comfy.sd.load_vae_patcher, (path, metadata, None))
        return (vae,)


NODE_CLASS_MAPPINGS = {"LCTinyVAELoader": LCTinyVAELoader}
NODE_DISPLAY_NAME_MAPPINGS = {"LCTinyVAELoader": "LC Tiny VAE (Down)loader"}
