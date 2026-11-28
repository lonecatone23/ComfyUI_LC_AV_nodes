"""
The voice models LC AV keeps on the card (IndexTTS-2, Maya1, the Voice Changer, Whisper) live in their own caches,
which ComfyUI's model manager can't see. On an 8 GB card that meant: Script, then Voice Clone in the same session, and
IndexTTS-2 (about 5 GB) was still sitting there when the Voice Changer loaded; past 8 GB Windows ends the process.

- make_room(owner, need_gb): before a model loads, the other LC AV voice models are unloaded when the card has less
  free than this one needs. A big card keeps them all cached, as before.
- ComfyUI's own unload (the Unload models button, /free, or ComfyUI freeing VRAM for its models) clears them too.
"""

from __future__ import annotations

_UNLOADERS = {}  # name -> unload()


def register(name, unload):
    _UNLOADERS[name] = unload


def unload_all(except_name=None):
    for name, fn in list(_UNLOADERS.items()):
        if name != except_name:
            try:
                fn()
            except Exception as e:
                print(f"[LC AV] could not unload {name}: {e}")


def _free_gb():
    import torch

    if not torch.cuda.is_available():
        return None
    try:
        free, _total = torch.cuda.mem_get_info()
        return free / 2**30
    except Exception:
        return None


def make_room(owner, need_gb):
    """Unload the other LC AV voice models when the card has less than need_gb free (GPU only)."""
    free = _free_gb()
    if free is None or free >= need_gb:
        return
    unload_all(except_name=owner)
    after = _free_gb()
    print(f"[LC AV] {owner}: {free:.1f} GB free, needs about {need_gb:.1f} GB: other voice models unloaded"
          + (f" ({after:.1f} GB free now)" if after is not None else ""))


def _hook_comfy_unload():
    """ComfyUI frees VRAM with unload_all_models() (the Unload models button, /free) and free_memory() (room for its own
    models): our caches go with it."""
    try:
        import comfy.model_management as mm
    except Exception:
        return
    if getattr(mm, "_lc_av_unload_hook", False):
        return
    mm._lc_av_unload_hook = True
    orig_unload_all = mm.unload_all_models

    def unload_all_models(*a, **k):
        unload_all()
        return orig_unload_all(*a, **k)

    mm.unload_all_models = unload_all_models
    orig_free = mm.free_memory

    def free_memory(memory_required, device, *a, **k):
        r = orig_free(memory_required, device, *a, **k)
        try:
            if getattr(device, "type", str(device)) != "cpu" and mm.get_free_memory(device) < memory_required:
                unload_all()  # ComfyUI's own models are out and it still needs room: ours go too
        except Exception:
            pass
        return r

    mm.free_memory = free_memory


_hook_comfy_unload()
