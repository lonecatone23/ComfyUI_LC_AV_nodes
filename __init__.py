"""
ComfyUI_LC_AV_nodes — LC Audio_Video Nodes by lonecatone23

Companion pack to ComfyUI_LC123_nodes. Separate repo, separate Registry name.

https://github.com/lonecatone23
https://ko-fi.com/lonecatone
"""

import os as _os

_PACK_DIR = _os.path.dirname(_os.path.abspath(__file__))
_nested = _os.path.join(_PACK_DIR, "ComfyUI_LC_AV_nodes", "__init__.py")
if _os.path.isfile(_nested):
    print(
        "[LC AV] WARNING: nested pack folder detected. "
        f"{_nested} will be ignored. Unzip so __init__.py sits in {_PACK_DIR}"
    )

NODE_CLASS_MAPPINGS = {}
_FAILED = []  # modules that did not load (shown in full, and counted on the banner line)
NODE_DISPLAY_NAME_MAPPINGS = {}


def _load(module_name: str) -> None:
    """Import a submodule and merge its mappings. Log and skip on failure."""
    import importlib
    import traceback

    try:
        mod = importlib.import_module(f".{module_name}", __name__)
        maps = getattr(mod, "NODE_CLASS_MAPPINGS", None) or {}
        disp = getattr(mod, "NODE_DISPLAY_NAME_MAPPINGS", None) or {}
        NODE_CLASS_MAPPINGS.update(maps)
        NODE_DISPLAY_NAME_MAPPINGS.update(disp)
    except Exception as e:
        _FAILED.append(module_name)
        print(f"[LC AV] ! failed to load {module_name}: {e}")
        traceback.print_exc()


_load("lc_av_pipe")
_load("lc_create_video")
_load("lc_save_video")
_load("lc_load_video")
_load("lc_tiny_vae")
_load("lc_final_frame")
_load("lc_load_audio")
_load("lc_audio_duration")
_load("lc_audio_crop")
_load("lc_audio_channel")
_load("lc_audio_separate")
_load("lc_audio_eq")
_load("lc_audio_volume")
_load("lc_audio_split")
_load("lc_audio_mix")
_load("lc_foley")
_load("lc_tts_engine")
_load("lc_dialogue")
_load("lc_audio_leveler")
_load("lc_transcribe")
_load("lc_voice_design")
_load("lc_voice_load")
_load("lc_save_audio")
_load("lc_voice_shape")
_load("lc_h3_voice")
_load("lc_h3_dialogue")
_load("lc_voice_changer")
_load("lc_audio_trim")
_load("lc_audio_join")
_load("lc_audio_speed")
_load("lc_voice_clean")
_load("lc_audio_space")
_load("lc_audio_beats")
_load("lc_audio_midi")
_load("lc_vae_decode")
_load("lc_latent_size")
_load("lc_h3_segment")
_load("lc_h3_extend")
_load("lc_h3_clip_window")
_load("lc_h3_anchor")  # the Story board's 📌 Set anchor (a route, no node)
_load("lc_h3_upscale")
_load("lc_h3_face_pass")
_load("lc_h3_ultimate_upscale")
_load("lc_h3_refs")
_load("lc_h3_refmod")
_load("lc_h3_audio_sync")
_load("lc_h3_story")
_load("lc_h3_project_files")  # a project's own copies of everything it uses (routes, no node)
_load("lc_h3_project_settings")  # what a run used, written into the project folder
_load("lc_h3_story_cards")
_load("lc_h3_cutout")  # cast and prop cards on plain grey (a route, no node)
_load("lc_h3_library")  # ready-made card pictures (routes, no node)
_load("lc_h3_story_write")
_load("lc_h3_project_io")  # 📦 Export / 📥 Import on LC H3 Story (routes, no node)
_load("lc_h3_make")
_load("lc_frame_interpolate")
_load("lc_h3_destutter")
_load("lc_h3_redo")
_load("lc_h3_line_cuts")
_load("lc_sound_pipe")
_load("lc_h3_lipsync_plan")

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]

try:  # the Lonecat banner (first LC pack to load) or this pack's one line under it
    from .lc_banner import pack_version as _pv, show as _banner

    _banner("LC AV", _pv(_PACK_DIR), len(NODE_CLASS_MAPPINGS), len(_FAILED))
except Exception as _banner_e:
    print(f"[LC AV] {len(NODE_CLASS_MAPPINGS)} nodes ({_banner_e})")
