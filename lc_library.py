"""LC Showrunner Library: ComfyUI/input/LC Showrunner Library, the one place for reusable assets.

    Characters/<Name>/   everything about one person: headshot, outfits, voice clips, RefMods
    Outfits/             clothes anyone can wear
    Locations/           places (pictures, 360 panoramas), shared by every project
    Props/               anything else reused

It lives in input/ so ComfyUI can show its pictures. RefMods (.safetensors) and voice clips inside it are found by the
RefMod and voice nodes too, next to models/refmods and models/voices. Folders starting with "_" stay hidden in pickers.
"""
import os

NAME = "LC Showrunner Library"
SECTIONS = ("Characters", "Outfits", "Locations", "Props")


def root() -> str:
    import folder_paths

    return os.path.join(folder_paths.get_input_directory(), NAME)


def ensure() -> str:
    r = root()
    try:
        for s in SECTIONS:
            os.makedirs(os.path.join(r, s), exist_ok=True)
    except OSError:
        pass
    return r


def hidden(rel: str) -> bool:
    """A path inside a folder that starts with "_" (or another pack's graph_presets) stays out of the pickers."""
    parts = str(rel).replace("\\", "/").split("/")[:-1]
    return any(p.startswith("_") or p == "graph_presets" for p in parts)


def register(folder: str, default_dir: str, exts=None):
    """Adds the library to a ComfyUI model folder type (after the default folder, so saves still go there)."""
    import folder_paths

    lib = ensure()
    if folder not in folder_paths.folder_names_and_paths:
        folder_paths.folder_names_and_paths[folder] = ([default_dir], set(exts or ()))
    paths = folder_paths.folder_names_and_paths[folder][0]
    if os.path.normcase(lib) not in {os.path.normcase(p) for p in paths}:
        paths.append(lib)
