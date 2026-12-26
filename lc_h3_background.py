"""
Background sound for LC H3 Make: H3's own sound of a place, under all of that place's shots.

A 🎙 line is locked into the shot's sound, so there is dead silence behind the voice, and whatever H3 adds jumps in when the
lips stop. A shot without a line has the place's real sound (H3 makes it with the picture). So, when the movie is joined:
  1. a shot with a recorded line keeps that line and any other words H3 says in it,
  2. each place's sound is taken from its own quiet shots and runs under all of its shots,
  3. one volume moves all of it, the quiet shots too.
Nothing is made or changed in the takes: another volume only joins the movie again.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

VOLUME_DB = -30.0  # under the voices (user, 2026-12-24, on the finished film with its music)
PITCHED_DB = 22.0  # a sound this far above the shot's usual ones is not the place (see _calm_parts)
HUM_KEEP = 0.25  # H3 puts mains hum into rooms; none at all sounds fake (user), so a quarter stays
VERSION = 4  # another recipe joins the movie again
_EMPTY = "quiet natural ambience"  # what LC H3 Story writes for a place card without a sound
_NOT_A_PLACE = re.compile(r"\s*(?:The only voice is the quoted line\.|Nobody speaks\.)\s*$")


def _seg():
    from . import lc_h3_segment

    return lc_h3_segment


def _read(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _setting_path(folder: str) -> str:
    return os.path.join(_seg().work_dir(folder), "background.json")


def setting(folder: str) -> dict:
    """{"on", "db"} as the last Run had it, so putting an older take back joins the movie with the same background."""
    d = _read(_setting_path(folder))
    return {"on": bool(d.get("on")), "db": float(d.get("db", VOLUME_DB))}


def set_for(folder: str, on: bool, db: float) -> None:
    now = {"on": bool(on), "db": float(db)}
    path = _setting_path(folder)
    if now == _read(path) or (not on and not os.path.exists(path)):  # a project that never had it stays as it was
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(now, f)


def ids(folder: str) -> list:
    """What the joined movie's background is made of (the takes are compared already), so a Run knows when to join again."""
    s = setting(folder)
    return [VERSION, s["db"]] if s["on"] else []


# ---- sound ----

def _levels(x: np.ndarray, sr: int, sec: float = 0.05) -> np.ndarray:
    hop = max(1, int(sr * sec))
    mono = x.mean(axis=0)
    n = len(mono) // hop
    return np.sqrt((mono[:n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-9 if n else np.full(1, 1e-9)


def _steady(x: np.ndarray, sr: int) -> float:
    """The level of the steady sound: the middle one of its 50 ms pieces."""
    return float(np.median(_levels(x, sr)))


def _speech(x: np.ndarray, sr: int) -> float | None:
    """How loud the voice is while it speaks (the pauses left out)."""
    e = _levels(x, sr, 0.02)
    return float(np.sqrt((e[e > e.max() * 0.1] ** 2).mean())) if e.max() > 1e-4 else None


def _other_words(x: np.ndarray, sr: int, spans: list) -> list:
    """[(start, end)] of what is said outside the recorded lines. H3 said "Quiet on set" once more before the line and only
    the rain was left under the moving lips (user, 2026-12-25). Words are nearly as loud as the line and have a voice's
    pitch; rain, steps and cups lack one or the other."""
    from math import gcd

    from scipy import signal

    rate, n, hop = 16000, 640, 320  # 40 ms windows, 20 ms apart
    g = gcd(rate, int(sr))
    m = signal.resample_poly(x.mean(axis=0), rate // g, int(sr) // g)
    if len(m) < n:
        return []
    m = signal.sosfilt(signal.butter(4, [150, 3500], "bandpass", fs=rate, output="sos"), m)  # wind and rumble sit lower
    line = [m[max(0, int(a * rate)):max(0, int(b * rate))] for a, b in spans]
    line = np.concatenate(line)[None] if line else np.zeros((1, 0))
    voice = _speech(line, rate) if line.shape[1] >= n else None
    if not voice:
        return []
    win = np.lib.stride_tricks.sliding_window_view(m, n)[::hop]
    t = np.arange(len(win)) * hop / rate
    loud = np.sqrt((win ** 2).mean(axis=1)) > voice * 10 ** (-18 / 20)
    for a, b in spans:
        loud &= (t < a - 0.04) | (t > b + 0.06)
    at = np.flatnonzero(loud)
    if not len(at):
        return []
    han = np.hanning(n)
    power = lambda w: np.fft.irfft(np.abs(np.fft.rfft(w, 2 * n)) ** 2)[..., :n // 2]
    w = win[at]
    own, ref = power((w - w.mean(axis=1, keepdims=True)) * han), power(han)
    same = own / (own[:, :1] + 1e-12) / (ref / ref[0])
    dip = np.minimum.accumulate(same, axis=1)  # a pitch comes back after a dip, dull noise only fades
    pitch = ((same > 0.6) & (same - dip > 0.5))[:, rate // 500:rate // 75].any(axis=1)
    out = []
    for k in np.split(np.arange(len(at)), np.flatnonzero(np.diff(at) > 10) + 1):  # gaps up to 0.2 s are inside a word
        if pitch[k].sum() >= 5 and len(k) >= 8:
            out.append((float(t[at[k[0]]]) - 0.1, float(t[at[k[-1]]]) + 0.14))
    return out


def _hum_down(x: np.ndarray, sr: int) -> np.ndarray:
    """The tones of 50 or 60 Hz mains hum that stand clear of the sound around them, turned down to HUM_KEEP."""
    from scipy import signal

    n = 16384
    if x.shape[1] < 2 * n:
        return x
    win = np.lib.stride_tricks.sliding_window_view(x.mean(axis=0), n)[::n // 4] * np.hanning(n)
    d = 10 * np.log10(np.median(np.abs(np.fft.rfft(win)) ** 2, axis=0) + 1e-14)
    best = []
    for base in (50, 60):
        found = []
        for f in range(base, 1601, base):
            i = int(round(f * n / sr))
            over = d[i - 1:i + 2].max() - np.median(np.r_[d[max(0, i - 20):i - 3], d[i + 4:i + 21]])
            if over > 6:
                found.append((f, over))
        if sum(o for _, o in found) > sum(o for _, o in best):
            best = found
    y = x.astype(np.float64)
    for f, _ in best:
        b, a = signal.iirnotch(f, max(8, f / 9), sr)
        y = signal.filtfilt(b, a, y, axis=-1)
    return (y + HUM_KEEP * (x - y)).astype(np.float32)


def _calm_parts(x: np.ndarray, sr: int) -> list:
    """The stretches of a shot (1 s or longer) without a sound that has a pitch of its own: a meow, a voice, a ring, music.
    Lonecat's meow was cut into the rain and came back all through the film (user, 2026-12-25). A tone the shot has all the
    time is the place itself and stays. Measured peak over the shot's usual sound: rain, waves, a busy cafe and a clock up
    to 18 dB, a meow, a scream and voices 33 to 43."""
    from scipy.ndimage import median_filter

    n, hop = 4096, sr // 20
    if x.shape[1] < sr + n:
        return []
    win = np.lib.stride_tricks.sliding_window_view(x.mean(axis=0), n)[::hop] * np.hanning(n)
    f = np.fft.rfftfreq(n, 1 / sr)
    p = 10 * np.log10(np.abs(np.fft.rfft(win)[:, (f >= 200) & (f <= 3000)]) ** 2 + 1e-14)
    usual = np.median(p, axis=0)
    peak = (p - median_filter(p, size=(1, 31)) - np.maximum(usual - median_filter(usual, size=31), 0)).max(axis=1)
    edge = int(0.15 * sr)  # it starts and fades a little outside the frames that show it
    parts, a = [], 0
    for k in np.flatnonzero(peak > PITCHED_DB):
        b = max(0, k * hop - edge)
        if b - a >= sr:
            parts.append(x[:, a:b])
        a = max(a, k * hop + n + edge)
    if not a:
        return [x]
    return parts + ([x[:, a:]] if x.shape[1] - a >= sr else [])


def _same_tone(cut: list, sr: int) -> list:
    """Every piece gets the tone of their average (1/3 octave wide, 12 dB at most). Rain pieces jumped up to 12 dB in the
    highs where they met, and that was heard as a cut (user, 2026-12-24)."""
    n = cut[0].shape[1]
    f = np.fft.rfftfreq(n, 1 / sr)
    mids = 40.0 * 2 ** (np.arange(0, 28) / 3)
    mids = mids[mids < sr * 0.45]
    spec = [np.fft.rfft(b, axis=-1) for b in cut]
    band = np.array([[10 * np.log10(np.mean(np.abs(s[:, (f >= m / 1.123) & (f < m * 1.123)]) ** 2) + 1e-12) for m in mids] for s in spec])
    fix = np.clip(band.mean(axis=0) - band, -12, 12)
    curve = lambda g: 10 ** (np.interp(np.log2(np.maximum(f, 1.0)), np.log2(mids), g) / 20)
    return [np.fft.irfft(s * curve(g), n, axis=-1).astype(np.float32) for s, g in zip(spec, fix)]


def _pieces(shots: list, n: int, sr: int) -> np.ndarray:
    """Steady sound (rain, a room): the 8 calmest one-second pieces, all equally loud, shuffled, a quarter second blended."""
    size, mix = sr, sr // 4
    cut = [x[:, i:i + size] for x in shots for i in range(0, x.shape[1] - size + 1, size // 2)]
    rms = lambda b: float(np.sqrt((b ** 2).mean())) + 1e-9
    cut = [b / rms(b) for b in sorted(cut, key=lambda b: np.abs(b).max() / rms(b))[:8]]
    cut = [b / rms(b) for b in _same_tone(cut, sr)]
    rng, ramp = np.random.default_rng(3), np.sqrt(np.linspace(0, 1, mix, dtype=np.float32))
    out, pos, last = np.zeros((2, n + 2 * size), np.float32), 0, -1
    while pos < n + mix:
        j = int(rng.integers(len(cut)))
        j = (j + 1) % len(cut) if j == last else j
        last, b = j, cut[j].copy()
        b[:, :mix] *= ramp
        b[:, -mix:] *= ramp[::-1]
        out[:, pos:pos + size] += b
        pos += size - mix
    return out[:, mix:mix + n]


def _whole(x: np.ndarray, n: int, sr: int) -> np.ndarray:
    """Sound that comes and goes (waves): the whole shot over and over, one second blended."""
    x = x[:, sr // 10:-(sr // 10)]
    mix, size = min(sr, x.shape[1] // 3), x.shape[1]
    ramp = np.sin(np.linspace(0, np.pi / 2, mix, dtype=np.float32))
    b = x.copy()
    b[:, :mix] *= ramp
    b[:, -mix:] *= ramp[::-1]
    out, pos = np.zeros((2, n + 2 * size), np.float32), 0
    while pos < n + mix:
        out[:, pos:pos + size] += b
        pos += size - mix
    out = out[:, mix:mix + n]
    return out / _steady(out, sr)


def _bed(shots: list, n: int, sr: int) -> np.ndarray:
    """n samples of the place, its steady level at 1."""
    swing = []
    for x in shots:
        e = 20 * np.log10(_levels(x, sr, 0.25))
        swing.append(float(np.percentile(e, 90) - np.percentile(e, 10)))
    k = int(np.argmin(swing))
    if swing[k] > 8.0 and shots[k].shape[1] >= 2 * sr:  # even its calmest shot rises and falls: that is the sound
        return _whole(shots[k], n, sr)
    out = _pieces(shots, n, sr)
    return out / _steady(out, sr)


# ---- the movie ----

def _sounds(shot: dict) -> set:
    """The sounds the place card names, one by one: "rain against the window, a quiet cafe" -> two."""
    m = re.search(r"^Sound:\s*(.+)$", str(shot.get("action") or ""), re.M)
    text = _NOT_A_PLACE.sub("", m.group(1)).strip().rstrip(".").lower() if m else ""
    return {p.strip() for p in text.split(",") if p.strip()} - {_EMPTY, ""}


def line_spans(folder: str, meta: dict) -> list:
    """[(start, end)] in seconds of the recorded lines in a take. Takes from before 0.7.28 don't say how long the line
    is: the story knows its file."""
    if meta.get("line_spans"):
        lead = float(meta.get("lead_frames") or 0) / _seg().FPS
        return [(float(a) - lead, float(b) - lead) for a, b in meta["line_spans"]]
    lead = float(meta.get("lead_frames") or 0) / _seg().FPS
    starts = [float(m.group(1)) for m in (re.search(r"^(?!recording).* at (\d+(?:\.\d+)?) s$", str(t)) for t in meta.get("locked_lines") or []) if m]
    if len(starts) != 1 or not meta.get("shot_id"):
        return []
    shots = _read(os.path.join(folder, "story.json")).get("shots") or []
    slot = next((s.get("line_audio") for s in shots if isinstance(s, dict) and s.get("id") == meta["shot_id"]), None)
    sec = float((slot or {}).get("seconds") or 0) if isinstance(slot, dict) else 0.0
    return [(starts[0] - lead, starts[0] - lead + sec + 0.35)] if sec else []  # the story's number is up to 0.3 s short of the file


def _talks(shot: dict) -> bool:
    return bool(_seg()._SPOKEN.search(str(shot.get("action") or "")))


def _edges(x: np.ndarray, sr: int) -> np.ndarray:
    """A shot's own sound comes in and goes over 0.15 s, while the background makes room for it."""
    n = min(int(sr * 0.15), x.shape[1] // 3)
    x = x.copy()
    if n:
        ramp = np.sin(np.linspace(0, np.pi / 2, n, dtype=np.float32))
        x[:, :n] *= ramp
        x[:, -n:] *= ramp[::-1]
    return x


class Mixer:
    """clean(i, sound) for every shot of the join, then lay(sound, cuts) once on the joined sound."""

    def __init__(self, folder: str, segs: list, sr: int):
        self.sr, self.note, self.on = sr, "", setting(folder)["on"]
        self.gain, self.keep, self.place, self.share = {}, {}, {}, {}
        if not self.on:
            return
        seg = _seg()
        plan = _read(os.path.join(folder, "plan.json")).get("shots") or []
        shot = lambda i: plan[i - 1] if 0 < i <= len(plan) and isinstance(plan[i - 1], dict) else {}
        sound, voices, quiet, words = {}, [], {}, {}
        for m in segs:
            i = m["index"]
            name = str(shot(i).get("place_name") or "")
            self.place[i] = name
            words.setdefault(name, set()).update(_sounds(shot(i)))
            if m.get("locked_lines"):
                self.keep[i] = line_spans(folder, m)
            if m.get("locked_lines") or not _talks(shot(i)):
                sound[i] = seg._read_audio(seg._seg_path(folder, i, ".mp4"), sr)
            if self.keep.get(i):
                self.keep[i] = self.keep[i] + _other_words(sound[i], sr, self.keep[i])
                v = _speech(sound[i], sr)
                voices += [v] if v else []
            elif i in sound and not m.get("locked_lines") and _steady(sound[i], sr) > 10 ** (-75 / 20) and sound[i].shape[1] >= 2 * sr:
                quiet.setdefault(name, []).append(i)
        voice = float(np.median(voices)) if voices else 10 ** (-18 / 20)
        self.level = voice * 10 ** (setting(folder)["db"] / 20)
        clean = {i: _hum_down(sound[i], sr) for ks in quiet.values() for i in ks}
        self.hum = {i: clean[i] for i in clean}
        calm = {name: [c for i in ks for c in _calm_parts(clean[i], sr)] for name, ks in quiet.items()}
        self.source, shared = {}, {}
        for name in words:  # no quiet shot of its own: the place that names the same sound lends its own
            lend = name if calm.get(name) else next((o for o in quiet if calm[o] and words[o] & words[name]), None)
            if lend is not None:
                self.source[name] = shared.setdefault(lend, calm[lend])  # one list = one unbroken background
        for name, ks in quiet.items():
            for i in ks if name in self.source else []:
                self.gain[i] = min(1.0, 0.6 * self.level / _steady(clean[i], sr))
                self.share[i] = min(0.6, self.gain[i] * _steady(clean[i], sr) / self.level)  # of the background, its own part
        bare = [n for n in words if n not in self.source and any(self.place[i] == n and self.keep.get(i) for i in self.place)]
        if bare:
            self.note = ("⚠️ No background sound for " + ", ".join(f'"{n or "shots without a place"}"' for n in bare)
                         + (": every quiet shot there has other sounds in it (an animal, a voice, music)." if any(quiet.get(n) for n in bare) else
                            ": it needs one shot there without a recorded line.") + " Its sound stays as it was.")

    def clean(self, i: int, aud: np.ndarray) -> np.ndarray:
        if not self.on or not aud.shape[1]:
            return aud
        if i in self.gain:
            h = self.hum[i]
            return _edges((h if h.shape == aud.shape else aud) * self.gain[i], self.sr)
        if self.keep.get(i) and self.place.get(i) in self.source:
            t = np.arange(aud.shape[1]) / self.sr
            env = np.zeros(aud.shape[1])
            for a, b in self.keep[i]:
                env = np.maximum(env, np.clip((t - a + 0.04) / 0.04, 0, 1) * np.clip((b + 0.06 - t) / 0.06, 0, 1))
            return (aud * env).astype(np.float32)
        return aud

    def lay(self, movie: np.ndarray, cuts: list) -> np.ndarray:
        """cuts: [(segment index, its first sample in the movie)] in order."""
        if not self.on or not self.source:
            return movie
        sr, total = self.sr, movie.shape[1]
        runs = []  # neighbors with the same background are one run: no seam at the cut
        for (i, a), (_, b) in zip(cuts, cuts[1:] + [(0, total)]):
            src = self.source.get(self.place.get(i))
            if runs and runs[-1][0] is src:
                runs[-1][2] = b
            else:
                runs.append([src, a, b])
        out = movie.copy()
        room = np.ones(total, np.float32)  # rain on top of a shot's own rain was louder at every such cut
        for (i, a), (_, b) in zip(cuts, cuts[1:] + [(0, total)]):
            if self.share.get(i) and b > a:
                own = _edges(np.full((1, b - a), self.share[i], np.float32), sr)[0]
                room[a:b] = np.sqrt(1.0 - own ** 2)
        beds = {}
        for src, a, b in runs:
            if src is None or b <= a:
                continue
            key = id(src)
            if key not in beds:
                beds[key] = _bed(src, total + 10 * sr, sr)
            bed, off = beds[key], a
            # it comes in at its normal level: waves in a lull dropped 11 dB at the cut (2026-12-24)
            step, piece = sr // 10, sr // 4
            size = min(b - a, 4 * piece)
            if size >= piece:
                far = lambda k: max(abs(20 * np.log10(np.sqrt((bed[:, a + k + j:a + k + j + piece] ** 2).mean()) + 1e-9))
                                    for j in range(0, size - piece + 1, piece))
                off = a + min(range(0, 9 * sr, step), key=far)
            x = bed[:, off:off + b - a] * self.level * room[a:b]
            edge = min(sr // 100, x.shape[1] // 2)  # 10 ms, so the change itself never clicks
            ramp = np.linspace(0, 1, edge, dtype=np.float32) if edge else None
            if edge:
                x[:, :edge] *= ramp
                x[:, -edge:] *= ramp[::-1]
            head = np.maximum(0.0, 0.97 - np.abs(out[:, a:b]))  # the voice is never turned down for it
            out[:, a:b] += np.clip(x, -head, head)
        return out
