"""
Audio seam check for LC H3 Assemble: what the sound does at each join, next to the picture's jump score.
Idea from ethanfel's ComfyUI-MiniMaxH3-Context-Loop "Seam Probe" (GPL-3.0: the idea only, written fresh for LC_AV).

Per join (the joined movie's audio, mono mix):
  level_db     loudness 0.5 s after minus 0.5 s before (dB). A jump either way is heard as a pop or a hole.
  bed_db       the low end (40-250 Hz: room tone, traffic, rain) 1 s after minus 1 s before. The background changing.
  match        how alike the sound before and after is (0 to 1, log spectra, 1 s each). The same room = high.
  silence_s    the longest stretch of near-silence in the 3 s after the join, when the 1.5 s before it had sound.
               The latent-tail dropouts (2026-10-27: 0.5 to 3 s of nothing after a join) show up here.
  overlap      CONTINUE only: how well the new segment's replayed opening lines up with the old ending it blends into
               (peak correlation 0 to 1 and the lag in ms; a big lag = the sound slid).
"""
from __future__ import annotations

import numpy as np

LEVEL_FLAG_DB = 12.0
BED_FLAG_DB = 12.0
MATCH_FLAG = 0.80
SILENCE_FLAG_S = 0.6
LAG_FLAG_MS = 40.0
LAG_MIN_CORR = 0.6


def _mono(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    return a.mean(axis=0) if a.ndim == 2 else a


def _db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-7)) if x.size else -140.0


def _band_db(x: np.ndarray, sr: int, lo: float, hi: float) -> float:
    if x.size < 64:
        return -140.0
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
    f = np.fft.rfftfreq(x.size, 1.0 / sr)
    band = spec[(f >= lo) & (f < hi)]
    return float(10 * np.log10(band.sum() / x.size + 1e-12)) if band.size else -140.0


def _logspec(x: np.ndarray, sr: int, bins: int = 48) -> np.ndarray:
    """Log-magnitude spectrum on log-spaced bands (60 Hz to 12 kHz), averaged over 50 ms frames."""
    n = int(sr * 0.05)
    if x.size < n:
        return np.zeros(bins)
    frames = x[: x.size // n * n].reshape(-1, n) * np.hanning(n)
    mag = np.abs(np.fft.rfft(frames, axis=1)).mean(axis=0)
    f = np.fft.rfftfreq(n, 1.0 / sr)
    edges = np.geomspace(60, min(12000, sr / 2 - 1), bins + 1)
    out = np.array([mag[(f >= a) & (f < b)].mean() if np.any((f >= a) & (f < b)) else 0.0 for a, b in zip(edges[:-1], edges[1:])])
    return np.log10(out + 1e-6)


def _match(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / d) if d > 1e-9 else 1.0


def _longest_silence(x: np.ndarray, sr: int, floor_db: float) -> float:
    n = int(sr * 0.02)
    if x.size < n:
        return 0.0
    fr = x[: x.size // n * n].reshape(-1, n)
    quiet = 20 * np.log10(np.sqrt(np.mean(fr.astype(np.float64) ** 2, axis=1)) + 1e-7) < floor_db
    best = run = 0
    for q in quiet:
        run = run + 1 if q else 0
        best = max(best, run)
    return best * n / sr


def join_metrics(audio: np.ndarray, sr: int, at_s: float) -> dict:
    """The sound around one join at at_s seconds of the joined movie."""
    x = _mono(audio)
    c = int(round(at_s * sr))
    h, s1, s3 = int(0.5 * sr), int(1.0 * sr), int(3.0 * sr)
    before, after = x[max(0, c - h):c], x[c:c + h]
    b1, a1 = x[max(0, c - s1):c], x[c:c + s1]
    level = _db(after) - _db(before)
    bed = _band_db(a1, sr, 40, 250) - _band_db(b1, sr, 40, 250)
    match = _match(_logspec(b1, sr), _logspec(a1, sr))
    pre = x[max(0, c - int(1.5 * sr)):c]
    pre_db = _db(pre)
    # near-silence = 30 dB under the sound before the join (and under -50 dBFS at most): a quiet room stays "sound"
    floor = min(-50.0, pre_db - 30.0)
    silence = _longest_silence(x[c:c + s3], sr, floor) if pre_db > -60 else 0.0
    out = {"level_db": round(level, 1), "bed_db": round(bed, 1), "match": round(match, 2), "silence_s": round(silence, 2)}
    out["flags"] = [k for k, bad in (("level", abs(level) > LEVEL_FLAG_DB), ("bed", abs(bed) > BED_FLAG_DB),
                                    ("match", match < MATCH_FLAG), ("silence", silence > SILENCE_FLAG_S)) if bad]
    return out


def overlap_metrics(old_tail: np.ndarray, new_open: np.ndarray, sr: int, max_lag_ms: float = 120.0) -> dict:
    """CONTINUE: the old ending vs the new segment's replay of the same moments (both the blend span)."""
    a, b = _mono(old_tail), _mono(new_open)
    n = min(a.size, b.size)
    if n < int(0.05 * sr):
        return {}
    a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    env = lambda v: np.sqrt(np.convolve(v.astype(np.float64) ** 2, np.ones(int(sr * 0.01)) / int(sr * 0.01), "same"))  # noqa: E731
    ea, eb = env(a), env(b)
    ea, eb = ea - ea.mean(), eb - eb.mean()
    m = int(sr * max_lag_ms / 1000)
    best, lag = -1.0, 0
    den = np.linalg.norm(ea) * np.linalg.norm(eb) + 1e-12
    for k in range(-m, m + 1, max(1, int(sr * 0.002))):
        if k >= 0:
            v = float(np.dot(ea[k:], eb[:n - k])) / den
        else:
            v = float(np.dot(ea[:n + k], eb[-k:])) / den
        if v > best:
            best, lag = v, k
    lag_ms = lag * 1000.0 / sr
    # the replay rarely repeats the old sound closely (corr 0.05-0.51 on the 12-05 bench): a lag only means something on a clear match
    return {"corr": round(best, 2), "lag_ms": round(lag_ms, 1), "flag": best >= LAG_MIN_CORR and abs(lag_ms) > LAG_FLAG_MS}


def describe(m: dict) -> str:
    """One line for the seam report."""
    if not m:
        return ""
    bits = [f"sound {m['level_db']:+.1f} dB", f"bed {m['bed_db']:+.1f} dB", f"match {m['match']:.2f}"]
    if m.get("silence_s", 0) > 0.1:
        bits.append(f"{m['silence_s']:.1f} s silent")
    if (m.get("overlap") or {}).get("corr", 0) >= LAG_MIN_CORR:
        bits.append(f"overlap lag {m['overlap']['lag_ms']:+.0f} ms")
    warn = list(m.get("flags", [])) + (["lag"] if (m.get("overlap") or {}).get("flag") else [])
    return ", ".join(bits) + (f"  ⚠️ {'/'.join(warn)}" if warn else "")
