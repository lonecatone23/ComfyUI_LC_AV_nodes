# Vendored code: Hybrid Demucs (inference model)

| | |
| --- | --- |
| Model | Hybrid Demucs by Alexandre Défossez / Meta (https://github.com/facebookresearch/demucs), "Hybrid Spectrogram and Waveform Source Separation", 2021 |
| Code | `_hdemucs.py` copied unchanged from torchaudio 2.11.0 (`torchaudio/models/_hdemucs.py`, https://github.com/pytorch/audio), torch-only port of the model |
| License | The file's own header: MIT, Copyright (c) Facebook, Inc. and its affiliates. torchaudio as a whole: BSD 2-Clause (`LICENSE.torchaudio`, verbatim from the torchaudio 2.11.0 wheel) |
| Weights | `hdemucs_high_trained.pt` (torchaudio's HDEMUCS_HIGH_MUSDB_PLUS), https://download.pytorch.org/torchaudio/models/hdemucs_high_trained.pt, downloaded on first use to `<torch hub>/torchaudio/models/` (the folder torchaudio uses, so an existing download is reused). Not in this repository. |

Used by LC Audio Separate (`lc_audio_separate.py`) so it no longer needs torchaudio: torchaudio has to match the exact torch
and CUDA build, and installing it can swap someone's torch. `__init__.py` is written for this pack. The model is built
the way torchaudio's pipeline builds it: `hdemucs_high(sources=["drums", "bass", "other", "vocals"])`, then the
state dict (loaded with `weights_only=True`).
