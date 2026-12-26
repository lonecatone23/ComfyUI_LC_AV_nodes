# ComfyUI LC Audio_Video Nodes

Custom nodes for ComfyUI by lonecatone23.

* **Repo:** https://github.com/lonecatone23/ComfyUI_LC_AV_nodes
* **Image companion:** https://github.com/lonecatone23/ComfyUI_LC123_nodes
* **CivitAI:** lonecatone23
* **Support:** https://ko-fi.com/lonecatone
* **Version:** 0.7.31 · **65 nodes**

> Small tools that remove friction: frames, soundtrack, metadata, fewer extra packs.

This pack is **not** a fork of LC123. Do not merge the two folders.
`LC_PIPE` stays on the image pack. This pack uses **`LC_AV_PIPE`**.

Release history lives in **git tags**. This page describes the pack as it is now.

---

## Install

```
ComfyUI/custom_nodes/ComfyUI_LC_AV_nodes/__init__.py
```

`__init__.py` must sit **directly** in that folder, not in `ComfyUI_LC_AV_nodes/ComfyUI_LC_AV_nodes/`.
If you unzip a pack zip *inside* an existing clone, move the inner files up one level.

Restart ComfyUI. Console should print `[LC AV] total … nodes`.
Hard-refresh the browser after a `web/` JS update.

**Requirements:** ComfyUI’s Python (`torch`, `numpy`), plus **pyworld** (LC Voice Shaper) and **imageio-ffmpeg** (an ffmpeg for the video nodes), both installed with the pack. An ffmpeg on PATH is used first when there is one.

Optional example graph: `workflows/LC_AV Node Examples.json`  
(BETA: examples only. Add nodes from the node menu; do not treat the graph as a production template.)

---

## What this pack is

| Title | Class | Role |
| --- | --- | --- |
| LC AV Pipe (in/edit) 🎬 | `LCAvPipeEdit` | Pack or edit `LC_AV_PIPE`. In: `pipe`, `av_pipe`, then video / audio / fps / … Out: `av_pipe`. |
| LC AV Pipe Out 🎬 | `LCAvPipeOut` | Unpack. In: `pipe` + `av_pipe`. No `LC_PIPE` on the output side. |
| LC Pipe → AV Pipe 🔌 | `LCPipeToAvPipe` | One `LC_PIPE` in, one `LC_AV_PIPE` out. Shared keys only. |
| LC Create Video 🎬 | `LCCreateVideo` | IMAGE batch + fps (+ optional AUDIO) → `LC_AV_PIPE`. Does not encode a file. |
| LC Save Video 💾 | `LCSaveVideo` | ffmpeg encode. Inputs: images, audio, av_pipe, metadata, relay. No `LC_PIPE` socket. **relay** (from LC Relay VSR Upscale, MaskMaker) saves the upscaled video a few frames at a time so it never fills your RAM (5 s at 4x: 0.3 GB instead of about 12 GB); with Relay bypassed, images is saved instead. Writes the ComfyUI prompt + workflow into the mp4 for CivitAI; **civitai_lookup** links your models and LoRAs too. |
| LC Load Video 🎞️ | `LCLoadVideo` | A video file in, its frames, sound and frame rate out. Trim bar with start and finish pictures; **fit_to_model** matches MiniMax H3, Wan 2.2 or LTX. Streams with a progress bar; Cancel works. |
| LC Preview Video 📺 | `LCPreviewVideo` | Plays a video file, or frames with their sound, on the node. Nothing saved to output. |
| LC Save Video Metadata 🏷️ | `LCSaveVideoMetadata` | `LC_SAVE_META` + A1111 `parameters`. Works with Save Video or LC123 Save Image. |
| LC Final Frame 🖼️ | `LCFinalFrame` | Last frame of an IMAGE batch. |
| LC VAE Decode 🧩 | `LCVaeDecode` | Boolean wrapper: core `VAEDecode` or core `VAEDecodeTiled`. |
| (Down)load Tiny VAE (taeh3) | `LCTinyVAELoader` | taeh3 (the MiniMax H3 tiny live-preview VAE) from `models/vae` or `models/vae_approx`. Missing = downloads it. A wrong file with the same name gets a "Wrong VAE" toast, is kept as `.wrong` and replaced. |
| LC Get Latent Size 📐 | `LCGetLatentSize` | Pixel width / height, batch, frames. Optional VAE for compression. |
| LC Load Audio 📂 | `LCLoadAudio` | Load from input. `start_time` / `end_time` cut, preview / pause, timeline handles. **transcript** out: the .txt / .srt LC Save Audio saved next to the clip, cut to match. |
| LC Audio Duration ⏱️ | `LCAudioDuration` | Seconds int + float (and minutes). |
| LC Audio Crop ✂️ | `LCAudioCrop` | Crop AUDIO with `MM:SS` start / end. |
| LC Audio Channel 🎚️ | `LCAudioChannel` | Stereo → L / R. |
| LC Audio Separate 🎼 | `LCAudioSeparate` | Demucs stems: Bass, Drums, Other, Vocals. |
| LC Audio EQ 3-Band 🎛️ | `LCAudioEqualizer3Band` | Low shelf, mid peak, high shelf. |
| LC Audio Volume 🔊 | `LCAudioVolume` | Gain 0–4, soft clip. |
| LC Audio Speed ⏩ | `LCAudioSpeed` | Faster or slower (0.5x to 2x), same pitch. |
| LC Audio Trim ✂️ | `LCAudioTrim` | Trims silence at the start and end, or shortens every long pause. Faded cuts, no clicks. |
| LC Audio Join 🔗 | `LCAudioJoin` | Up to six clips with a gap or a crossfade, plus where each one lands. |
| LC Audio Mix 🎛️ | `LCAudioMix` | Speech, sound effects, music and two extra tracks: levels, start times, music ducking, loudness target, limiter. |
| LC Audio Split 🎚️ | `LCAudioSplit` | A soundtrack into speech, sound effects and music that add back up to the input. |
| LC Audio Leveler 📏 | `LCAudioLeveler` | Compressor, loudness target (LUFS) and peak limiter for voices and finished mixes. |
| LC Audio Space 🏛️ | `LCAudioSpace` | Room reverb and device sounds (phone, radio, walkie-talkie, megaphone) for dry voices. |
| LC Audio Beats 🥁 | `LCAudioBeats` | BPM, beat and onset times in seconds and video frames, plus a loudness envelope for audio-reactive edits. |
| LC Audio to MIDI 🎹 | `LCAudioToMidi` | One melody line to MIDI notes, saved as a .mid file. |
| LC Foley 🔊 | `LCFoley` | Sound effects in sync with a video (frames + fps), or from a prompt alone. MMAudio, 44.1 kHz. Model files (about 5.6 GB) download to `models/mmaudio` on first use (fp16 safetensors from the Kijai/MMAudio_safetensors Hugging Face repo, so files already there are reused). Nothing to pip install. About 6 GB VRAM; under about 7.5 GB free it loads one model at a time (about 3 GB, same result). With **free_after_pass** on in LC Dual Model Optimizer (LC123), it lets go of MMAudio after the sound to save RAM. |
| LC H3 Ultimate Upscale (BETA) 🔭 | `LCH3UltimateUpscale` | The MMH3 Ultimate Upscale in one node for a normal MiniMax H3 workflow: H3 latent upscaler plus a light tiled H3 pass. |
| LC H3 Upscale (BETA) 🔭 | `LCH3Upscale` | Upscales one long-video segment per run from its saved latent, once the cut is final. |

---

## LC_AV_PIPE 🎬

Type string: **`LC_AV_PIPE`**.

Edit node sockets, top → bottom:

* `pipe` (`LC_PIPE`)
* `av_pipe` (`LC_AV_PIPE`)
* video, audio, frame_rate, duration, sample_rate, width, height, frame_count
* positive / negative, seed, total_steps, sampler_name, models
* latent, part (the lip sync chain: the last clip's latent for the next Extend, and which part of the recording it played)

Wired slots override; empty slots pass through.

Do **not** put video into `LC_PIPE`. Convert shared fields with **LC Pipe → AV Pipe**.

No **civitai_air** on the pipe. Paste AIR on **Save Video Metadata**.

---

## Load Video 🎞️

A video in, its frames, sound and frame rate out. Keep the whole clip or just a part, and hand it over the way your model wants it.

- **Trim bar:** drag the two handles to the start and finish you want. The pictures under the bar show both frames, and the line below says what comes out ("4.00 s of 6.03 s → 65 frames at 16 fps"). Only that part is read, so a long video doesn't fill your RAM. **start_time** / **end_time** are the same cut in seconds (end_time 0 = the end of the video).
- **fit_to_model:** the clip comes out at the model's frame rate, in the nearest length it accepts, with the sound cut to match. Wire **frame_count** into the model's length.

| fit_to_model | Frame rate | Lengths |
| --- | --- | --- |
| Original | the file's own | any |
| MiniMax H3 | 24 | 17n + 5 |
| Wan 2.2 | 16 | 4n + 1 |
| Wan 2.2 5B | 24 | 4n + 1 |
| LTX | 24 | 8n + 1 |

- **selection:** **cut** sends only the part between the handles. **mark** sends the whole video, turns the bar amber, and the handles only mark a part: **start_time** / **end_time** go out as outputs. **LC H3 Redo** uses them as the part to redo.
- **audio_only:** **sound only** loads just the sound of the part you kept, for pulling a voice out of a video. images sends one still frame, and fit_to_model is skipped.
- **Outputs:** images, audio, **fps** (what comes out), **frame_count**, **seconds**, **source_fps** (the file's own rate, for going back to it at the end), and **start_time** / **end_time** (where the handles sit, in seconds).
- 📂 **choose video to upload**: opens your computer's file browser, like ComfyUI's own load nodes. The video is copied into the input folder and loaded from there. Dropping a video file on the node does the same. A pasted path inside ComfyUI's input or output folder loads in place (no copy).
- **Formats:** mp4, mov, m4v, mkv, webm, gif, avi, wmv, flv, mpg and ts, with H.264, H.265, AV1, VP9 or ProRes inside. The pictures come from ffmpeg, so they show even for files your browser can't play.
- Workflows saved before 0.7.15 open with the whole clip, like before.

## Preview Video 📺

Plays a video on the node: a file (path), or a batch of frames with its sound (fps sets the rate). Frames are encoded to a temp file, so nothing lands in your output folder.

---

## Save Video 💾

VHS-style options: frame_rate, loop_count, filename_prefix, format, pix_fmt, crf, civitai_lookup, pingpong, save_output, prune_outputs.

⚠️ **0.5.30:** `civitai_lookup` takes the slot of the old `civitai_still` (the first-frame PNG, gone along with the sidecar `.json`). Workflows saved with the PNG on open with the lookup **on**: switch it off if you don't want hashes sent to CivitAI.

`prune_outputs` keeps intermediate frame PNGs off disk.

`save_metadata` writes the prompt + workflow tags and a settings comment into the video. **CivitAI** reads the tags: fill `models` + `civitai_air` on the metadata node and the upload links your workflow page and reads as an external generator. CivitAI reads no file hashes from a video, so models and LoRAs only link when `civitai_lookup` is on: it finds each file's CivitAI page by its hash (one call to civitai.com per file, cached in `user/LC/civitai_air_cache.json`). Needs LC123.

**0.6.1:** samplers that get their seed, steps, sampler or scheduler through wires (pipes, switches) made CivitAI drop the whole upload's metadata. The copy of the prompt written for CivitAI now leaves those wired values out and adds a plain summary of the run (prompt, negative, seed, steps, cfg, sampler, size) from Save Video Metadata, so the upload shows the generation data and the workflow link. The workflow tag and the run itself are unchanged.

Frames stream into ffmpeg one at a time with a progress bar, so long clips don't fill your RAM, and Cancel stops it (no half-written file is left).

On-node preview after encode. Resize the node; the player follows aspect.

Wire **IMAGE** from VAE Decode (or Create Video `images`) into `images`. Metadata is optional. `av_pipe` can carry frames if they were packed there.

---

## LC VAE Decode 🧩

`tiled` off = `nodes.VAEDecode`.  
`tiled` on = `nodes.VAEDecodeTiled` (tile_size, overlap, temporal_size, temporal_overlap).

Same latent + same VAE as the two core nodes. Use the MiniMax **Video** VAE for video latents.

Shows a progress bar per tile (also on the MiniMax Video VAE, which tiles itself), and Cancel stops it between tiles.

---

## (Down)load Tiny VAE (taeh3)

**taeh3**, the MiniMax H3 tiny VAE for live previews. Use it in place of a core **Load VAE** set to taeh3.

- Looks in `models/vae` and `models/vae_approx`.
- Missing: downloads it to `models/vae_approx` (about 23 MB) from madebyollin/taehv, with a toast. Stop cancels it.
- ✋ **Wrong file with the right name** (the 2D preview copy, a renamed or cut download): a "Wrong VAE" toast names it, it's kept as `.wrong` and the right one downloads. Core's loader only says "VAE is invalid: None" here.

---

## Load Audio 📂

**Load audio** uploads into Comfy `input/` like stock Load Audio.

**start_time** / **end_time** (seconds). `end_time` 0 = end of file. Output `duration` is the cut length.

**preview / pause** plays only that cut. Drag the two handles on the timeline (after one preview so file length is known).

What LC Save Audio made shows in the list too, marked `[output]`. So do the pack's test voices (`voices/...`). **transcript** brings back the .txt / .srt saved next to the clip, only the lines inside the cut. Empty when there is none (run LC Transcribe instead). **cues** does the same for the .cues.json (each line's tone), for LC Sound Pipe.

---

## Voice and dialogue 🗣️ (BETA)

Make a voice, give it feelings, and have a cast read a script. Everything is built in: no other packs.

Example workflow: `SR Voice Studio V1.1.1` (MiniMax H3), with a guided tour.

### 🛑🚫✋ Read first

- The voice nodes run on MiniMax H3. Whisper (LC Transcribe) and ChatterBox (LC Voice Changer) download on first use.
- Voices live in `models/voices`. 9 voices come with the pack: Ashley, Bob, Brett, Elderly Woman, Jack, Mei, Narrator (Female), Narrator (Male) and Tara:

```
ComfyUI/
└── models/
    └── voices/
        └── Alita.wav           ← a speaker
```

**LC Voice Shaper 🦜 (BETA)**
- Pitch and voice size move on their own, so deeper sounds like a bigger person, not a slowed tape.
- Presets for baritone, bass, tenor, young girl, young boy, elderly woman and man, etc. Drag a column on the graph to nudge it.
- **tremble** and **breathiness** are what make a voice old. 0.3 to 0.5 each. Breathiness gets hissy past about 0.6.

**LC Save Audio 💽**
- Wire **voice_name** in and it also saves the voice as `models/voices/<voice_name>.wav`, a speaker for LC H3 Dialogue and LC H3 Voice Design.
- Wire LC H3 Dialogue's **cues** in and each line's tone is saved next to the clip (`.cues.json`). LC Load Audio brings it back, so a lip sync movie made later still acts the feelings.

**LC Load Voice 🎙️**
- One speaker per node; **voice_name** is the name the script uses. Chain several for the whole cast on one wire. Feeds LC H3 Dialogue.

**LC H3 Voice Design 🎙️ (BETA)**
- Designs a voice with MiniMax H3 from **sex, age** (10 to 80), **language** (15), **accent** and **texture**. The picture is thrown away; the sound is the voice.
- **tone** is where the emotion lives, always in English: "starts quiet and shaky, then shouts the last word". **details** adds the person ("a tired night-shift nurse").
- **script**: picking one fills **line** and **tone** so you can see and tweak them. Edit either box and it goes back to **Custom**; picking **Custom** again brings back your own text.
- **voice_clip** keeps a saved voice and has the same person speak another language or accent. Age and pitch stay with the clip (LC Voice Shaper moves those).
- Wire **length** to the render node and **voice_name** to LC Save Audio.

**LC H3 Dialogue 🎭 (BETA)**
- A spoken scene from a script: one MiniMax H3 take per line in each speaker's saved voice (the cast from LC Load Voice), joined in order.
- `[Name|tone] words`. The tone is how it sounds, not what they do: "a quick laugh, then bright and flirty on Me" beats "cheeky, wiping the bar".
- **vision** (optional): an LC Vision model writes short tones out as delivery lines (**fix_tones**) and cleans the words up for speech (**fix_text**). Not wired, bypassed or muted: the script is used as written and both switches grey out.
- **level** sets each line's volume from its tone: `[Name|a quiet whisper]` sits 8 dB under the normal lines, `[Name|shouting]` 7 dB over. **whisper_db** and **shout_db** change that. Off = H3's own volume.
- **room_fill** fills the gaps with room tone from the takes.
- **clips** gives every take on its own, **cues** the picture shot each line needs (JSON). Edit one line and only that line renders again.

**LC Voice Changer 🔁 (BETA)**
- Keeps the words, timing and feeling of a recording and swaps the voice (ChatterBox VC). Act a line yourself, then give it a designed voice.
- **voice**: only its first 10 s are used, so start the clip on clear speech.
- **passes**: each one runs the result through again, closer to the target. Past 3 it starts to smear.
- The model (about 1 GB) downloads to `models/TTS/chatterbox/English` on first use; a copy from TTS-Audio-Suite is reused.

**LC Voice Clean 🧽**
- Noise reduction, de-esser and gate.
- **h3_tones** takes out the faint high pitch H3 leaves in its voices.
- **loudness** sets the final volume and catches the peaks. -16 for video, -14 for music, 0 leaves it alone.

---

## Deprecated: the old voice nodes 🗄️

The MiniMax H3 voice nodes (**LC H3 Voice Design**, **LC H3 Dialogue**) replaced these. They are hidden from the node search; a saved workflow that uses them still opens and runs.

- **LC Voice Design (deprecated) 🎙️** (Maya1)
- **LC Dialogue (deprecated) 🗣️** + **LC IndexTTS Engine (deprecated) 🗣️** (IndexTTS-2)
- **LC Emotion Editor (deprecated) 🎨**
- **LC Voice Match (deprecated) 🔍**

---

## H3 Long Video 🎬

Minute-long MiniMax H3 videos made in short pieces, one shot at a time, on the same card that makes 5 s clips. **LC H3 Story 🎬** holds the cast, places and shots. **LC H3 Make 🎥** renders them and joins the movie. Example workflow: `SR Showrunner V6.0` in `workflows/Showrunner Suite` (with a guided tour: **Vision Assistant** → **Tour**).

🎬 **Showrunner Suite** (`workflows/Showrunner Suite`): four workflows on one project folder: **SR RefMod Maker** (the cast), **SR Voice Studio** (voices and scenes), **SR Showrunner** (the movie) and **SR Redo** (fixes). **[Suite Guide](docs/showrunner/SUITE_GUIDE.md)**: all four, step by step.

📘 **[User Guide](docs/showrunner/USER_GUIDE.md)**: every part of the workflow, step by step, with screenshots. ✍️ **[Prompting Guide](docs/showrunner/PROMPTING_GUIDE.md)**: how to word looks, outfits, actions and lines.

**LC H3 Story (Suite) 🎬 + the 📁 Project nodes** (Showrunner Suite only)
- **LC H3 Project 📁**: picks the project every node in the workflow saves into. ➕ **new project** starts one. 📂 **No project** runs the workflow on its own (it saves to `output/LC_H3/_No project`).
    - **📦 Export**: the whole project folder with its subfolders as one zip, every take and the movie included. Tick the box to leave those out for a small file.
    - **📥 Import**: reads that zip, unpacks it into `output/LC_H3/<project>/` and opens it. Zips from older versions work too, and so does a project folder you zipped yourself.
        - Name already taken? Import it under a new name or replace the old one (it moves to `output/LC_H3/_replaced`).
        - ⚠️ A zip from this version needs this version or newer on the other computer.
- **LC H3 Story (Suite) 🎬**: the same board as LC H3 Story, minus the project bar. The project comes from LC H3 Project and every edit saves itself.
    - The folder holds a copy of everything the story uses, so you can zip `output/LC_H3/<project>/` and it's the whole project.
    - A project made with the old Story node is converted the first time you pick it (the old file stays as `story_before_suite.json`).
- **LC H3 Project Path 📁**: a `filename_prefix` inside the project folder. **folder** = a subfolder (voices, lines, etc.), **name** = what's added to the project name.
- **LC H3 Project Movie 📁**: hands the newest movie to the finishing chain: Make's draft, or your latest redo from SR Redo when it's newer. `<project>_final` is never picked.
- **LC H3 Project Settings 📁**: writes down what the run used (models, LoRAs, sampler, steps, etc.) and shows on its face what changed since.
    - **save**: **every run** (SR Showrunner), **first run only** (SR RefMod Maker), **never** (SR Redo, SR Voice Studio: it only compares, it never overwrites).

**LC H3 Story (BETA) 🎬**
- The whole movie on one node: **cast**, **outfits**, **places**, **props** and **shots**, each on its own card.
- ✋ **The H3 prompt shows the shot's lines.** Make wraps the people, pictures and sound around them when the shot is made (the full prompt is saved in `takes/seg_NNN.json`). Open the shot's **H3 prompt** to read it. One thing is left out quietly: a place's sound line loses any clause about speech ("nobody speaks"), because naming speech makes H3 speak. You see the result in the H3 prompt.
- **Cast card:** a name, who they are (woman, man, cat, etc.), their look, a headshot (head and hair only), a 👗 outfit picture and a voice.
    - 💡 Use a neutral face on a plain grey background. A card's background, props and expression leak into every shot it's in.
    - 🎤 **voice**: your own clip, or one of the 9 voices that come with the pack (▶ to listen).
    - 🎴 **RefMod** (optional): its angles replace the headshot and outfit pictures, and its voice fills 🎤 unless the card has its own clip. Put the main piece of clothing first in the 👗 outfit box ("red sundress, ..."): every shot gets "wearing red sundress", which keeps the clothes on.
- **Outfit card:** a change of clothes, with a simple name ("red cocktail dress"), who wears it, a head-to-toe description and a picture. A state of dress works too ("naked", "topless, black jeans", "wrapped in a white towel"): H3 gets it as written.
- **Prop card:** an object that matters (a cup, a sign), with its own picture.
- 📚 Every cast, outfit, prop and 🌐 360 slot has a **Library** tab: 102 ready-made pictures, free (CC BY 4.0). A picture downloads the first time you pick it and lands in the **LC Pack** folder of its section in the LC Showrunner Library.
- 💾 on a card saves it to your own Library: the words, pictures, voice and 360 together. 📚 **Saved**, next to ➕, adds it to any other story.
    - Saving it again updates the card. The older pictures stay in the folder, so a story that uses one keeps it.
- 📂 **LC Showrunner Library** (`input/LC Showrunner Library`): one place for everything you reuse. RefMods and voice clips in it show up in the RefMod and voice pickers too. Folders starting with `_` stay hidden.
```
LC Showrunner Library/
├── Characters/   (one folder per person: headshot, outfits, voices, RefMods)
├── Outfits/      (clothes anyone can wear)
├── Locations/    (places and 360 panoramas, shared by every project)
└── Props/
```
- **Place card:** a description, the sound of the room ("rain on the window, cups clinking, footsteps": sounds only, never who speaks) and a picture of it empty. A **360 panorama** lets close-ups face any side of the room: aim them with the 🌐 viewer on the shot.
- **Shot card:** framing, who's in it (check the names and pick each outfit right next to them, nobody checked = an empty shot), camera move, cut or keep rolling, the action, who speaks and the line.
    - 🎞 **keep rolling** carries straight on from the shot before and **locks** its framing, place, 🌐 angle, outfits and start frame (🔒). People can still walk in, and they get their face pictures.
    - 🎛 **LoRA for this shot**: any LoRA for that shot only, on top of the pipe's LoRAs, picked like the LC LoRA Loader (folder picker, strength, ℹ trigger words). Keep rolling uses its cut's LoRAs.
    - **seconds**: **auto** fits the beats and the line, or type your own. The number you type wins.
    - **Name (V.O.)** in the speaker list is a voiceover: heard off screen, lips stay closed.
    - 💡 One line over a cut: end it with `...` on this shot and start the next shot's line with `...`. The next shot picks the line up straight away.
    - 👂 **Cut to listener** (on a shot with a recorded line 🎙): the picture cuts to the person listening in the middle of the line, and the voice plays on. Pick **close-up** or **over the shoulder** and their shot is added right after.
        - ✋ **The yellow extra card is supposed to be there** (13a, on shot 13). It renders as its own shot, then gets cut into the first one when the movie is joined. Each card's preview plays only its own shot.
    - 🖼 **start** / 🏁 **end** pin the first or last frame. H3 copies a pinned frame exactly, so make it sharp.
    - 📐 draws boxes: who stands where. **✨** on the 🖼 start slot turns them into a start frame.
    - Count props once ("each holds one cup") or extras show up.
- **✨ Write the story** turns a short pitch into cards with a local LLM, once. After that it's plain text you edit.
    - **🔞 NSFW** (off by default): lets the writer write adult scenes, the same rule as LC Vision's NSFW style tag.
- **The board** under the shots: a tile per shot. ✅ made, ✏️ changed since it was made, ⚠ join broken (a keep-rolling shot whose shot before was remade), 🔒 locked. ▶ plays it, 🩹 repairs it (a new take that keeps its last moment, so the shot after it still joins), ↻ makes that one shot again and stops, 📌 on a paused frame sets that place's room anchor, ✂ **Start scene here** / **End scene here** set where the movie cuts into and out of the shot (nothing is made again).
- **▾** folds a shot to one line. The project bar stays pinned at the top.
- **max_shot_seconds**: the longest shot this machine renders in one go (20 default, up to 60). A longer shot is made in parts, each carrying on from the one before.
    - 💡 One long take has no seams, so the face has fewer chances to drift. A 5090 makes 46 s in one go. Out of memory? Lower it or the size.
- **H3 prompt** (under each shot): the shot's lines (Place, Camera, the timed action). The people, picture and sound sections are added around them when the shot is made. **↻** builds it from the cards again right now. **✎ Edit** lets you write the lines by hand: they go in as written, and changes to the cards stop changing it until you press **↶ Back to automatic**.
- **✨ on a picture slot** (cast, outfit, place, 🌐 360, prop, 🖼 start, 🏁 end) makes that picture. The Story switches on the part of the workflow that makes it, keeps Make off, runs once and puts everything back. A blank card name never writes over a picture, and **↶** brings back the picture before (the last 8 are kept). Press it while the movie renders and the picture is queued after the shot rendering now; the movie carries on after it.
- **📐 size** (under the project name) shows the size the project is made at. Change it and the next Run makes every shot made at the old size again. **💾 Save as** keeps a variant under a new name. **🆕 New** clears the board (it warns first when there is unsaved progress).
- **📦 Export / 📥 Import:** take a project to another computer. Export packs the story, plan and every picture it uses (they live in the input folder) into one zip; Import puts them back there and opens the project.
    - **Include the renders** is on: every take plus the movie. Untick it for a much smaller zip.
    - A name that's taken: import it under a new name, or replace it (the old folder moves to `output/LC_H3/_replaced`, nothing is deleted). A different picture with the same name is kept, the imported one gets `_imported` added.
- The 🌐 shot angle is also the background of the 📐 boxes, so you place people on the view the shot will use.
- **🌐 360 from card** (under a place's room picture): LC Vision reads the room picture and writes the **360 prompt** on the card, then ✨ draws the 360 from it. **✎ Edit** it and press ✨ on the 360 to draw it again. Needs LC Vision.
- Everything saves to `output/LC_H3/<project>/` (story.json, plan.json, the takes and the movie).
- 💾 Save copies every picture, voice and 🎴 RefMod the cards use into the project folder (`cast/<Name>/`, `outfits/`, `places/<Name>/`, `props/`, `shots/`). The project only reads its own copies, so deleting or overwriting a file in the Library or models/refmods never changes a movie.
    - ⚠️ When an original is overwritten (RefMod Maker does that by default), the board says so and names the shots that use it. **Keep mine** or **Use the new one**: the new one turns those shots ✏️, and you decide what gets made again.
    - A copy missing from the project folder stops Make before the GPU starts, with **Copy it back** on the board.
- 🎴 **Face + outfit RefMods:** the cast card's 🎴 RefMod is the person, its 👗 RefMod is outfit 1, and every outfit card takes its own 👗 RefMod. A shot wears one outfit (👗 on the shot): H3 gets the face angles of the person's RefMod and every angle of that outfit's RefMod.
    - 💡 Ten outfits for one person = one face RefMod + ten outfit RefMods. They copy into `cast/<Name>/outfits/`.
    - Plain pictures still work. In our bench, RefMods never had the first-frame flash; plain pictures had it in 3 of 12 clips.
- 👥 **Anyone can wear it:** set an outfit card's **who** to 👥 anyone and every person gets it on their 👗 list. Its RefMod copies into the project's `outfits/` folder, and 💾 to the Library keeps it anyone's: a wardrobe you reuse in every film.
    - The body comes from the cast card, the clothes from the outfit. Our man in a sundress kept his build, and so did a woman in an outfit made on someone else.
    - 💡 Outfits on a clear mannequin work best. The cast card carries the build: it's made waist up in a plain white tank top, so name the build in the look (slim, curvy, heavyset, muscular).

**The picture makers** (inside the **Cards & Storyboard 🃏** subgraph of the example workflow; you run them with ✨ on the Story)
- **LC H3 Story Card Prompt**: a card's description as an image prompt and an empty latent at the size that picture needs (cast card, outfit, room, 360 panorama, prop). **kind** and **name** are set by ✨.
- **LC H3 Shot Card**: one shot's start or end frame as a storyboard job for any image model: the prompt, the 📐 boxes, the background (the shot's 360 view or the room) and the cast pictures.
- **LC H3 Save to Story**: puts the finished picture on its card (**from card**), or on a shot's start or end frame. A new take gets a number, so older pictures are kept (↶).
- Any image model works: the model sits in the workflow (the **LC Model Optimizer** and the LoRA loader in front of the subgraph), never in these nodes.

**LC H3 Make (BETA) 🎥**
- Renders the Story's shots one after another and joins them into the movie. Wire in the Story's **plan** and **refs**, and an **LC MiniMax H3 Pipe V2** (model, text encoder, both VAEs, size, steps, sampler, seed).
- **make**: **all remaining** (default) makes the whole movie in one Run. **next segment** makes one. **redo** makes segment number **index** again, with a new seed.
    - 💡 One Run does it all. **Stop** ends it with nothing left in the queue. Run again to carry on.
    - Edited a shot that's already made? Run remakes only the ones marked ✏️, the rest stay.
- **redo_after**: redoing a shot also sets aside the keep-rolling shots after it, since they no longer join. The old take is always kept.
- 🎞 **Takes** (on each shot's tile in LC H3 Story): play every take of a shot and put an older one back. Its sound and latent come back with it, and the movie is joined again without the GPU.
- 💡 Moved or removed shots, with nothing left to make? Run joins the movie again in the new order.
- 💡 A take belongs to its shot. Add, move or remove shots and the made ones stay made. Only a keep-rolling shot with a different shot in front of it is marked ✏️. A shot you removed gets its take back when you put it back.
- **refs_on**: **cuts only** (default) gives the smoothest joins. A keep-rolling shot carries on from the frames before it, and a fresh reference pulls it away.
- **hold_scene** (on): the first wide shot of a place becomes its layout, so later shots there keep who sits where.
- **memory**: **clip** (default) feeds about 1 s of the first shot back on every cut so faces, clothes and voices stay put. **memory_gap** 5 s stops the cut from opening on that clip's pose.
- **color_match**: 0.5 (default) evens out the color jumps at the joins of a continuous scene. Raise it when **info** flags a scene drifting warmer or cooler. 0 = off.
- **crf** 16 is close to lossless.
- **info** reports the face match per shot (0.55 and up = same person, under 0.40 = someone else, redo it) and how smooth each join is, picture and sound (a level or room-tone jump, a silent hole after the join).
- A shot's 🎛 LoRAs go on a copy of the model for that shot only; the next cut starts from the pipe's model again.
- Every tile on the Story shows what went into its take: **RefMod ✓ voice ✓ LoRA ✗**. Hover it for names and the reason something was left out.
    - A missing LoRA or picture also pops up before the GPU starts, so you can **Stop** and fix it.
- **background** (off by default): runs each place's own sound (rain, waves, a room) under all of its shots, recorded lines 🎙 included. It comes from the place's shots without a line, so give each place one. Words H3 says around a recorded line stay in. **background_volume**: -30 dB is soft but there, -27 is clearly heard.
- **fixed_seed**: 0 (default) = a new seed every time. Type a take's seed (it is in **info**) to change one thing and compare.
- A line longer than **max_shot_seconds** is said over several parts, cut between sentences.
    - A recorded line 🎙 has to fit in one shot. The Story tells you when it won't.
- 💡 You can work in another tab while the movie renders. The remaining shots use the workflow as it was when the last one started.
- 💡 960 x 544 is the low VRAM size. Frame Interpolate to 48 fps is the post step that clearly helps; upscalers were barely worth it in my tests.

**LC H3 Audio Sync (BETA) 🎤**
- Makes an H3 video perform YOUR track (a song, a line of dialogue) instead of sound the model invents. Put it between the latent and the sampler.
- Your recording is locked into the sound half, so the model only decides the picture that fits it, mouth included.
- ⚠️ **Use FL2VA with a start frame.** On **REF2VA** the picture jumps (people pop to a new spot, hands drop, the background shifts) just before a new voice take or a new speaker. FL2VA with a start frame stayed clean on the same tracks.
- 💡 Wire the H3 **positive** conditioning through it too: the track is also handed to H3 as a clean guide.
- ✋ **Put each line in the prompt with its time:** `At 0 seconds she says, "Hello there."` H3 moves the mouth when the prompt says the words are spoken, not when it hears them. Without the time she talks over the silence instead.
- **start_seconds** picks where in the track the clip starts. A track shorter than the clip is filled with **silence** or **loop**ed.
- The **audio** output is the track cut to the clip's length: wire it to the save node so picture and sound end together.
- ⚠️ H3 was trained to about 15 s; longer clips get a warning in **info**.

**LC H3 RefMod Maker (BETA) 🎴** + **LC H3 RefMod Loader (BETA) 🎴** + **LC H3 RefMod Apply (BETA) 🎴**
- **Maker**: every picture in the batch becomes its own reference, plus an optional **voice** clip. Saves to `models/refmods/<name>`. **overwrite** (on) replaces a RefMod with the same name; off saves name_2, name_3 instead. **names** labels them in order (face, three_quarter, side, back, full_body).
    - 💡 Example workflow: `Lonecat's Krea2 RefMod Maker` makes the 5 angles from one picture with Krea 2 Identity Edit, stops at the Final Gate, then saves the pictures and the RefMod.
- A RefMod is an H3 reference saved as latents: pictures and voices encoded once, kept in `models/refmods`, added to any H3 conditioning in no time. Reads the bundles and single files made with **ComfyUI-MiniMaxH3Mod**.
- ✋ **Works on FL2VA.** Wire Apply after **MiniMax H3 Image To Video**'s positive: the start frame sets the scene, the RefMod keeps the person.
    - 💡 Save the angles as **separate pictures** (face, three-quarter, side, back, full body) on a plain grey background. In my tests it raised the face match from 0.36 - 0.59 to 0.44 - 0.72, and on a turnaround (starts with her back to the camera) from under 0.10 to 0.24 - 0.73.
- **picture** (Loader): the RefMod's face as a plain image. Wire it into **LC Vision Moviemaker**'s reference_image_1 and the Character Replace prompt describes the right person with no Load Image. Plug in the H3 video **vae** the first time; after that it's cached.
- **use** (Loader): **everything**, **pictures** only, **voice** only, or **face** (the face picture only). The Loader lists `models/refmods` and the LC Showrunner Library; a saved RefMod that's gone shows **⚠️ not found** on the picker.
- **strength**: 1.0 = the full reference. Lower blurs it toward a loose hint.
- **voice** (Apply): any clip of the voice plus the H3 **audio VAE**. It becomes one more `<Audio n>`: add "She speaks in the voice from <Audio 1>." to the prompt. **voice_seconds** cuts the clip (20 s).
- **info** lists the labels this node added (`<Picture 1>` to `<Picture 5>`, `<Audio 1>`). Name them in the prompt. Chain Apply nodes to stack RefMods: the numbers carry on.

**LC H3 Extend (BETA) 🔗** + **LC H3 Extend Join 🔗**
- The Showrunner's keep-rolling join for any clip: an H3 render, another model's video or a real one. The last 1.6 s of your clip is pinned at the start of the new part, so motion, faces and sound carry straight on.
- Wire **positive** + **latent** into your sampler, decode, then **LC H3 Extend Join**. It crossfades the seam and takes out H3's color drift.
- **Finished clip** (already upscaled / interpolated): finish only the new part the same way and wire its **fps** into Join. Your clip is kept exactly as loaded.
    - 💡 Wire **LC Relay VSR Upscale**'s **relay** into Join and Join's **relay** into **LC Save Video**: the upscale never sits in RAM.
- **max_resolution**: the highest resolution the new part renders at (long side). Join scales it back to your clip's size.
- 💡 Bright, even light (sky, white walls) shows a slight darkening first. **LC Color Match** at 1.0 (reference = your clip) clears it.
- Example workflow: `H3 Extend V2.0.1` (with a guided tour).

**LC H3 Face Pass (BETA) 🙂**
- ⚠️ **Experimental.** It does one job: small, far faces that garble when they talk (medium and wide shots).
- Finds each face, re-draws it at close-up size with H3 and pastes it back. Wire the shot's **audio** and the lips stay on the words.
- It cannot invent what isn't there. A soft or bad face comes back about the same.
- Only faces from **min_face_px** to **max_face_px** (80 to 220) and under **max_face_pct** of the frame (20%) are touched. Close-ups are left alone: the re-draw reddens the skin.
- Use it on the raw shot, before **LC Relay VSR Upscale**.
- **strength** 0.60 pulls the softness out and keeps the person. Higher starts changing who it is.
- **color_lock** (on) matches the new face's skin color to the original, frame by frame.
- **redraw_size**: **auto** is fine for small faces. Faces over ~100 px need **896x1120** to gain detail (about 2.5 to 3x the time).
- ⚠️ About a minute per face per shot on a 5090 (**max_faces** 2). Save it for the shots that need it.

**LC Frame Interpolate 🎞️**
- Smooth motion with RIFE 4.26: makes the in-between frames so a 24 fps clip plays at 48, 60, or any rate (not just 2x). Each new frame lands at its real moment in time.
- **scene_cut** holds hard cuts instead of morphing across them (a morph across a cut is a smeared ghost frame). Cuts inside the same framing count too. 0 = off.
- Wire the clip's **audio** and the output is exactly as long as the sound, so picture and audio end together.
- **model**: rife426.pth (best on AI video in our tests, downloads once, 21 MB) or **crossfade** (no model, fast, soft on motion). Uses `models/rife/` or ComfyUI-Frame-Interpolation's checkpoints if you have them.
- RIFE by hzwer (Practical-RIFE, MIT); the model code is HolyWu's vs-rife (MIT). See `vendor/rife/UPSTREAM.txt`.

**LC H3 De-stutter 〰️**
- Fixes the turbo stutter: every 4th frame the picture holds still while the rest moves. Once you've seen it, it's obvious.
- Each held frame is redrawn by RIFE on the way to the next pose, so the motion steps evenly. Frame count, length and sound stay the same.
- **mode**: **auto** fixes a shot only when it holds on a steady 4-frame beat, and leaves even motion alone. **on** fixes every held frame it finds. **off** passes the frames through.
- A joined movie is checked shot by shot. Nothing is drawn across a cut.
- Put it before **LC Frame Interpolate**. RIFE to 48 fps alone only splits each jump in two.
- **info** says what it found, shot by shot.
- About 2 seconds for a 5 second shot on a 5090. Same RIFE models as LC Frame Interpolate.

**LC H3 Redo ✂️ + LC H3 Redo Join ✂️**
- Remakes one part of a finished movie. Every other frame stays as it was.
- Drag the handles on **LC Load Video** over the part (**selection mark**) and wire **start_time** / **end_time** into **start** / **end**.
- Wire **positive** + **latent** into your sampler at denoise 1.0, decode, then **LC H3 Redo Join**. It cross-dissolves the take in and **info** rates both seams.
- **redo**:
    - **picture + sound**: new action and a new line. Put the quoted line in the prompt or the lips stop moving.
    - **picture only**: new action, the movie's sound stays.
    - **sound only**: the picture stays, H3 redoes the sound to it.
    - **voice swap**: nothing renders. The voice on Join's **voice** input takes over the line, same words and timing. Join's **passes** and **split_speech** show in this mode only.
- **keep_voice** (on by default, shows with **picture + sound** and **sound only**): a new line keeps the speaker's voice, taken from their own lines up to 14 seconds before and after the part.
    - One voice per redo. With two people talking, plug a clip of the right one into **voice**.
- ✋ Do not start or end in the middle of speech or motion.
    - Speech is checked for you: with the sound remade, a start or end inside a word moves to the nearest pause. **info** says when it does.
- 💡 A big change needs about 4 seconds, with room for the whole action.
- ⚠️ **Disclaimer:** you are responsible for what you make with it. I am not responsible for how you use it.

**Swap a person, copy the moves 🎭🕺**
- `H3 Character Swap V2.1`: swaps one person in a real clip for the person in your picture.
- `H3 Motion Transfer V2.0.1`: the person in your picture does the moves from a real clip.
- Both come with notes and a guided tour. They need this version or newer, for **LC Load Video**'s trim bar.
- LC H3 Clip Window is deprecated: the trim bar does its job. It's hidden from search, and old workflows that use it still run.

**Lip sync 🎙**
- Example workflow: `H3 Lip Sync Long Movie V1.0.1` (with a guided tour). Make the recording in `SR Voice Studio V1.1.1`: its saved scene carries each line's tone.

**LC H3 Line Cuts (BETA) 🎙**
- One long recording (a monologue, an LC H3 Dialogue scene, a real voice) lip-synced over a chain of H3 clips: **LC H3 Audio Sync** on the first clip, **LC H3 Extend** on every clip after it.
- Cuts land on a sentence end, else in a pause. The pauses come from the sound itself, so a clip ends inside the quiet and nothing is padded mid-sentence. A line is never split.
- **max_seconds** is a hard cap: no part runs longer. 8 to 10 s holds best; 6 to 8 for low VRAM.
- Wire a **sound_pipe** (below) and it brings the recording, words, tones and plan. Plain **audio** + **words_json** still works.
- **after_part**: wire the AV pipe's **part** in and the node counts itself (part = after_part + 1). Copy an Extend section as many times as you like.
- **needed** is False once the recording is used up. Feed it to an **LC Boolean Switch** and the extra sections pass the film through without rendering.
- Outputs per part:
    - Part 1: **line** → Audio Sync's **audio** (start_seconds 0), **length** → the first clip's length.
    - Part 2 and on: **line** → Extend's **line** (speech_start 0), **seconds** → Extend's **seconds**.
    - **prompt** is that part's timed lines, or LC Vision Moviemaker's segment for it with each line's tone added.
- **timings** (optional): LC H3 Dialogue's **cues** or LC Dialogue's timings. The feeling in each line goes into the prompt ("she says sadly, close to tears", "angrily", "happily, smiling"). With two or more speakers, each line names who says it.
- **lead_in** (default 0.6 s): silence before the first word. Players and Bluetooth audio wake up late and swallow the first word without it.

**LC Sound Pipe 🔊 / Edit / Out**
- One wire for a recording and everything about it: audio, word times, lines, tones, speaker, lead_in and the cut plan. Put it on a Set node and every lip sync section reads the same thing.
- **LC Sound Pipe** works out the plan once (**max_seconds**, **overlap**, **lead_in**). **parts** says how many clips the recording needs.
- **LC Sound Pipe Edit** changes only what you wire: cleaned audio (same length), new lines, new tones, or LC Vision Moviemaker's **segments_json** (one prompt per clip).
- **LC Sound Pipe Out** unpacks it for anything else.
- On disk it is LC Save Audio's set: .flac + .txt / .srt + .cues.json.

**LC H3 Lip Sync Plan (BETA) 🎙🎞️**
- Turns a sound pipe into an **LC H3 Make** plan: one segment per part, each with its own stretch of the recording locked to the lips. Make renders one segment per run from disk, so a 2 minute lip sync movie runs on small cards.
- **scene**: who is on screen and where. Moviemaker's prompts are used when the pipe has them.
- **start_picture**: segment 1's first frame.
- A new recording or plan starts the project fresh; the old takes move to `takes_old_<time>`.

💡 **Vision Assistant → Movie** (LC Vision) shows all of it in plain words, with one-click redo and Make all remaining.

---

## Colors

`web/lc_node_colors.js`: AV family teal (`#2a6a6a` audio, `#1a5a7a` video). Distinct from LC123 sigma `#1c6d6d`. VAE Decode and the Tiny VAE loader use stock Comfy red.

`web/lc_color.js` is the launch-color helper (does not overwrite a saved color).

---

## License

MIT. See `LICENSE`.

Third-party code inside this pack keeps its own license:

- **`vendor/dbs_split`:** Dynamic Band Splitting (Apache-2.0). See `vendor/dbs_split/UPSTREAM.md`.
- **`vendor/snac`:** SNAC audio decoder (MIT). See `vendor/snac/UPSTREAM.md`.
- **`vendor/indextts`:** IndexTTS-2 inference code (bilibili Model Use License Agreement, bilibili), taken from TTS-Audio-Suite by Shmuel Ronen (MIT). See `vendor/indextts/UPSTREAM.md`.
- **`vendor/chatterbox_vc`:** ChatterBox VC (MIT, Resemble AI) with the S3 tokenizer (Apache-2.0, Xingchen Song), taken from TTS-Audio-Suite by Shmuel Ronen (MIT). See `vendor/chatterbox_vc/UPSTREAM.md`.
- **`vendor/mmaudio`:** MMAudio inference code (MIT, Sony Research), with BigVGAN v2 (MIT, NVIDIA), Synchformer (MIT, Vladimir Iashin) and the CLIP parts of OpenCLIP (MIT), taken from the original repositories. See `vendor/mmaudio/UPSTREAM.md`.
- **`vendor/rife`:** RIFE model code (IFNet 4.7, 4.17, 4.26) from vs-rife (MIT, HolyWu), for hzwer's Practical-RIFE models (MIT). See `vendor/rife/UPSTREAM.txt`.
- **`lc_dsp.py`:** beat, onset, pitch and time-stretch code ported from librosa 0.11 (ISC). Credits are in the file header.
- **`vendor/mmh3_upscale`:** the MiniMax H3 latent upscaler from [Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) (MIT, Copyright (c) 2026 bbaudio-2025). See `vendor/mmh3_upscale/LICENSE`.
- **`vendor/hdemucs`:** Hybrid Demucs by Alexandre Défossez / Meta ([demucs](https://github.com/facebookresearch/demucs), MIT), the torch-only model file from torchaudio 2.11 (BSD 2-Clause), unchanged. See `vendor/hdemucs/UPSTREAM.md`.

Models download on first use and keep their own licenses: Maya1 (Apache-2.0), SNAC 24 kHz (MIT), Whisper (MIT), ChatterBox (MIT), IndexTTS-2 (bilibili Model Use License Agreement). LC Foley's MMAudio weights are **CC BY-NC 4.0 (non-commercial)**; its CLIP (Apple DFN5B) has Apple's own license and the BigVGAN v2 vocoder is MIT. They are never bundled with this pack.
