# Lonecat's Showrunner Suite 🎬: step by step

From one headshot to a finished movie with MiniMax H3, in four workflows that share one project folder.

In this guide:

- ✋ Read this first
- 📁 The Project
- 🎴 SR RefMod Maker
- 🗣️ SR Voice Studio
- 🎬 SR Showrunner
- 🔧 SR Redo
- ✍️ Prompting H3
- Summary

The workflows are in the LC AV pack's `workflows/Showrunner Suite` folder.

---

## ✋ Read this first

- The suite is four workflows that share one **📁 Project**. Each one does one job and saves into the same folder, so the next one finds it.
    - **SR RefMod Maker 🎴:** your cast and their outfits.
    - **SR Voice Studio 🗣️:** their voices, and whole spoken scenes.
    - **SR Showrunner 🎬:** the cards, the shots and the draft movie.
    - **SR Redo 🔧:** fixes a shot, or part of one, without touching the rest.
- Make the people first, then the voices, then the movie. Showrunner's cards list what is already **In this project**.
- Every workflow has a guided tour (**Vision Assistant → Tour**) and notes in English, 中文, 日本語, 한국어 and Português.
- 🛑🚫✋ **Do not manually bypass anything!** There are switches for everything.
- ⚠️ It's a long job on a big model. 32 GB of VRAM is comfortable. Less works, just slower.

**Needs:** ComfyUI_LC_AV_nodes, ComfyUI_LC123_nodes, ComfyUI_LC_MaskMaker_nodes, comfyui-krea2edit, ComfyUI-KJNodes, ComfyUI-MiniMax-H3-Turbo, [ComfyUI-MiniMaxH3-Director](https://github.com/seesee75-commits/ComfyUI-MiniMaxH3-Director) (the live preview) and ComfyLiterals. SR RefMod Maker also needs ComfyUI_LC_ModelBuilder_nodes (the face match) and [rgthree-comfy](https://github.com/rgthree/rgthree-comfy). ComfyUI_LC_Vision_nodes is optional (the story writer, fix_tones, the Reviewer).

---

## 📁 The Project

- **📁 Project** sits at the top of every workflow. Pick a project from the list, or **➕ new project** and type its name.
- **📦 Export** on it packs the whole project folder into one zip, and **📥 Import** opens one: from another computer, from an older version, or a project folder you zipped yourself.
    - ✋ Pick from the list when the project already exists. A typo in a new name makes a new folder.
- 💡 **📂 No project** uses a workflow on its own, like any other workflow. Files go to `output/LC_H3/_No project/` with plain names (redo_00001, Bree_00001, etc.).
- **The folder is the archive.** It holds a copy of every picture, voice and RefMod the story uses. Zip it or move it and the whole project goes with it.
- A project made with the old **LC H3 Story** node is converted the first time you pick it in SR Showrunner. One way: its old story is kept as `story_before_suite.json`.

**📁 Project Settings**

- Writes down what a run used (model, text encoder, VAE, LoRAs, sampler, steps, etc.) into the project's `settings` folder, and shows on its face what changed since.
- **Why it matters:** a redo made with different settings than the movie looks different where you changed it. The face tells you before you run.
- **save:**
    - **every run** (SR Showrunner): the movie's settings.
    - **first run only** (SR RefMod Maker): the first RefMod writes them, later runs only show what changed.
    - **never** (SR Redo, SR Voice Studio): they only compare against the movie's settings. A redo with the wrong settings never rewrites them.

```
📂 ComfyUI/output/LC_H3/
└── 📂 <project>/
    ├── story.json, plan.json, files.json
    ├── <project>.mp4          the draft
    ├── <project>_redo.mp4     SR Redo
    ├── <project>_final.mp4    🎨 Post Processing
    ├── 📂 cast/<Name>/        RefMods, proof sheets, headshots
    ├── 📂 outfits/ places/ props/ shots/
    ├── 📂 voices/             voices saved here
    ├── 📂 lines/              whole scenes saved here
    │   └── 📂 cues/           one file per line
    ├── 📂 settings/           what each run used
    ├── 📂 views/              the 360 angles
    └── 📂 takes/              every shot Make renders (nothing is ever deleted)
```

---

## 🎴 SR RefMod Maker

**What is it?**

- One headshot in, five matching angles out, baked into a **RefMod** that H3 uses to keep the person the same in every shot.
- Face, three-quarter, side, back and front from the waist up. Five angles because H3 copies what it sees: give it a back and it knows what the back looks like when she turns around.
- 👗 **Outfit Mode** makes the clothes alone on a clear mannequin, so anyone in the cast can wear them.

### Start here

- **Project:** pick it first. Everything this run makes lands in that folder.
- **Name:** this name is used throughout. Several versions of the same person get their own names: "Parka_Krealism", "Parka_v2", etc.
    - ⚠️ A remake never overwrites: a name that's taken saves as name_2, name_3, etc. Give each version its own name and you always know which is which.

### The picture

- ***I cannot stress enough:*** 🗑️ in, 🗑️ out. A clean, high quality, front facing headshot.
- **Remove Background** cleans the face picture first.
- **Reference Boost:** 1.0 is standard. Clothes from your picture showing up in the angles? Lower it, or pick a different picture.
    - The **Reference Boost Mask 🎭** is optional. It helped a couple of times with full body pictures. Mostly not needed.

### The cast card

- The **Character anchor ⚓** goes on the end of every angle line, so all five match.
    - Who they are and their **build** (slim, curvy, heavyset, muscular), in a **plain white tank top**.
    - Example: "blonde woman with wavy hair and freckles, slim build, wearing a plain white tank top"
- Why the tank top? The cast card carries the face and the body. A picture of her in a dress makes every video want the dress. Clothes come from outfit RefMods.
- The build carries into every video, so say it.
- The **Generation anchor ⚓** adds a couple of quality words for realism. Leave it.
- **Model:** any Krea 2 model. Krealism V3.1 is set. **Steps** 8 to 10 (it really differs between models), **CFG** 1.0.

### Angles 🎴

- One line per angle, one picture each. Add or move a line? Change the angle names on the RefMod Maker to match, same order.
- Every line says **plain light grey background**. ⚠️ A background on a RefMod picture leaks into every shot it's used in.
- **⚠️ Make sure that ALL angles match.** H3 copies your references exactly, mistakes included. Look at the whole picture, not just the face: hood, collar, jacket open or closed, hair, shoes, accessories, etc.
    - **Hoods, zips, hair: pick one state.** Hood up in front and down in the back = two hoods at once. From the side it turned into a lion's mane 🦁. 💡 Hood down is the easy fix.
    - **Say what the back looks like.** Leave it open and it fills the coat with whatever is in front. Mine printed her lace top onto the back of the parka, and it showed up every time she turned around. Write it out: "the back of the parka is plain olive green fabric with no print or pattern".
    - **Shoes facing the right way.** The back view copies the boots from the front: laces and toes toward the camera on a body seen from behind 🤔. Describe the backs: "smooth heel counters with a small pull loop, no laces visible".
- A bad angle? Change the seed and run again. A RefMod with a bad side view teaches H3 a bad side view.

### 👗 Outfit Mode

- On = an outfit RefMod: the clothes alone on a clear mannequin, **front** and **back**, no face. Saved in **outfits**.
- Describe the clothes in **Outfit Description 👗**, head to toe. Include the footwear: it's huge for full body outfits.
- **Front Details** and **Back Details:** what only that side has. A buckle or a zipper goes in the front, a print or a seam in the back.
- Name the outfit simply ("red sundress") where you name the character, and use that name in your shots.
- The face picture and the voice are skipped (keep a picture loaded anyway).
- 💡 The cast card brings the body. The outfit RefMod brings the clothes.

### 🎨 Post Processing

- Color match, sharpening and natural look for every angle. What you see here is what goes into the RefMod.
- **Color Match:** matches the colors to your face picture. adain is the most common and stable.
- **LC Natural Look 🍃:** takes the AI look out without making the picture dull. 0.3 to 0.6 for most renders. **skin** calms orange and plastic skin on top of that.

### 🔍 QC + Final Gate 🛑

- The run stops at the **Final Gate** with every angle and its scores, before anything is saved.
- **Face** (LC Face Match 🪪): how close the face is to your picture.
    - 0.40 and up = ✅ the same person. Below 0.25 = ❌ a different person. In between = ⚠️ take a look.
    - Side and back views score low, and a full profile shows **⚠️ profile**. Look before you drop.
- **QC** (LC Vision Reviewer 🕵️): yes/no checks for hands, faces, artifacts, a supported pose and a match with the line. Add your own in **custom_checks**, written so yes = good ("Is she wearing the parka?").
    - ⚠️ A shortlist, not a judge. It misses things and flags things that are fine. Trust your eyes.
- A red ✕ in the corner = a likely drop. Nothing drops until you click it.
- ▶ Continue saves only what you kept and makes the RefMod. Nothing renders again.
- 💡 Low VRAM or in a hurry? Turn the Reviewer off on the Bypasser Panel. The gate still stops, just without that score.
- ✋ The first run downloads the face models (about 280 MB).

### 🎴 The RefMod

- Saved in the project: `cast/<Name>` for a character, `outfits` for an outfit. Showrunner's cards list them under **In this project**.
- **proof_sheet:** every kept angle as its own picture (folder `<name>_pictures`) and on one captioned sheet, `<name>_proof.jpg`. 💡 The quickest way to see what a RefMod holds before you use it.
- **names:** one per picture, in order. Drop a picture at the gate and its name goes with it.
- **Use Audio File 🔊** on = the voice clip goes in as `<Audio 1>`. Outfits never carry a voice.
- **short_edge:** leave around 1024. Each picture costs about 1280 tokens in H3.
- Using it outside the suite: **LC H3 RefMod Loader** → **LC H3 RefMod Apply** on the positive, then name them in the prompt: `<Picture 1>` to `<Picture 5>`, "She speaks in the voice from <Audio 1>."

---

## 🗣️ SR Voice Studio

**What is it?**

- **MiniMax H3** is the voice actor. It renders a tiny 512 scene, the picture is thrown away and the sound is the voice. No TTS engine, nothing extra to install.
- Two parts, one at a time, switched on the **Bypasser Panel** in ⚙️ Settings (turning one on turns the other off):
    - **Voice Design 🎤:** make a voice from a description, or keep one from a clip, and save it.
    - **Dialogue 🎭:** the cast speaks a script, one take per line, in each speaker's own voice.
- ✋ **First use downloads:** Whisper for **Check the line** (970 MB) and, on **LC Vision Loader 🔬**, **⬇ Download: Qwen3-VL-4B-abliterated** (about 3.3 GB).

### ⚙️ Settings

- Shared by both parts: model, text encoder, Turbo LoRA, steps, sampler and seed.
- **text_encoder:** the small nvfp4 one (15.7 GB). Tested against the 51.5 GB bf16: no difference on voices, and a lot faster.
- **steps:** 6 with the Pika Flex LoRA.
- **seed:** a new person in Voice Design, a new take of every line in Dialogue.

### Voice Design 🎤

- Pick who is speaking: sex, age, language, accent, texture. Each seed is a different person for the same picks.
- **tone** is where the emotion lives. Always in English, whatever the language: "starts quiet and shaky, then shouts the last word".
- **script:** set 13 s takes that move through feelings. **Custom** uses your own **line** and **tone**.
    - ⚠️ A saved voice only carries the range of its take. Give it 10 to 15 s with feeling, or everything made from it stays flat.
- 💡 An **accent** from another language gives you an American speaking Japanese.
- **Voice clip** (optional, on its own Bypasser): keeps a voice. The same person says the new line, in any language or accent. Age and pitch stay with the clip.
- **LC Voice Shaper 🦜:** pitch and **voice_size** move separately, so deeper sounds like a bigger person, not a slowed tape. **tremble** 0.3 to 0.5 for old age.
- **Check the line:** Whisper writes what it heard. Wrong words = new seed.
- **Save Voice 💾:** saved at -16 LUFS so voices mix cleanly later. ⚠️ Nothing saves until **save_output** is on.

### Dialogue 🎭

- **Cast 🎙️:** one **LC Load Voice** per speaker, chained for a bigger cast. **voice_name** is the name the script uses.
- **Script 📝:** where all the fun happens. One line each: `[Name|tone] words`.
    - Tone is how it sounds: "warm, a little shy". Keep actions out of the tone or it flattens the delivery.
    - `[pause:2]` on its own line, or inside one, adds that many seconds of silence.
    - 💡 Edit one line and only that line renders again. A new seed redoes them all.
- **fix_tones:** the vision model writes each short tag out as a full delivery line. 🫙 The secret sauce between dull and lively conversations.
- **fix_text:** fixes spelling and writes numbers out. Never translates. 🛟 A lifesaver against redoing a line over one messed up word.
    - Runs on your CPU: no VRAM, about 15 s a scene.
- **room:** what is heard around them. ⚠️ Never name voices or speech here, or H3 invents words.
- **Sound 🔊**
    - **level:** every line is brought to the same loudness so the speakers match (takes came out 5 to 7 dB apart). -16 is a good everyday level.
    - **room_fill:** gaps get the room's own quiet instead of dead silence.
    - **lead** / **tail:** the breath before and after each line when the cue sheet sizes its shot.
- **Save 💾:** top saves the whole scene (with a txt + srt transcript), bottom saves every line on its own, for the shots. Both land in the project's **lines** folder, and Showrunner's 🎙 picker lists them first.
    - ⚠️ Nothing saves until **save_output** is on.

---

## 🎬 SR Showrunner

**What is it?**

- You write the movie on one node (who is in it, where it happens, every shot), give each person and place a picture, and press **Run**. It renders the shots one after another with MiniMax H3 and joins them into one movie with sound and dialogue.
- **LC H3 Story (Suite)** is the board. The project comes from **📁 Project** above it, and every edit saves into the project folder by itself.
- **Do the steps in order.** Every step uses what the step before it made. Skipping ahead is the fastest way to get strangers in random rooms.
- 📘 Every button on the board, with screenshots: the [User Guide](USER_GUIDE.md). The screenshots show an older version, but the board is the same. Only the project bar is gone: the project comes from **📁 Project**.
- **Pictures and the movie are separate Runs.** **✨** on a picture slot makes that picture (Make stays off for it). **Run** makes the movie.
    - 💡 ✨ while the movie renders: the picture is queued after the shot rendering now, and the movie carries on after it.

### ⚙️ Settings

- **megapixels:** 0.82 = 1216 x 672 (16:9). 0.52 (960 x 544) is faster, but faces in wide shots get very small.
    - Keep one size for the whole project. Change it anyway and the next Run makes every shot made at the old size again (the **📐 size** line lists them).
    - 💡 Don't stress too much over quality here. Push out decent, but 1 MP just slows down what you can upscale in the end.
- **max_shot_seconds** (on the board, 20): the longest shot made in one go, up to 60. Longer shots are made in parts that carry on from each other.
    - 💡 One long take has no seams, so the face has fewer chances to drift. A 5090 makes 46 s in one go. Out of memory? Lower it or the size.
- **Steps:** 8 with **10Eros Max 8-step Turbo**, the model this workflow ships with. The turbo is built in, so the Turbo LoRA stays off.
- **Models:** leave the rest on **★ Recommended**. Stock H3 with the Pika Flex LoRA works well too, Singularity has voice issues.
- **Storyboard creator:** **Krea 2** makes the card pictures, **MOSS** lays the shots out from your boxes. Leave both on **★ Recommended** unless you have your own.

### Step 1: 🎬 Write the story

- **The look of the whole movie** (top line): a few words for the film style ("cinematic, soft natural light, shallow depth of field"). It goes into every shot.
- 💡 **✨ Write the story** (optional): type a short pitch and a local model fills in the look, cast, places and shots once. After that it's plain text you edit. **🔞 NSFW** is off by default.
- **🎭 Cast:** one card per person.
    - **Name:** start with a capital letter. Shots find people by this exact name.
    - **look:** head and hair only: age, face, eyes, freckles, skin, hair (length too). Never clothes, never body words: next to a bare-shouldered headshot they can make H3 leave the clothes off.
    - **face picture:** head and hair, calm neutral face. A smiling card gives you a smiling actor in every shot.
    - **👗 outfit:** what they wear from their first shot. ✋ Everyone needs clothes from somewhere. The headshot carries none.
    - **🎴 RefMod** and **🎤 voice** (optional): pick them from **In this project**. A RefMod with a voice fills 🎤 too. Your own clip wins.
    - 💡 With a RefMod, name the clothes in the 👗 box ("red sundress"). The RefMod carries the design, the name sets the color.
- **👗 Outfits:** a change of clothes, one card each.
    - **name:** a simple name: "red cocktail dress", "gym clothes". With a picture, it's all H3 reads. Never a list of pieces: shoes and pants in the words pull close-ups wide.
    - **description:** head to toe, a color with a shade for every item. Only the picture is made from it.
    - Everyone starts in their cast card's outfit. To change, pick another next to their name on a shot, or name it in the action ("Nova comes back in the red dress").
- **📍 Places:** one card per location.
    - **sound:** sounds you can hear, nothing else: "rain on the glass, cups clinking, footsteps".
        - ✋ **Never write who speaks** ("nobody speaks", "no voices"). Naming speech makes H3 speak.
    - **room picture:** the place, **empty**.
    - **🧭 room angles:** up to 3 more views of the same room, each one sent to H3 as its own picture. One picture and H3 invents the rest of the room (a white fireplace where yours is stone). Four and the room holds from every side. Best with Ref2VA.
        - ⚠️ Separate pictures only. A 2x2 sheet in one picture comes out as a split screen.
        - 💡 Have a 🌐 360? **🧭 from 360** cuts the other three sides out of it for you.
    - **🌐 360** (recommended): **one** panorama of the whole room. The Story cuts each shot's view out of it by itself.
        - Set it once: turn the viewer under the place until it shows what your wide shot shows (**📷 the wide shot faces**). Close-ups across a table get the reverse angle automatically.
- **👜 Props:** only for an object that must look the same in every shot. ✋ Use the card's **exact words** in a shot's action ("Nova opens the red umbrella").
- **📚 Library:** every cast, outfit, prop and 🌐 360 slot has a Library tab: 102 ready-made pictures. Browse them all: [LC H3 Library on Hugging Face](https://huggingface.co/datasets/Lonecatone23/lc-h3-library)
- **🎞 Shots:** one card per shot, top to bottom is the movie.
    - **framing:** wide, side view, two-shot, medium, close-up, extreme close-up, over the shoulder, from behind, custom.
        - 💡 A face in a wide shot is only about 45 to 75 px wide, so mouths can garble. Use a medium shot, two-shot or over the shoulder when a face or a line matters.
    - **who's in it:** check the names, and pick each person's outfit right next to theirs. Nobody checked = the place alone (only a voiceover can speak).
    - **move:** still is the safest.
    - **✂ cut / 🎞 keep rolling:** cut almost always. Keep rolling carries straight on from the end of the shot before, and 🔒 locks its framing, place and outfits to that shot.
    - **seconds:** empty (**auto**) fits the action and the line.
    - **action:** what happens before the line. Short sentences, present tense, one thing each.
    - **speaker** + **line:** one line per shot, the words exactly as they say them.
        - 🎙 (optional): pick a line you recorded in Voice Studio. The words and speaker fill in, the shot fits its length, and H3 acts to your clip.
        - 👂 **Cut to listener** (on a shot with a recorded line 🎙): the picture cuts to the person listening in the middle of the line, and the voice plays on. Pick **close-up** or **over the shoulder**.
            - ✋ **The yellow extra card is supposed to be there.** On shot 13 it is **13a**. It renders as its own shot, then gets cut into the first one when the movie is joined.
            - Each card's preview plays only its own shot. The cut shows in the joined movie.
            - **cut at**: seconds into the line. Empty is auto. A new number only joins the movie again.
    - **after:** what happens once the line is spoken (the cup arriving after she orders).
    - **🎛 LoRA for this shot:** any LoRA for this shot only. The next cut starts without it.
- **H3 prompt** (under each shot): the shot's lines and the Story's warnings (🛑 must fix, ⚠️ should look at). **↻** builds it again so you see what will be sent, **✎ Edit** lets you write it yourself.

### Step 2: 📸 Make the pictures

- Press **✨** on a picture slot. The picture lands on its card by itself.
    - ✋ **Name the card first.** A blank name never writes over a picture.
    - The old picture is kept: **↶** brings it back (the last 8 are kept).
- ✋ **Cast, outfit and prop pictures always end up on plain grey.** A card's own background, props and expression leak into every shot it's in.
- 💡 Not happy? Press **✨** again: the seed changes every time.
- 💡 **360 panorama:** make a few and keep one with a level horizon and nobody in it.

### Step 3: 🗺️ Storyboard (optional, recommended)

- On each shot card, press **📐** and draw a box for each person (and prop) where they should be. Then **✨** on the shot's **🖼 start** slot: MOSS lays it out, Krea 2 redraws it sharp with your cast cards.
- ✋ **The start frame is the action's first moment.** Nova already seated + "Nova comes back and sits down" gave a second Nova walking in.
- ✋ **H3 copies a start frame exactly.** A soft or wrong picture makes a soft or wrong shot.
- ✋ **Box only who changes.** Everyone boxed is drawn again, and their face can drift.
- **🏁 end:** pin one only when the action ends on it ("she stops at the door"). A person who gets there early stands frozen.

### Step 4: 🎥 Make the movie

- Press **Run**. **Make** renders every shot that isn't made yet and joins the draft as it goes: `<project>.mp4`.
- **Stop** ends it. Run again and it picks up where it stopped.
- **The board** (under the shots):
    - ✅ made, ✏️ changed since it was made, 🔒 locked.
    - ▶ plays a shot. 🎬 plays the whole movie.
    - ↻ makes **that one shot** again with a new seed. Nothing after it is touched, and the old take stays in `takes/`.
    - 🔓 locks a keeper so nothing remakes it. The button turns 🔒: click it again to unlock.
- **Changed a shot?** It turns ✏️. Run remakes only the ✏️ shots.
- **📌 Anchors** keep the room the same across cuts.
    - The first wide shot made in a place becomes its anchor by itself.
    - Better: ▶ a made shot, pause on a frame where the room and everyone in it look right, press **📌 Room anchor**.
- **✂ Start scene here / End scene here** (same player): the movie cuts into or out of the shot at this frame. Nothing is made again, and **↺ Whole shot** undoes it.
- **info** after every shot: **face match** 0.55 and up = same person, under 0.40 = someone else (↻ it).

### Step 5: 🎨 Post Processing (when the movie is done)

- ⚠️ **It will not save unless Save Video 💾 is switched on!**
- Watch the draft first and fix moments with **SR Redo**.
- Turn on **🖼️ Post Processing 🎞️ Bypasser**. The next Run finishes the newest movie in the project (the draft, or your latest redo) and saves `<project>_final`. 💡 Turn it back off afterwards, or every Run finishes the movie again.
- Keep **Make** on: with every shot made it just hands over the movie. Nothing renders again.
- On the panel, in this order:
    - **De-stutter** 〰️: fixes the turbo stutter (every 4th frame holding still). **auto** only touches shots that need it.
    - **Frame Interpolate** 24 → 48: about half the jitter for a sliver of detail. Under a minute.
    - **Relay VSR:** 2x with faces on. It saves straight into Save Video a few frames at a time, so long movies don't fill your RAM.
    - **Audio Volume** and **Audio EQ:** leave them off if the sound is fine.
    - **🎵 Music track:** one music file under the whole movie. **music_db** -18 sits under the voices, **duck_music** -6 to -12 keeps the lines clear over a score.

---

## 🔧 SR Redo

**What is it?**

- Remakes one moment of a finished movie and leaves every other frame alone.
- A new line, a new action, new sound, or a different voice.
- New lines stay in the speaker's own voice, taken from their other lines in the movie.

### ✋ Do not start or end in the middle of speech or motion.

- 💡 Put the handles in the pauses. That's most of the trick.

### 🎞️ Loading the movie

- Pick the project in **📁 Project**: its newest movie opens (the draft, or your latest redo). A `_final` is never loaded here.
    - 🚫 Nothing loads? That project has no movie yet.
- To use another file, paste its path. A path always wins.
- Drag the handles over the part to redo. **selection** stays on **mark**: the whole movie goes in and the bar turns amber.

### ⚙️ User Settings

- **Prompt:** write it like a shot: who is there, `Place:`, `Camera:`, the action, `Sound:`.
    - Times count from the start of your selection. `At 0.50 seconds` is half a second in.
    - New line: put it in quotes, or the lips stop moving.
    - 💡 A new line fits in 2.5 to 4 seconds. A big action needs about 4, plus room for its exit. Squeeze a waiter into 2 seconds and he never leaves the table 🤔
- **Model:** match the movie. The **📁 Project Settings** face shows what differs from the movie's run.
- **Steps:** 8 with the Turbo LoRA or a model that has turbo built in. 20 to 25 without.
- **Hold frames:** real frames kept on each side. 12 works.
- **Max Resolution:** the long side of the take. Join scales it back to the movie's size.

### ✂️ LC H3 Redo

- **redo:**
    - **picture + sound:** new action and a new line.
    - **picture only:** new action, the movie's sound stays.
    - **sound only:** the picture stays, H3 redoes the sound. Use it to re-roll the tone of a line, same words in the prompt.
    - **voice swap:** nothing renders. The voice in **LC Load Voice** takes over the line, same words and timing. **passes** 1 is plenty, past 3 it smears.
- **keep_voice:** on, new lines keep the speaker's voice. It's one voice per redo. Two people talking? Plug a clip of the right one into **voice** (10 to 20 seconds).
- 💡 Watch the live preview. If the take goes wrong, cancel it and change the seed.

### 🎨 Final Output

- All three are off for a raw H3 movie. Turn them on when the movie was finished, so the take matches it.
    - **Color Match:** pulls the take's color back to the movie. Lower it when the prompt changes the light on purpose.
    - **Frame Interpolate:** **Match source frame rate** on.
    - **Relay:** when the movie was upscaled, or the take looks soft next to it.
- **info** on Join rates both seams. If one jumps, try another seed.
- Saves as `<project>_redo`. 💡 Another pass? It opens the redo next time: mark the next part.

⚠️ **Disclaimer:** you are responsible for what you make with this workflow. I am not responsible for how you use it.

---

## ✍️ Prompting H3

📖 **The full guide:** [H3 Showrunner Prompting Guide](PROMPTING_GUIDE.md)

- **Looks:** one line each, head and hair only. Say the hair length, or H3 picks one.
- **Close-ups:** don't name the other person in the action. "Anika stares at Nova" made H3 cut to Nova halfway through Anika's close-up. "Anika stares across the table" kept her the whole shot.
- **Count props once:** "Each of them holds one cup." Or extras show up.
- **No mouth actions during a line:** drinking or eating while talking loses the lips. Write the sip after the line.
- **Say what happens:** "Nova sits still and listens".

**🎴 With a RefMod**

- **Match the RefMod in words.** Hood down in the angles = "hood down on her shoulders and her hair loose" in the prompt. Every time.
- **H3 follows the words over the pictures.** Anything you want, write it.
    - Want her to turn around? "with her back to the camera ... She turns around to face the camera".
- **"One continuous shot, no cuts."** Keeps it from jumping to a new framing.
- **Voice:** "She speaks in the voice from <Audio 1>." plus "The only voice is her own quoted line."
    - No line in the shot? Leave the voice out. A voice with nothing to say turns into babble.

---

## Summary

- People first (**SR RefMod Maker**), then voices (**SR Voice Studio**), then the movie (**SR Showrunner**), then fixes (**SR Redo**). One **📁 Project** ties them together.
- Most bad shots come from the references, not the sampler: matching angles, a neutral face, clothes from somewhere, an empty room.
- Make the draft at a decent size, fix it with Redo, and spend the time on post processing once, at the end.

*"True Nothing is. Permitted Everything is"*- Yoda Auditore, **Assassin's Wars**
