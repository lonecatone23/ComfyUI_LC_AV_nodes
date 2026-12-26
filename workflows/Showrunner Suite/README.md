# Showrunner Suite Instruction Guide 🎬

## Introduction:

If you don't already know me, my passion is building workflows. I spend countless hours trying to find the best ways to accomplish generation, upscaling, detailing, and more. If you have uploaded a workflow on this site, odds are I've looked at it. When a custom node pack comes out, I study the example workflows. Then I try to build the best possible workflows I can, in the hope that people will not only be able to generate the highest quality images out there, but also learn from my process, just as I have learned from the workflows created by those before me.

**This started as a concept. I wanted to make a better version of LTX or MiniMax Director. I originally built the first Showrunner [HERE](https://civitai.red/models/3042436/minimax-showrunner-pro-grade-video-director-or)**

I wasn't quite happy with it and hardly used it. It had issues I wanted to fix.

**A single video is easy. Everyone does it. This is what isn't easy:**

- making the clips blend seamlessly
- keeping the action going the same way
- keeping the color consistent
- keeping the characters the same
- keeping the voice the same
- getting actual emotions
- keeping the room the same
- returning to the same spot after a cut
- redoing a scene you don't like
- making a soundtrack that sounds like a soundtrack, not a tin can 🥫
- saving an entire project so you can go back and forth

**So I went to work...**

### In this guide, we'll discuss the following:

- ✋ Read this first
- 📁 The Project
- 🎴 SR RefMod Maker
- 🗣️ SR Voice Studio
- 🎬 SR Showrunner
- 🔧 SR Redo
- ✍️ Prompting H3
- Get the nodes and workflows

---

### ✋ Read this first

- The suite is four workflows that share one **📁 Project**. Each one does one job and saves into the same folder, so the next one finds it.
    - **SR RefMod Maker 🎴:** your cast and their outfits.
    - **SR Voice Studio 🗣️:** their voices, and whole spoken scenes.
    - **SR Showrunner 🎬:** the cards, the shots and the draft movie.
    - **SR Redo 🔧:** fixes a shot, or part of one, without touching the rest.
- Make the people first, then the voices, then the movie. Showrunner's cards list what is already **In this project**.
- Every workflow has a guided tour and notes in English, 中文, 日本語, 한국어 and Português.
- 🛑🚫✋ **Do not manually bypass anything!** There are switches for everything.

---

## 📁 The Project

- **The project name carries over to every workflow.** **Load** one from the dropdown, or pick **➕ new project** and type its name.
- ✋ ***Pick from the list when the project already exists.*** A typo in a new name makes a new folder.
- **Export** packs the whole project into one zip. **Import** opens it on another computer.
- 💡 You can **copy and paste** from one project to another.
- 📁 The folder tree 🪾 is broken down with detailed descriptions of what is where.

    ![Project folder tree](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/14dcd8a3-db3f-47f8-a476-6da9b73a7506/original=true/project_tree.jpeg)

- **📁 Project Settings**
    - **Why does the video look different where I changed it? 🤔😠**
    - Every change in how a video is made (steps, sampler, scheduler, LoRAs, model, etc.) has a major effect on how it comes out.
    - Even the slightest change can make a video seem off.
- **Project Settings** writes down what a run used (model, text encoder, VAE, LoRAs, sampler, steps, etc.) and shows on its face what changed since.
    - *note:* you still have to enter the settings into the Model Optimizer, LoRA Loader and KSampler Configure.

![Project Settings](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/38a03ed0-bbdd-44f3-bc90-0f71eb8ce4e1/original=true/project_settings.jpeg)

---

## 🎴 SR RefMod Maker

**What is it?**

- One headshot in, five matching angles out, baked into a **RefMod** that H3 uses to keep the person the same in every shot.
- Face, three-quarter, side, back and front from the waist up. Five angles because H3 copies what it sees: give it a back and it knows what the back looks like when she turns around.
- 👗 **Outfit Mode** makes the clothes alone on a clear mannequin, so anyone in the cast can wear them.

### Start here

- **Project:** pick it first. Everything this run makes lands in that folder.

    ![Project](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/40d8795d-af82-4324-8039-9515188b6558/original=true/refmod_project.jpeg)

- **Name:** this name is used throughout. Several versions of the same person get their own names: "Parka_Krealism", "Parka_v2", etc.

    ![Name](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/91f5fb9d-7a7e-4609-a344-6c637b22dfe7/original=true/refmod_name.jpeg)

    - ⚠️ A remake never overwrites: a name that's taken saves as name_2, name_3, etc. Give each version its own name and you always know which is which.

### The picture

- ***I cannot stress enough:*** 🗑️ in, 🗑️ out. A clean, high quality, front facing headshot.
- **Remove Background** cleans the face picture first.
- **Reference Boost:** 1.0 is standard. Clothes from your picture showing up in the angles? Lower it, or pick a different picture.
    - The **Reference Boost Mask 🎭** is optional. It helped a couple of times with full body pictures. Mostly not needed.

![The picture](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/6377e05e-9929-4803-8bb6-2b2e9522ad2d/original=true/refmod_picture.jpeg)

### The cast card

- The **Character anchor ⚓** goes on the end of every angle line, so all five match.
    - Who they are and their **build** (slim, curvy, heavyset, muscular), in a **plain white tank top**.
    - Example: "blonde woman with wavy hair and freckles, slim build, wearing a plain white tank top"

    ![Anchors](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/6d135c2c-26a3-4919-82a6-fc3f0ce9f8a4/original=true/refmod_anchors.jpeg)

- **Why the tank top?** The cast card carries the face and the body. A picture of her in a dress makes every video want the dress. Clothes come from outfit RefMods.
    - 💡 The lack of clothes is also an option, but that person then tends to show up that way in a lot of shots.
    - Body weight and type carry over, so be descriptive.
- The **Generation anchor ⚓** adds a couple of quality words for realism. Leave it.
- **Model:** any Krea 2 model. Krealism V3.1 is set. **Steps** 8 to 10 (it really differs between models), **CFG** 1.0.

### Angles 🎴

- One line per angle, one picture each. Add or move a line? Change the angle names on the RefMod Maker to match, same order.
- Every line says **plain light grey background**. ⚠️ A background on a RefMod picture leaks into every shot it's used in.
- A bad angle? Change the seed and run again. A RefMod with a bad side view teaches H3 a bad side view.

### 👗 Outfit Mode

- On = an outfit RefMod: the clothes alone on a clear mannequin, **front** and **back**, no face. Saved in **outfits**.
- Describe the clothes in **Outfit Description 👗**, head to toe. Include the footwear: it's huge for full body outfits.
- **Front Details** and **Back Details:** what only that side has. A buckle or a zipper goes in the front, a print or a seam in the back.
- Name the outfit simply ("red sundress") where you name the character, and use that name in your shots.
- The face picture and the voice are skipped (keep a picture loaded anyway).
- 💡 The cast card brings the body. The outfit RefMod brings the clothes.

![Outfit Mode](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/e4d6d7f2-d35a-4960-b72c-c465dcc9da7e/original=true/refmod_outfit.jpeg)

### General

- **⚠️ Make sure that ALL angles match.** H3 copies your references exactly, mistakes included. Look at the whole picture, not just the face: hood, collar, jacket open or closed, hair, shoes, accessories, etc.
    - **Hoods, zips, hair: pick one state.** Hood up in front and down in the back = two hoods at once. From the side it turned into a lion's mane 🦁. 💡 Hood down is the easy fix.
    - **Say what the back looks like.** Leave it open and it fills the coat with whatever is in front. Mine printed her lace top onto the back of the parka, and it showed up every time she turned around. Write it out: "the back of the parka is plain olive green fabric with no print or pattern".
    - **Shoes facing the right way.** The back view copies the boots from the front: laces and toes toward the camera on a body seen from behind 🤔. Describe the backs: "smooth heel counters with a small pull loop, no laces visible".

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

![Final Gate](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/2d400560-0720-4393-805f-28b7b5b20513/original=true/refmod_gate.jpeg)

### 🎴 The RefMod

![RefMod Maker](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/c9afb0f1-ccf2-48b4-aa69-44af751676ca/original=true/refmod_maker.jpeg)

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

    ![Bypasser Panel](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/9ad2976f-0b3c-455e-b132-52857b79e16d/original=true/voice_bypasser.jpeg)

- **Voice Design 🎤:** make a voice from a description, or keep one from a clip, and save it.

    ![Voice Design](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/c5f13cf1-692e-46d4-9de3-af5e7a503f11/original=true/voice_design.jpeg)

- **Dialogue 🎭:** the cast speaks a script, one take per line, in each speaker's own voice.

    ![Dialogue](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/d3a754cd-d686-4161-91a2-84768a075f1f/original=true/voice_dialogue.jpeg)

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

    ![Voice Shaper](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/b10be6fa-c8fb-496f-bd9a-565af9f65d25/original=true/voice_shaper.jpeg)

- **Check the line:** Whisper writes what it heard. Wrong words = new seed.
- **Save Voice 💾:** saved at -16 LUFS so voices mix cleanly later. ⚠️ Nothing saves until **save_output** is on.

▶ [Voice Design in action (video)](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/34160a62-b4d9-4dd5-9dce-43bb82c0c4b0/original=true/voice_design.mp4)

### Dialogue 🎭

- **Cast 🎙️:** one **LC Load Voice** per speaker, chained for a bigger cast. **voice_name** is the name the script uses.

    ![LC Load Voice](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/1484af6c-caa5-479c-9fb9-c1c50be437d5/original=true/load_voice.jpeg)

- **Script 📝:** where all the fun happens. One line each: `[Name|tone] words`.
    - Tone is how it sounds: "warm, a little shy". Keep actions out of the tone or it flattens the delivery.
    - `[pause:2]` on its own line, or inside one, adds that many seconds of silence.
    - 💡 Edit one line and only that line renders again. A new seed redoes them all.
- **fix_tones:** the vision model writes each short tag out as a full delivery line. **🫙 The secret sauce between dull and lively conversations.**
- **fix_text:** fixes spelling and writes numbers out. Never translates. 🛟 A lifesaver against redoing a line over one messed up word.
    - Runs on your CPU: no VRAM, about 15 s a scene.
- **room:** what is heard around them. ⚠️ Never name voices or speech here, or H3 invents words.
- **Sound 🔊**
    - **level:** every line is brought to the same loudness so the speakers match (takes came out 5 to 7 dB apart). -16 is a good everyday level.
    - **room_fill:** gaps get the room's own quiet instead of dead silence.
    - **lead** / **tail:** the breath before and after each line when the cue sheet sizes its shot.
- **Save 💾:** top saves the whole scene (with a txt + srt transcript), bottom saves every line on its own, for the shots. Both land in the project's **lines** folder, and Showrunner's 🎙 picker lists them first.

    ![Save](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/89dc3d8b-d253-49a9-96c1-0c70ab0405d3/original=true/voice_save.jpeg)

    - ⚠️ Nothing saves until **save_output** is on.

---

## 🎬 SR Showrunner

**What is it?**

- You write the movie on one node (who is in it, where it happens, every shot), give each person and place a picture, and press **Run**. It renders the shots one after another with MiniMax H3 and joins them into one movie with sound and dialogue.
- **LC H3 Story (Suite)** is the board. The project comes from **📁 Project** above it, and every edit saves into the project folder by itself.

    ![Project](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/c6574f9e-88e3-46cd-a5fd-916d9c204c88/original=true/showrunner_project.jpeg)

- **Do the steps in order.** Every step uses what the step before it made. Skipping ahead is the fastest way to get strangers in random rooms (unless you're into that sort of thing 🤔).
- 📘 Every button on the board, with screenshots: the [User Guide](https://github.com/lonecatone23/ComfyUI_LC_AV_nodes/blob/main/docs/showrunner/USER_GUIDE.md). The screenshots show an older version, but the board is the same. Only the project bar is gone: the project comes from **📁 Project**.
- **Pictures and the movie are separate Runs.** **✨** on a picture slot makes that picture (Make stays off for it). **Run** makes the movie.
    - 💡 ✨ while the movie renders: the picture is queued after the shot rendering now, and the movie carries on after it.

### ⚙️ Settings

- **megapixels:** 0.82 = 1216 x 672 (16:9). 0.52 (960 x 544) is faster, but faces in wide shots get very small.
    - Keep one size for the whole project. Change it anyway and the next Run makes every shot made at the old size again (the **📐 size** line lists them).
    - 💡 Don't stress too much over quality here. Push out decent, but 1 MP just slows down what you can upscale in the end.
- **max_shot_seconds** (on the board, 20): the longest shot made in one go, up to 60. Longer shots are made in parts that carry on from each other.
    - 💡 One long take has no seams, so the face has fewer chances to drift. A 5090 makes 46 s in one go. Out of memory? Lower it or the size.
- **Steps:** 8 with `10Eros_Max_8stepTurbo_v1.0_ref2va-native_int8`, the model this workflow ships with. The turbo is built in, so the Turbo LoRA stays off.
- **Models:** leave the rest on **★ Recommended**. Stock H3 with the Pika Flex LoRA works well too, Singularity has voice issues.
    - **Straight up stay away from merges.** I've spent hours on wasted benches because someone wants to merge a few models with popular names and not actually put in the work. 💩
- **Storyboard creator:** **Krea 2** makes the card pictures, **MOSS** lays the shots out from your boxes. Leave both on **★ Recommended** unless you have your own.

### Step 1: 🎬 Write the story

![Story board](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/ef57e051-d71f-4096-b5c4-66765bfe2f92/original=true/story_board.jpeg)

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
    - Everyone starts in their cast card's outfit. To change, pick another next to their name on the shot, or name it in the action ("Nova comes back in the red dress").
- **📍 Places:** one card per location.
    - **sound:** sounds you can hear, nothing else: "rain on the glass, cups clinking, footsteps".
        - ✋ **Never write who speaks** ("nobody speaks", "no voices"). Naming speech makes H3 speak.
    - **room picture:** the place, **empty**.
    - **🧭 room angles:** up to 3 more views of the same room, each one sent to H3 as its own picture. One picture and H3 invents the rest of the room (a white fireplace where yours is stone). Four and the room holds from every side. Best with Ref2VA.
        - ⚠️ Separate pictures only. A 2x2 sheet in one picture comes out as a split screen.
        - 💡 Have a 🌐 360? **🧭 from 360** cuts the other three sides out of it for you.
    - **🌐 360** (recommended): **one** panorama of the whole room. The Story cuts each shot's view out of it by itself.
        - Set it once: turn the viewer under the place until it shows what your wide shot shows (**📷 the wide shot faces**). Close-ups across a table get the reverse angle automatically.
        - **▶ 360 prompt:** the exact words the 360 is made from. Something wrong in it? **✎ Edit**, **Use this text**, then **✨**.
- **👜 Props:** only for an object that must look the same in every shot. ✋ Use the card's **exact words** in a shot's action ("Nova opens the red umbrella").
- **📚 Library:** every cast, outfit, prop and 🌐 360 slot has a Library tab: 102 ready-made pictures. Browse them all: [LC H3 Library on Hugging Face](https://huggingface.co/datasets/Lonecatone23/lc-h3-library)
- **🎞 Shots:** one card per shot, top to bottom is the movie.
    - **framing:** wide, side view, two-shot, medium, close-up, extreme close-up, over the shoulder, from behind, custom.
        - 💡 A face in a wide shot is only about 45 to 75 px wide, so mouths can garble. Use a medium shot, two-shot or over the shoulder when a face or a line matters.
    - **who's in it:** check the names, and pick each person's outfit right next to theirs. Only the people checked are sent to H3. Nobody checked is an empty shot (the place alone, only a voiceover can speak).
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
        - **(V.O.)** next to a name is a voiceover: heard, and the people in the picture keep their lips closed.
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

![Make](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/f52121df-be72-4afc-9ec3-58cfe1195faa/original=true/make.jpeg)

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
- **background** (on Make, off by default): each place's own sound runs under all of its shots, so the rain keeps going when somebody talks. **background_volume** -30 is soft, -27 is clearly heard. Animals and voices are skipped.
- **info** after every shot: **face match** 0.55 and up = same person, under 0.40 = someone else (↻ it).
    - *note:* this scale is higher than the RefMod gate's on purpose. Here every frame is checked against all five cast angles and the best match counts, so the same person scores around 0.8.

### Step 5: 🎨 Post Processing (when the movie is done)

- ⚠️ **It will not save unless Save Video 💾 is switched on!**
- Watch the draft first and fix moments with **SR Redo**.
- Turn on **🖼️ Post Processing 🎞️ Bypasser**. The next Run finishes the newest movie in the project (the draft, or your latest redo) and saves `<project>_final`. 💡 Turn it back off afterwards, or every Run finishes the movie again.
- Keep **Make** on: with every shot made it just hands over the movie. Nothing renders again.
- On the panel, in this order:
    - **De-stutter** 〰️: fixes the turbo stutter (every 4th frame holding still). **auto** only touches shots that need it.

        ![De-stutter](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/1c1d055c-9f3c-4ae2-be63-f22632530fe3/original=true/destutter.jpeg)

    - **Frame Interpolate** 24 → 48: about half the jitter for a sliver of detail. Under a minute.
    - **Relay VSR:** 2x with faces on. **It saves straight into Save Video a few frames at a time, so long movies don't fill your RAM.**

        ![Relay VSR](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/916bd27f-9560-43ab-b820-a27be4180216/original=true/relay.jpeg)

    - **Film Grain 🎞️:** a light grain over the finished picture. **strength** 0.25 is a good everyday setting.
    - **Audio Volume** and **Audio EQ:** leave them off if the sound is fine. Realistically a setting I set once, then leave.

        ![Audio](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/24aeb750-5914-4e37-940a-9b5be674e98b/original=true/audio.jpeg)

    - **🎵 Music track:** one music file under the whole movie. **music_db** -18 sits under the voices, **duck_music** -6 to -12 keeps the lines clear over a score.

![Post Processing](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/0e5b3059-2de4-43b1-8b5c-48ce361c5598/original=true/post_processing.jpeg)

---

## 🔧 SR Redo

**What is it?**

- Remakes one moment of a finished movie and leaves every other frame alone.
- A new line, a new action, new sound, or a different voice.
- New lines stay in the speaker's own voice, taken from their other lines in the movie.

### ✋ Do not start or end in the middle of speech or motion.

- 💡 Put the handles in the pauses. That's most of the trick.

### 🎞️ Loading the movie

![Loading the movie](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/5187fc54-0ca1-474b-b49b-0a1208b6d45c/original=true/redo_load.jpeg)

- Pick the project in **📁 Project**: its newest movie opens (the draft, or your latest redo). A `_final` is never loaded here.
    - 🚫 Nothing loads? That project has no movie yet.
- To use another file, paste its path. A path always wins.
- Drag the handles over the part to redo. **selection** stays on **mark**: the whole movie goes in and the bar turns amber.

### ⚙️ User Settings

- **Prompt:** write it like a shot: who is there, `Place:`, `Camera:`, the action, `Sound:`.
    - Times count from the start of your selection. `At 0.50 seconds` is half a second in.
    - New line: put it in quotes, or the lips stop moving.
    - 💡 A new line fits in 2.5 to 4 seconds. A big action needs about 4, plus room for its exit. Squeeze a waiter into 2 seconds and he never leaves the table 🤔
- **Model:** match the movie. It ships with `h3ErosMax_beta7_int8`. The **📁 Project Settings** face shows what differs from the movie's run.
- **Steps:** 8 with the Turbo LoRA or a model that has turbo built in. 20 to 25 without.
- **Hold frames:** real frames kept on each side. 12 works.
- **Max Resolution:** the long side of the take. Join scales it back to the movie's size.

### ✂️ LC H3 Redo

![LC H3 Redo](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/7727bcc9-df4b-4ecc-9397-d0a72c74ecf6/original=true/redo.jpeg)

- **redo:**
    - **picture + sound:** new action and a new line.
    - **picture only:** new action, the movie's sound stays.
    - **sound only:** the picture stays, H3 redoes the sound. Use it to re-roll the tone of a line, same words in the prompt.
    - **voice swap:** nothing renders. The voice in **LC Load Voice** takes over the line, same words and timing. **passes** 1 is plenty, past 3 it smears.
- **keep_voice:** on, new lines keep the speaker's voice. It's one voice per redo. Two people talking? Plug a clip of the right one into **voice** (10 to 20 seconds).

    ![LC Load Voice](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/61c6152d-689f-4c7b-a5d2-96c18a9db76f/original=true/redo_voice.jpeg)

- 💡 Watch the live preview. If the take goes wrong, cancel it and change the seed.

### 🎨 Final Output

- All three are off for a raw H3 movie. Turn them on when the movie was finished, so the take matches it.
    - **Color Match:** pulls the take's color back to the movie. Lower it when the prompt changes the light on purpose.
    - **Frame Interpolate:** **Match source frame rate** on.
    - **Relay:** when the movie was upscaled, or the take looks soft next to it.
- **info** on Join rates both seams. If one jumps, try another seed.

    ![Redo Join](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/0127bd05-5916-4b53-8346-0f64f8c8444a/original=true/redo_join.jpeg)

- Saves as `<project>_redo`. 💡 Another pass? It opens the redo next time: mark the next part.

**⚠️ Disclaimer:** you are responsible for what you make with this workflow. I am not responsible for how you use it.

---

## ✍️ Prompting H3

### ✋ The rules that matter most

- **Words beat pictures.** H3 follows the words first. When the words and a picture disagree, the words win.
    - Tested: an outfit named "blue dress" with a picture of a red dress came out blue, 8 of 8 times.
- **One thing, one name, everywhere.** People, outfits and props are found by their exact name. "the red umbrella" on the card and "opens the red umbrella" in the action match. "her umbrella" doesn't.
- **Every picture is copied, not just the face.** Background, clothes, pose and expression all leak into the shots. That's why the cards are plain.

### How H3 reads your cards

- You never write the prompt by hand. Open a shot's **H3 prompt** to see it: **↻** refreshes it, **✎ Edit** lets you rewrite it.
- **Cast line:** who is in the shot, their look, "wearing <outfit>", plus the movie's look.
- **Place:** the place card's description.
- **Camera:** the framing, who it's on, the move and what's behind them.
- **Timed beats:** the action, the line and the after, each at its moment ("At 0.60 seconds, Nova says: ...").
- **Sound:** the place's sound, plus "The only voice is the quoted line" or "Nobody speaks."
- With it go the pictures the shot needs: RefMods, voices, outfits, props, the room and the start frame.

### 👗 Outfits with RefMods

- The cast RefMod brings the body in a plain tank top. The outfit RefMod brings the clothes.
- **The 👗 name does the talking.** "red sundress", "gym clothes": the name sets the type and the color, the RefMod fills in the design.
    - Never a list of pieces. Shoes and pants in the name pull close-ups wide.
- **A color with a shade for every item** in the description: "faded olive", "deep red". An item with no color gets a random one every shot.
- Everyone starts in their cast card's outfit. To change, pick one on a shot with 👗, or name it in the action. They stay in it from that shot on.

### 🛑 Don't name the other person in a close-up

- ❌ "Anika stares at Nova" made H3 cut to Nova halfway through Anika's own close-up, even with only Anika's pictures sent.
- ✅ "Anika stares across the table, surprised." kept her the whole shot (face match 0.32 → 0.79).

### 🗣️ Lines

- Word for word in the **line** box, and pick the **speaker**.
- **One line per shot.** Two people talking = shot and reverse shot.
- **About 2.5 words a second.** Auto length fits it.
- **No mouth actions during the line** (drinking, eating, smoking). Put the sip in **after**.
- **after:** what happens once the line is said. Leave spare time empty and H3 says the line again.
- **(V.O.):** heard off screen, lips closed. The only kind of line an empty shot can have.
- Don't reorder the cast mid-project. Speaker 1 is the first person on the cast list for the whole movie.

### 🔇 Silent shots

- A shot with no line is silent only if nothing in it mentions speech. The Story adds "Nobody speaks." by itself, so don't add your own.
- A voice clip on a silent shot makes H3 babble. The Story only sends voices to shots with a line.
- No "slightly open mouth" or "about to speak".
- Hear a language you didn't write? Look at the place's sound line first.

### 💬 Two people talking

- **Keep both of them in the frame.** Use **over the shoulder** or **two-shot**, so it feels like one conversation.
- Cutting between close-ups puts opposite sides of the room behind them. It can feel like two different rooms.
    - 💡 Want the close-ups anyway? Press **🌐** on one of the shot cards and turn the view until the backgrounds match up.
- **Seats go in the action:** "Nora sits in a brown leather armchair and smiles."
- **They swapped sides between shots?** Press **↻** on the shot that's wrong. It may take a couple of tries.

### 🎥 Close-ups across a table

- The Story writes the camera for you: "faces the camera, eyes just past the lens to the left/right, toward the person across the table". That's what makes them look at each other across the cut.
- Writing it yourself? "Seen straight on from across the table, nobody in the foreground, eyes just past the lens to the left."
- Say what's behind each of them in the shot's **behind** box. The 360 shows it, the words make it stick.

### 🎬 Prompting H3 with a RefMod

- **Match the RefMod in words.** Hood down in the angles = "hood down on her shoulders and her hair loose" in the prompt. Every time.
- **H3 follows the words over the pictures.** Anything you want, write it.
    - Want her to turn around? "with her back to the camera ... She turns around to face the camera".
- **"One continuous shot, no cuts."** Keeps it from jumping to a new framing.
- **Voice:** "She speaks in the voice from <Audio 1>." plus "The only voice is her own quoted line."
    - No line in the shot? Leave the voice out. A voice with nothing to say turns into babble.

---

## Get the nodes and workflows

**Get my nodes [HERE](https://github.com/lonecatone23)**

**The four workflows sit right next to this guide.**

Please comment and let me know what you think

---

**Instagram: [https://www.instagram.com/synth.studio.models/](https://www.instagram.com/synth.studio.models/)**

**Ko-fi ☕: [https://ko-fi.com/lonecatone](https://ko-fi.com/lonecatone)**

**This represents many hours of work. If you enjoy it, please 👍like, 💬 comment, and feel free to ⚡tip**

![Lonecat](https://image.civitai.com/xG1nkqKTMzGDvpLrqFT7WA/db0cf7ef-543d-4374-8371-f73d2a774fc1/original=true/logo.jpeg)

*"True Nothing is. Permitted Everything is"*- Yoda Auditore, **Assassin's Wars**
