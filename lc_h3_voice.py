"""
LC H3 Voice Design
------------------
Writes a MiniMax H3 prompt that designs a voice: who is speaking (sex, age, language, accent, texture), the line, and how
it is delivered (the tone guide). H3 renders the scene, the picture is thrown away and the sound is the voice.
Benched 12-05: 15 languages with native accents, ages 10 to 80, emotions from the tone guide alone.

With a voice clip wired in, the prompt tells H3 to use it as the vocal timbre: the same person speaks the new line, in
another language or accent. Age and pitch barely move from the clip; use LC Voice Shaper for those.
"""

from __future__ import annotations

# language: (tag inside <d>[...]), whisper code, where a native speaker is from)
LANGUAGES = {
    "English": ("English", "en", "from the United States"),
    "Spanish": ("Spanish", "es", "from Madrid"),
    "French": ("French", "fr", "from Paris"),
    "German": ("German", "de", "from Berlin"),
    "Italian": ("Italian", "it", "from Rome"),
    "Portuguese (Brazil)": ("Portuguese", "pt", "from São Paulo, Brazil"),
    "Russian": ("Russian", "ru", "from Moscow"),
    "Japanese": ("Japanese", "ja", "from Tokyo"),
    "Korean": ("Korean", "ko", "from Seoul"),
    "Chinese (Mandarin)": ("Chinese", "zh", "from Beijing, speaking Mandarin"),
    "Chinese (Taiwan)": ("Chinese", "zh", "from Taipei, speaking Taiwanese Mandarin"),
    "Arabic": ("Arabic", "ar", "from Beirut"),
    "Turkish": ("Turkish", "tr", "from Istanbul"),
    "Persian": ("Persian", "fa", "from Tehran"),
    "Hebrew": ("Hebrew", "he", "from Tel Aviv"),
}
# accent: the language it is native to (None = a foreign accent in every language)
ACCENTS = {
    "native": None,
    "American": "English", "British": "English", "Irish": "English", "Scottish": "English", "Australian": "English",
    "Indian": "English", "Southern US": "English",
    "Spanish": "Spanish", "Mexican": "Spanish", "French": "French", "German": "German", "Italian": "Italian",
    "Brazilian": "Portuguese (Brazil)", "Russian": "Russian", "Japanese": "Japanese", "Korean": "Korean",
    "Chinese": "Chinese (Mandarin)", "Arabic": "Arabic", "Midwestern": "English", "New York": "English",
}
SEXES = ["Female", "Male"]
AGES = ["10", "15", "20", "25", "30", "40", "50", "60", "70", "80"]
TEXTURES = ["natural", "warm", "bright", "soft", "breathy", "deep", "husky", "raspy", "gravelly", "nasal", "smooth"]

SOUND = "quiet indoor room tone. The only voice is <Subject 1>."
CLIP_RETAIN = ("\n\nretention_analysis:\n<Audio 1>: reference - its vocal timbre guides the vocal delivery of <Subject 1> "
               "without copying the original signal.")


# Set scripts for building a voice: one 10-15 s take that moves through feelings, so the saved voice carries range into
# everything made from it. (line, tone guide). English only for now.
SCRIPTS = {
    "Custom": None,
    "Range": ("Okay, okay, I get it, that was honestly the funniest thing I have seen all week. But then she just left. "
              "She didn't even say goodbye. And you know what? I am done waiting for people who never show up!",
              "starts laughing and playful, drops into quiet sadness on 'she just left', voice catching, then builds "
              "into frustrated anger, almost shouting the last line"),
    "Betrayal": ("I trusted you. Every single day, I trusted you. And now you're telling me none of it was real? That I'm "
                 "not even real? Say something!",
                 "starts quiet and shaky, close to tears, then builds into hurt anger, voice cracking on *real*, "
                 "shouting the last line"),
    "Good news": ("I got it. I actually got the job! Sorry, I can't stop smiling. Wait, they want me to start on Monday? "
                  "Okay. Breathe. I can do this. Honestly? I have never been this happy.",
                  "bursting with excitement and laughter, a nervous gasp at 'Monday', slows down to calm herself, then "
                  "ends soft and quietly emotional, close to happy tears"),
    "Storyteller": ("Gather around, this one is true. It was late, and the whole house was asleep. Then I heard it. A "
                    "knock at the door, three times, slow. I opened it, and there was my brother, home after six long "
                    "years.",
                    "warm storyteller voice, drops to a hushed whisper for the night, tense and breathless at the "
                    "knock, then breaks into joyful, tearful relief at the end"),
    "Scared": ("Did you hear that? No, listen. Something is on the stairs. Don't open the door. Please, I am serious. "
               "Oh. Oh my God, it's just the cat. I hate you so much right now.",
               "a tense, quiet whisper, rising into panic and begging, then sudden relieved laughter and playful "
               "annoyance at the end"),
}
SCRIPT_FRAMES = 313  # 13 s at 24 fps
SCRIPT_TIP = ("A set script for building a voice: a 13 s take that moves through feelings, so the saved voice has "
              "range. Picking one shows its line and tone in the boxes; editing either box switches back to Custom. "
              "Custom brings back your own line and tone. English only for now.")


def take_frames(line, script):
    """Frames for the take: set scripts 13 s; a custom line about 2.6 words a second plus a breath, 5 to 15 s."""
    if script != "Custom":
        return SCRIPT_FRAMES
    words = len(line.split())
    cjk = sum(1 for ch in line if ord(ch) > 0x2E80)
    secs = (cjk / 6.0 if cjk > words else words / 2.6) + 1.5
    return int(round(min(15.0, max(5.0, secs)) * 24)) + 1


def _an(word):
    return "an" if word[:1].upper() in "AEIOU8" or word.startswith("11") or word.startswith("18") else "a"


def describe(sex, age, language, accent, texture, details=""):
    a = int(age)
    noun = ("girl" if sex == "Female" else "boy") if a < 18 else ("woman" if sex == "Female" else "man")
    who = f"{_an(str(a))} {a}-year-old {noun}"
    lang = LANGUAGES[language][0]
    home = ACCENTS.get(accent)
    if accent == "native":
        who += f", a native {lang} speaker {LANGUAGES[language][2]}"
    elif home == language:
        who += f" with {_an(accent)} {accent} accent"
    else:
        who += f" who speaks {lang} with a noticeable {accent} accent"
    if texture != "natural":
        who += f", with a {texture} voice"
    if details.strip():
        who += ", " + details.strip().rstrip(".")
    return who


def build_prompt(who, language, line, tone, clip):
    tag = LANGUAGES[language][0]
    says = "says using <Audio 1> as their vocal timbre reference:" if clip else "says:"
    return ("subject_definitions:\n<Subject 1> is a character: " + who + ".\n\nsummary:\n"
            + ("[audio reference] " if clip else "") + "A scene featuring <Subject 1> with high quality cinematic dialogue."
            + (CLIP_RETAIN if clip else "")
            + "\n\ndetailed_description:\n[Shot 1] a shot establishing <Subject 1> who is standing in a quiet living room, "
            f"talking to someone off camera. <Subject 1> {says} <d>[{tag}] {line.strip()}</d>"
            + (f" spoken with the exact tone and line delivery: {tone.strip().rstrip('.')}" if tone.strip() else "")
            + f".\n\noverall_soundscape:\n{SOUND}\n\nnon_diegetic_music:\nN/A")


class LCH3VoiceDesign:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "voice_name": ("STRING", {"default": "Alita", "tooltip": "The speaker name. Wire it to LC Save Audio's "
                                          "voice_name to keep the voice in models/voices for LC Load Voice."}),
                "sex": (SEXES, {"default": "Female"}),
                "age": (AGES, {"default": "20", "tooltip": "Age comes through in the texture of the voice, not only "
                               "the pitch. 10 to 80 all benched true to age."}),
                "language": (list(LANGUAGES), {"default": "English", "tooltip": "Write the line in this language. "
                             "All 15 benched with native accents."}),
                "accent": (list(ACCENTS), {"default": "native", "tooltip": "native = the language's own accent. Any "
                           "other accent on a different language gives a speaker with that accent (an American "
                           "speaking Japanese)."}),
                "texture": (TEXTURES, {"default": "natural", "tooltip": "The sound of the voice itself."}),
                "line": ("STRING", {"multiline": True, "default": "Why didn't you tell me we were AI?",
                                    "tooltip": "What they say, written in the chosen language. About 5 s of speech "
                                               "fits a 124-frame take; long lines need more frames."}),
                "tone": ("STRING", {"multiline": True, "default": "calm and conversational, a simple honest question",
                                    "tooltip": "How the line is delivered. Always in English, whatever the language. "
                                               "This is where the emotion lives: 'starts quiet and shaky, then "
                                               "shouts the last word'."}),
            },
            "optional": {
                "details": ("STRING", {"default": "", "tooltip": "Anything else about the person: 'a tired night-shift "
                                       "nurse', 'a cheerful radio host'."}),
                "voice_clip": ("AUDIO", {"tooltip": "A voice to keep (a saved voice from LC Load Audio). The same "
                                         "person speaks the new line. Wire the same clip into MiniMax H3 Reference "
                                         "to Video's ref_audio_0. Language, accent and delivery follow the settings; "
                                         "age and pitch stay with the clip (LC Voice Shaper moves those)."}),
                "script": (list(SCRIPTS), {"default": "Custom", "tooltip": SCRIPT_TIP}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "INT")
    RETURN_NAMES = ("prompt", "language_code", "voice_name", "speaker", "length")
    OUTPUT_TOOLTIPS = ("The H3 prompt.", "Two-letter code for LC Transcribe's check.", "The speaker name.",
                       "Who H3 was asked for, in plain words.",
                       "Frames for the take (24 fps): 313 (13 s) for a set script, 5 to 15 s from a custom line. "
                       "Wire it to the render node's length.")
    FUNCTION = "build"
    CATEGORY = "LC AV/voice"
    DESCRIPTION = ("Designs a voice with MiniMax H3: sex, age, language, accent, texture and the tone of the line. The "
                   "picture is thrown away; the sound is the voice. Optional voice clip keeps the same person in "
                   "another language or accent.")

    def build(self, voice_name, sex, age, language, accent, texture, line, tone, details="", voice_clip=None,
              script="Custom"):
        if SCRIPTS.get(script):
            if language != "English":
                raise ValueError(f"LC H3 Voice Design: the set scripts are English only for now. Pick Custom and "
                                 f"write the line in {language}.")
            line, tone = SCRIPTS[script]
        if not line.strip():
            raise ValueError("LC H3 Voice Design: the line is empty.")
        who = describe(sex, age, language, accent, texture, details)
        clip = voice_clip is not None
        return (build_prompt(who, language, line, tone, clip), LANGUAGES[language][1], voice_name.strip(), who,
                take_frames(line, script))


NODE_CLASS_MAPPINGS = {"LCH3VoiceDesign": LCH3VoiceDesign}
NODE_DISPLAY_NAME_MAPPINGS = {"LCH3VoiceDesign": "LC H3 Voice Design 🎙️ (BETA)"}


try:
    from aiohttp import web
    from server import PromptServer

    @PromptServer.instance.routes.get("/lc_av/h3_voice_scripts")
    async def _lc_h3_voice_scripts(request):
        """The set scripts for the node's JS: picking one shows its line and tone in the boxes."""
        return web.json_response({"scripts": {k: {"line": v[0], "tone": v[1]} for k, v in SCRIPTS.items() if v}})
except Exception:
    pass
