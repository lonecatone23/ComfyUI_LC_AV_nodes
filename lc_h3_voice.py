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

import re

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
# everything made from it. (line, tone guide). The other languages are in SCRIPT_LINES.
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
                  "bursting with excitement and laughter, a nervous gasp at 'Monday', slows down to calm {herself|himself}, then "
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
# The set scripts in the other languages. {her word|his word} follows the sex setting.
SCRIPT_LINES = {
    "Range": {
        "Spanish": "Vale, vale, lo pillo, de verdad, es lo más gracioso que he oído en toda la semana. Pero luego ella se fue sin más. Ni siquiera se despidió. ¿Y sabes qué? ¡Se acabó esperar a gente que nunca aparece!",
        "French": "D'accord, d'accord, j'ai compris, franchement, c'est le truc le plus drôle que j'ai entendu de la semaine. Mais après, elle est partie, comme ça. Elle n'a même pas dit au revoir. Et tu sais quoi ? J'en ai fini d'attendre des gens qui ne viennent jamais !",
        "German": "Okay, okay, ich hab's verstanden, das war ehrlich das Lustigste, was ich die ganze Woche gehört habe. Aber dann ist sie einfach gegangen. Sie hat sich nicht mal verabschiedet. Und weißt du was? Ich warte nicht mehr auf Leute, die nie auftauchen!",
        "Italian": "Ok, ok, ho capito, è davvero la cosa più divertente che ho sentito in tutta la settimana. Ma poi lei se n'è andata e basta. Non ha nemmeno detto ciao. E sai una cosa? Ho chiuso con la gente che non si presenta mai!",
        "Portuguese (Brazil)": "Tá bom, tá bom, entendi, sério, foi a coisa mais engraçada que eu ouvi a semana inteira. Mas aí ela simplesmente foi embora. Nem se despediu. E quer saber? Cansei de esperar por gente que nunca aparece!",
        "Russian": "Ладно, ладно, всё понятно, честное слово, это самое смешное, что я {слышала|слышал} за всю неделю. А потом она просто ушла. Даже не попрощалась. И знаешь что? Хватит с меня ждать людей, которые никогда не приходят!",
        "Japanese": "わかった、わかったって。正直、今週聞いた中で一番おもしろかったよ。でも、そのあと彼女は行ってしまった。さよならも言わずに。ねえ、わかる？来もしない人を待つのは、もうやめる！",
        "Korean": "알았어, 알았어, 솔직히 이번 주에 들은 것 중에 제일 웃겼어. 그런데 그러고 나서 그 애는 그냥 떠났어. 잘 있으라는 말도 없이. 그거 알아? 나타나지도 않는 사람들 기다리는 거, 이제 끝이야!",
        "Chinese (Mandarin)": "好了好了，我懂了，说真的，这是我这个星期听过最好笑的事。可是后来，她就这么走了，连一声再见都没说。你知道吗？我再也不要等那些永远不会出现的人了！",
        "Chinese (Taiwan)": "好了好了，我懂了，說真的，這是我這個禮拜聽到最好笑的事。可是後來，她就這樣走了，連一聲再見都沒說。你知道嗎？我再也不要等那些永遠不會出現的人了！",
        "Arabic": "حسنًا، حسنًا، فهمت، بصراحة هذا أطرف شيء سمعته طوال الأسبوع. لكنها بعد ذلك رحلت، هكذا ببساطة. لم تقل حتى وداعًا. وأتعرف ماذا؟ لن أنتظر بعد اليوم أناسًا لا يأتون أبدًا!",
        "Turkish": "Tamam, tamam, anladım, gerçekten bütün hafta duyduğum en komik şeydi. Ama sonra o öylece gitti. Hoşça kal bile demedi. Biliyor musun? Hiç gelmeyen insanları beklemekten bıktım artık!",
        "Persian": "باشه، باشه، فهمیدم، راستش این خنده‌دارترین چیزی بود که کل هفته شنیدم. ولی بعدش اون همین‌طوری رفت. حتی خداحافظی هم نکرد. می‌دونی چیه؟ دیگه منتظر آدم‌هایی که هیچ‌وقت نمیان نمی‌مونم!",
        "Hebrew": "טוב, טוב, הבנתי, בחיי, זה הדבר הכי מצחיק ששמעתי כל השבוע. אבל אז היא פשוט הלכה. היא אפילו לא אמרה שלום. ואתה יודע מה? נמאס לי לחכות לאנשים שאף פעם לא מגיעים!",
    },
    "Betrayal": {
        "Spanish": "Confiaba en ti. Todos y cada uno de los días, confiaba en ti. ¿Y ahora me dices que nada de eso era real? ¿Que ni siquiera yo soy real? ¡Di algo!",
        "French": "Je te faisais confiance. Chaque jour, je te faisais confiance. Et maintenant tu me dis que rien de tout ça n'était réel ? Que même moi, je ne suis pas {réelle|réel} ? Dis quelque chose !",
        "German": "Ich habe dir vertraut. Jeden einzelnen Tag habe ich dir vertraut. Und jetzt sagst du mir, dass nichts davon echt war? Dass nicht mal ich echt bin? Sag doch was!",
        "Italian": "Mi fidavo di te. Ogni singolo giorno, mi fidavo di te. E adesso mi dici che niente di tutto questo era vero? Che nemmeno io esisto davvero? Di' qualcosa!",
        "Portuguese (Brazil)": "Eu confiei em você. Todo santo dia, eu confiei em você. E agora você me diz que nada disso era real? Que nem eu sou real? Fala alguma coisa!",
        "Russian": "Я тебе {верила|верил}. Каждый божий день я тебе {верила|верил}. А теперь ты говоришь, что всё это было ненастоящим? Что даже я {ненастоящая|ненастоящий}? Скажи хоть что-нибудь!",
        "Japanese": "信じてたのに。毎日、毎日、信じてたのに。それなのに、全部うそだったって言うの？私は本物ですらないって？何か言ってよ！",
        "Korean": "널 믿었어. 하루도 빠짐없이 널 믿었다고. 그런데 이제 와서 그게 다 가짜였다고? 나조차 진짜가 아니라고? 무슨 말이라도 해 봐!",
        "Chinese (Mandarin)": "我那么相信你。每一天，我都相信你。现在你告诉我，这一切都是假的？连我也不是真的？你说话啊！",
        "Chinese (Taiwan)": "我那麼相信你。每一天，我都相信你。現在你告訴我，這一切都是假的？連我也不是真的？你說話啊！",
        "Arabic": "كنت أثق بك. كل يوم، كل يوم كنت أثق بك. والآن تقول لي إن شيئًا من ذلك لم يكن حقيقيًا؟ وإنني أنا نفسي لست {حقيقية|حقيقيًا}؟ قل شيئًا!",
        "Turkish": "Sana güvendim. Her gün, her Allah'ın günü sana güvendim. Şimdi bana bunların hiçbirinin gerçek olmadığını mı söylüyorsun? Benim bile gerçek olmadığımı mı? Bir şey söyle!",
        "Persian": "بهت اعتماد داشتم. هر روز، هر روزِ خدا بهت اعتماد داشتم. حالا داری می‌گی هیچ‌کدومش واقعی نبود؟ که حتی خودِ من هم واقعی نیستم؟ یه چیزی بگو!",
        "Hebrew": "סמכתי עליך. כל יום, כל יום סמכתי עליך. ועכשיו אתה אומר לי ששום דבר מזה לא היה אמיתי? שאפילו אני לא {אמיתית|אמיתי}? תגיד משהו!",
    },
    "Good news": {
        "Spanish": "Lo conseguí. ¡De verdad me han dado el trabajo! Perdona, no puedo parar de sonreír. Espera, ¿quieren que empiece el lunes? Vale. Respira. Puedo hacerlo. ¿Sinceramente? Nunca había sentido tanta felicidad.",
        "French": "Je l'ai eu. J'ai vraiment eu le poste ! Pardon, je n'arrive pas à m'arrêter de sourire. Attends, ils veulent que je commence lundi ? D'accord. Respire. Je peux le faire. Honnêtement ? Je n'ai jamais été aussi {heureuse|heureux}.",
        "German": "Ich hab ihn. Ich hab den Job wirklich bekommen! Entschuldige, ich kann nicht aufhören zu grinsen. Warte, ich soll schon am Montag anfangen? Okay. Durchatmen. Ich schaffe das. Ganz ehrlich? Ich war noch nie so glücklich.",
        "Italian": "Ce l'ho fatta. Ho davvero avuto il lavoro! Scusa, non riesco a smettere di sorridere. Aspetta, vogliono che cominci lunedì? Ok. Respira. Posso farcela. Sinceramente? Non ho mai provato tanta felicità.",
        "Portuguese (Brazil)": "Consegui. Eu consegui o emprego de verdade! Desculpa, não consigo parar de sorrir. Espera, querem que eu comece na segunda? Tá. Respira. Eu consigo. Sinceramente? Nunca senti tanta felicidade.",
        "Russian": "Получилось. Меня правда взяли на работу! Прости, не могу перестать улыбаться. Подожди, они хотят, чтобы я {вышла|вышел} уже в понедельник? Так. Дыши. Я справлюсь. Честно? Я никогда ещё не {была такой счастливой|был таким счастливым}.",
        "Japanese": "受かった。本当に仕事が決まった！ごめん、笑顔が止まらない。待って、月曜から来てほしいって？よし。深呼吸。大丈夫、できる。正直に言うとね、こんなに幸せなのは初めて。",
        "Korean": "됐어. 나 진짜 취직했어! 미안, 웃음이 안 멈춰. 잠깐, 월요일부터 나오라고? 좋아. 숨 쉬고. 할 수 있어. 솔직히 말하면, 이렇게 행복했던 적이 없어.",
        "Chinese (Mandarin)": "我拿到了。我真的拿到那份工作了！对不起，我笑得停不下来。等等，他们要我星期一就上班？好。深呼吸。我可以的。说实话？我从来没有这么开心过。",
        "Chinese (Taiwan)": "我拿到了。我真的拿到那份工作了！對不起，我笑到停不下來。等等，他們要我禮拜一就上班？好。深呼吸。我可以的。說實話？我從來沒有這麼開心過。",
        "Arabic": "حصلت عليها. حصلت على الوظيفة فعلًا! عذرًا، لا أستطيع التوقف عن الابتسام. لحظة، يريدونني أن أبدأ يوم الاثنين؟ حسنًا. نفس عميق. أستطيع أن أفعلها. بصراحة؟ لم أشعر بهذه السعادة من قبل.",
        "Turkish": "Oldu. İşi gerçekten aldım! Kusura bakma, gülümsemeden duramıyorum. Bir dakika, pazartesi başlamamı mı istiyorlar? Tamam. Nefes al. Yapabilirim. Dürüst olayım mı? Hiç bu kadar mutlu olmamıştım.",
        "Persian": "گرفتمش. واقعاً کار رو گرفتم! ببخشید، نمی‌تونم جلوی لبخندم رو بگیرم. صبر کن، می‌خوان از دوشنبه شروع کنم؟ باشه. نفس بکش. از پسش برمیام. راستش؟ هیچ‌وقت این‌قدر خوشحال نبودم.",
        "Hebrew": "קיבלתי. באמת קיבלתי את העבודה! סליחה, אני לא {מפסיקה|מפסיק} לחייך. רגע, הם רוצים שאתחיל ביום שני? טוב. לנשום. אני {יכולה|יכול} לעשות את זה. האמת? אף פעם לא הייתי {מאושרת|מאושר} כל כך.",
    },
    "Storyteller": {
        "Spanish": "Acercaos, esta historia es verdad. Era tarde y toda la casa dormía. Entonces lo oí. Un golpe en la puerta, tres veces, despacio. Abrí, y allí estaba mi hermano, de vuelta en casa después de seis largos años.",
        "French": "Approchez, cette histoire est vraie. Il était tard, et toute la maison dormait. Et là, je l'ai entendu. On frappait à la porte, trois coups, lentement. J'ai ouvert, et mon frère était là, de retour à la maison après six longues années.",
        "German": "Kommt näher, diese Geschichte ist wahr. Es war spät, und das ganze Haus schlief. Dann hörte ich es. Ein Klopfen an der Tür, dreimal, ganz langsam. Ich machte auf, und da stand mein Bruder, nach sechs langen Jahren wieder zu Hause.",
        "Italian": "Avvicinatevi, questa storia è vera. Era tardi, e tutta la casa dormiva. Poi l'ho sentito. Qualcuno bussava alla porta, tre colpi, lenti. Ho aperto, e c'era mio fratello, tornato a casa dopo sei lunghi anni.",
        "Portuguese (Brazil)": "Cheguem mais perto, essa história é verdadeira. Era tarde, e a casa inteira dormia. Aí eu ouvi. Uma batida na porta, três vezes, devagar. Eu abri, e lá estava meu irmão, de volta em casa depois de seis longos anos.",
        "Russian": "Садитесь поближе, эта история правдивая. Было поздно, весь дом спал. И тут я {услышала|услышал} стук в дверь. Три раза, медленно. Я {открыла|открыл}, а там стоял мой брат. Он вернулся домой после шести долгих лет.",
        "Japanese": "さあ、集まって。これは本当にあった話だよ。夜もふけて、家中が眠っていた。そのとき、聞こえたんだ。ドアをたたく音が、ゆっくり、三回。開けてみると、そこに兄が立っていた。長い六年を経て、やっと帰ってきたんだ。",
        "Korean": "가까이 와 봐, 이건 진짜 있었던 이야기야. 늦은 밤이었고, 온 집안이 잠들어 있었어. 그때 들렸어. 문 두드리는 소리가, 천천히, 세 번. 문을 열었더니, 거기 우리 {오빠가|형이} 서 있었어. 육 년이라는 긴 시간 끝에 집에 돌아온 거야.",
        "Chinese (Mandarin)": "都过来坐，这个故事是真的。那天很晚了，全家人都睡着了。然后，我听见了。有人敲门，慢慢地，敲了三下。我打开门，门口站着的是我哥哥。过了漫长的六年，他终于回家了。",
        "Chinese (Taiwan)": "都過來坐，這個故事是真的。那天很晚了，全家人都睡著了。然後，我聽到了。有人敲門，慢慢地，敲了三下。我打開門，門口站著的是我哥哥。過了漫長的六年，他終於回家了。",
        "Arabic": "اقتربوا، هذه القصة حقيقية. كان الوقت متأخرًا، وكان كل من في البيت نائمًا. ثم سمعت طرقًا على الباب، ثلاث مرات، ببطء. فتحت الباب، فإذا بأخي يقف هناك، وقد عاد إلى البيت بعد ست سنوات طويلة.",
        "Turkish": "Toplanın bakalım, bu hikâye gerçek. Geç olmuştu, bütün ev uyuyordu. Sonra onu duydum. Kapı çalındı, üç kez, yavaş yavaş. Kapıyı açtım, karşımda kardeşim duruyordu. Altı uzun yıldan sonra eve dönmüştü.",
        "Persian": "بیاین نزدیک‌تر، این داستان واقعیه. دیروقت بود و همهٔ خونه خواب بودن. بعد صداش رو شنیدم. یکی در زد، سه بار، آروم. در رو باز کردم و برادرم اونجا بود. بعد از شش سالِ طولانی برگشته بود خونه.",
        "Hebrew": "בואו, תתקרבו, הסיפור הזה אמיתי. היה מאוחר, וכל הבית ישן. ואז שמעתי את זה. דפיקה בדלת, שלוש פעמים, לאט. פתחתי, ושם עמד אחי, שחזר הביתה אחרי שש שנים ארוכות.",
    },
    "Scared": {
        "Spanish": "¿Has oído eso? No, escucha. Hay algo en la escalera. No abras la puerta. Por favor, hablo en serio. Oh. Dios mío, es solo el gato. Ahora mismo te odio muchísimo.",
        "French": "Tu as entendu ça ? Non, écoute. Il y a quelque chose dans l'escalier. N'ouvre pas la porte. S'il te plaît, je suis {sérieuse|sérieux}. Oh. Oh mon Dieu, c'est juste le chat. Je te déteste tellement, là.",
        "German": "Hast du das gehört? Nein, hör doch. Da ist etwas auf der Treppe. Mach die Tür nicht auf. Bitte, ich meine es ernst. Oh. Oh mein Gott, es ist nur die Katze. Ich hasse dich gerade so sehr.",
        "Italian": "Hai sentito? No, ascolta. C'è qualcosa sulle scale. Non aprire la porta. Ti prego, dico sul serio. Oh. Oddio, è solo il gatto. In questo momento ti odio tantissimo.",
        "Portuguese (Brazil)": "Você ouviu isso? Não, escuta. Tem alguma coisa na escada. Não abre a porta. Por favor, é sério. Ah. Meu Deus, é só o gato. Eu te odeio tanto agora.",
        "Russian": "Слышишь? Нет, послушай. На лестнице кто-то есть. Не открывай дверь. Пожалуйста, я серьёзно. Ой. Господи, это просто кот. Как же я тебя сейчас ненавижу.",
        "Japanese": "今の聞こえた？ううん、よく聞いて。階段に何かいる。ドアを開けないで。お願い、本気だから。あ。なんだ、ただの猫か。もう、ほんとに大嫌い。",
        "Korean": "방금 들었어? 아니, 잘 들어 봐. 계단에 뭔가 있어. 문 열지 마. 제발, 나 진심이야. 어. 세상에, 그냥 고양이잖아. 지금 너 진짜 미워.",
        "Chinese (Mandarin)": "你听见了吗？别说话，你听。楼梯上有东西。别开门。求你了，我是认真的。啊。我的天，原来只是猫。我现在真是恨死你了。",
        "Chinese (Taiwan)": "你有聽到嗎？別說話，你聽。樓梯上有東西。別開門。拜託，我是認真的。啊。我的天，原來只是貓。我現在真的恨死你了。",
        "Arabic": "هل سمعت ذلك؟ لا، اسمع. هناك شيء على الدرج. لا تفتح الباب. أرجوك، أنا {جادة|جاد}. آه. يا إلهي، إنها مجرد قطة. كم أكرهك الآن.",
        "Turkish": "Bunu duydun mu? Hayır, dinle. Merdivenlerde bir şey var. Kapıyı açma. Lütfen, ciddiyim. Ah. Aman Tanrım, sadece kediymiş. Şu an senden nefret ediyorum.",
        "Persian": "شنیدی؟ نه، گوش کن. یه چیزی روی پله‌هاست. در رو باز نکن. خواهش می‌کنم، جدی می‌گم. اوه. وای خدای من، فقط گربه‌ست. الان خیلی ازت متنفرم.",
        "Hebrew": "שמעת את זה? לא, תקשיב. יש משהו במדרגות. אל תפתח את הדלת. בבקשה, אני {רצינית|רציני}. אה. אלוהים, זה רק החתול. אני כל כך {שונאת|שונא} אותך עכשיו.",
    },
}
# English tone guides that quote an English word point at the moment instead in the other languages
SCRIPT_TONES = {
    "Range": "starts laughing and playful, drops into quiet sadness when telling that she left, voice catching, then "
             "builds into frustrated anger, almost shouting the last line",
    "Betrayal": "starts quiet and shaky, close to tears, then builds into hurt anger, voice cracking on the questions, "
                "shouting the last line",
    "Good news": "bursting with excitement and laughter, a nervous gasp at the starting day, slows down to calm "
                 "{herself|himself}, then ends soft and quietly emotional, close to happy tears",
}


def script_for(script, language, sex):
    """(line, tone) of a set script in this language, worded for a woman or a man. None for Custom."""
    base = SCRIPTS.get(script)
    if not base:
        return None
    line, tone = base
    if language != "English":
        line, tone = SCRIPT_LINES[script][language], SCRIPT_TONES.get(script, tone)
    pick = lambda t: re.sub(r"\{([^|{}]*)\|([^|{}]*)\}", r"\1" if sex == "Female" else r"\2", t)
    return pick(line), pick(tone)


SCRIPT_FRAMES = 313  # 13 s at 24 fps
SCRIPT_TIP = ("A set script for building a voice: a 13 s take that moves through feelings, so the saved voice has "
              "range. Picking one shows its line and tone in the boxes; editing either box switches back to Custom. "
              "Custom brings back your own line and tone. The line follows the language setting.")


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
            line, tone = script_for(script, language, sex)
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
        """The set scripts for the node's JS, by name, language and sex: picking one shows its line and tone in the boxes."""
        def texts(k, lang):
            return {sx: dict(zip(("line", "tone"), script_for(k, lang, sx))) for sx in SEXES}

        return web.json_response({"scripts": {k: {lang: texts(k, lang) for lang in LANGUAGES} for k, v in SCRIPTS.items() if v}})
except Exception:
    pass
