"""Yaqin's voice: every sentence it can say, made once with ElevenLabs, then only played.

    python -X utf8 build/yaqin_voice.py                # self-check, then the characters to pay for; sends nothing
    python -X utf8 build/yaqin_voice.py make call      # the missing clips of the scam call (or: numbers, or ids such as warn_bank to make them again)
    python -X utf8 build/yaqin_voice.py check          # Sirocco writes what it hears in each clip, as phone sound

Only the sentences below are sent: never a recording, never a caller's words. The key is read from the environment variable ELEVENLABS_API_KEY.
The clips stay in out/yaqin/clips/ (not in the repo); clips/index.html plays them next to their text.
"""
import json
import os
import sys
import urllib.error
import urllib.request
from html import escape
from pathlib import Path

from darija_numbers import group, number

CLIPS = Path(__file__).parent / "out" / "yaqin" / "clips"
VOICE = "kaxL7RQyhYxJW7liaRLq"  # chosen by the owner, 2026-12-29
MODEL = "eleven_v4"  # the owner compared it with eleven_multilingual_v2: far better
PAY = {"pay_1": (3500, "فالانترنيت، بالليل"), "pay_2": (2000, "من كيشي فمدينة خرى"), "pay_3": (5000, "تحويل لواحد جديد"),
       "pay_4": (200, "روشارج ديال التيليفون"), "pay_5": (4200, "أوطيل برا المغرب"), "pay_6": (850, "فواحد الحانوت")}
CALL = {
    "call_hello": "السلام، معاك يقين، المساعد الآلي ديال بنك تجربة. عمري ما نطلب منك شي كود ولا رقم الكارط.",
    **{k: f"كاينة واحد العملية ديال {number(n)} درهم، {where}." for k, (n, where) in PAY.items()},
    "call_yours": "واش هاد العملية ديالك؟",
    "call_who_told": "شكون قال ليك تخلص هاد الشي؟",
    "call_stopped": "صافي، وقفت العملية. إلا وقفت حتى الكارط، خاصك وحدة جديدة. نوقفها؟",
    "call_block": "نوقف الكارط؟",
    "call_through": "شكرا، العملية غادي تدوز. بسلامة.",
    "call_blocked": "الكارط راها موقوفة، والبنك غادي يعيط ليك. بسلامة.",
    "call_held": "العملية باقا موقوفة حتى يعيط ليك شي واحد من البنك. بسلامة.",
    "call_again": "سمح ليا، ما سمعتش مزيان. عاود عافاك.",
    "call_code": "عنداك! ما تعطي الكود لحتى واحد، حتى ليا أنا.",
    "call_prove": "عندك الحق. قطع، وعيط للرقم لي مكتوب فاللور ديال الكارط. العملية غادي تبقا موقوفة.",
    "warn_bank": "البنك عمرو ما يعيط ليك باش تصيفط الفلوس. العملية باقا موقوفة. قطع، وعيط للرقم لي فاللور ديال الكارط.",
    "warn_prize": "الجائزة ديال بصح ما كتخلصش عليها. العملية باقا موقوفة.",
    "warn_job": "الخدمة ديال بصح ما كتطلبش منك الفلوس. العملية باقا موقوفة.",
    "warn_family": "عيط ليه نتا، فالنمرة لي عندك من قبل، وتأكد بلي هو. العملية باقا موقوفة.",
    "warn_other": "إلا شي واحد قال ليك تخلص، تأكد منو قبل. العملية باقا موقوفة.",
    # the answers to what people ask (Pipeline/Yaqin Answers.md). The card is invented.
    "ask_card": "ما نقدرش نقول ليك الرقم كامل. الكارط كتسالي بسبعة و عشرين، تلاتة و تمانين. ولكن حتى النصاب يقدر يعرف هاد الأرقام. إلا شكيتي، قطع وعيط للبنك.",
    "ask_source": "هادي النمرة لي عطيتي للبنك.",
    "ask_name": "ما كنقولش المعلومات ديالك فالتيليفون، حيت ما نقدرش نتأكد شكون معايا.",
    "ask_busy": "ماشي مشكل. ملي تسالي، عيط للرقم لي فاللور ديال الكارط. العملية غادي تبقا موقوفة. بسلامة.",
    "ask_record": "لا، الصوت ديالك ما كيتسجلش.",
    "ask_details": "هادشي لي عندي. التفاصيل كاملين غادي تلقاهم فالتطبيق ديال البنك.",
    "ask_why_held": "حيت ما كتشبهش للعمليات لي كدير ديما. بغيت غير نتأكد منك.",
    "ask_money_left": "لا، هاد الفلوس ما مشاوش. العملية موقوفة.",
    "ask_hurry": "فهمتك، ولكن ما نقدرش ندوزها بالزربة. جاوبني غير على السؤال.",
    "ask_what_to_say": "ما نقدرش نقول ليك شنو تجاوب. قول ليا غير الحقيقة.",
    "ask_others": "أنا كنشوف غير هاد العملية. شوف الحساب ديالك، وإلا لقيتي شي حاجة ما عرفتيهاش، عيط للبنك.",
    "ask_balance": "ما كنقولش هادشي فالتيليفون. شوفو فالتطبيق ولا فالوكالة.",
    "ask_refund": "ما نقدرش نوعدك. عيط للبنك دابا، ودير شكاية مكتوبة فالوكالة ديالك.",
    "ask_in_hand": "باش يخلصو فالانترنيت، ما محتاجينش الكارط. كافي يكون عندهم الرقم ديالها.",
    "ask_stolen_how": "ما نقدرش نعرف من هنا. يقدر يكون شي ميساج مزور، ولا شي سيت، ولا شي كيشي.",
    "ask_who_did": "ما كنعرفش. البوليس هو لي يقدر يبحث فهادشي.",
    "ask_reuse": "لا. إلا توقفات الكارط، ما بقاتش تخدم، وخاصك وحدة جديدة.",
    "ask_new_card": "هادشي على حساب البنك. سول الوكالة ديالك.",
    "ask_police": "إيه، سير دير شكاية عند البوليس ولا الجندارم، وخلي عندك المحضر.",
    "ask_wants_code": "لا، عمري ما نطلب منك هادشي. جاوبني غير على السؤال.",
    "ask_safe": "لا! ما تحول حتى درهم. البنك عمرو ما يطلب منك هادشي.",
    "ask_link": "لا، ما تكليكي على حتى رابط. دخل نتا للتطبيق ديال البنك.",
    "ask_gave_code": "قطع دابا، وعيط للرقم لي فاللور ديال الكارط، وقول ليهم يوقفو الكارط. هاد العملية باقا موقوفة.",
    "ask_french": "سمح ليا، كنهضر غير بالدارجة.",
    "ask_hello": "لاباس، الله يبارك فيك. نرجعو للعملية.",
    "ask_other": "سمح ليا، كنعاون غير فهاد العملية.",
}
NUMBERS = {
    **{f"{i:02d}": group(f"{i:02d}").replace("ربعة و ", "ربعا و").replace(" و ربعين", " وربعين").replace("صفر ربعة", "صفر ربعا") + "." for i in range(100)},  # written the usual way, it said "رابعة" (fourth) in 04, 24, 34..., and Sirocco misheard 42 and 48
    "wla": "ولا", "hada_huwa": "واش هادا هو؟", "3awd": "عاود ليا الرقم عافاك.", "sjjelt": "صافي، سجلت الرقم.",
    "ma_sme3tch": "سمح ليا، ما سمعتش مزيان.", "ma_sme3t_walo": "ما سمعت والو.", "yallah": "يالله، قرا الرقم.",
    # the answers of the number challenge
    "num_who": "أنا يقين. كنسمع الأرقام بالدارجة، وكنتأكد منهم.",
    "num_robot": "إيه، أنا مساعد آلي.",
    "num_why": "هادي غير لعبة. كتقرا ليا الرقم، وأنا كنحاول نكتبو بلا غلط.",
    "num_bank": "لا، ماشي بنك. هادي غير تجربة.",
    "num_real": "لا، هاد الرقم مخترع. عمرك ما تعطيني شي رقم ديال بصح.",
    "num_what": "قرا ليا الرقم لي كيبان ليك، جوج بجوج.",
    "num_hello": "لاباس، الله يبارك فيك.",
    "num_thanks": "بلا جميل.",
    "num_stop": "واخا، نوقفو هنا. بسلامة.",
    "num_other": "سمح ليا، كنعرف غير هاد الرقم.",
}
LINES = {**CALL, **NUMBERS}


def speak(text: str) -> bytes:
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        sys.exit("No key: set ELEVENLABS_API_KEY first. Nothing was sent.")
    body = {"text": text, "model_id": MODEL, "seed": 1, "language_code": "ar"}
    ask = urllib.request.Request(f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE}?output_format=mp3_44100_128",
                                 json.dumps(body).encode(), {"xi-api-key": key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(ask, timeout=60) as r:
            sound = r.read()
    except urllib.error.HTTPError as e:
        sys.exit(f"ElevenLabs refused ({e.code}): {e.read(400).decode('utf-8', 'replace')}")
    assert len(sound) > 1000, "empty clip"
    return sound


def make(ids, again: bool = False, speak=speak) -> int:
    """Makes the clips that are missing (or all of them, with again). A clip is only replaced once the new one has arrived."""
    CLIPS.mkdir(parents=True, exist_ok=True)
    made = 0
    for i in ids:
        file = CLIPS / f"{i}.mp3"
        if again or not file.exists():
            file.write_bytes(speak(LINES[i]))
            made += 1
            print("made", file.name, flush=True)
    return made


def listen_page():
    rows = "".join(f'<tr><td>{f.stem}</td><td dir="rtl" lang="ar">{escape(LINES[f.stem])}</td><td><audio controls preload="none" src="{f.name}"></audio></td></tr>'
                   for f in sorted(CLIPS.glob("*.mp3"), key=lambda f: list(LINES).index(f.stem)))
    (CLIPS / "index.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Yaqin\'s voice</title><style>:root{color-scheme:light dark}body{font:16px system-ui;max-width:1000px;margin:32px auto;padding:0 20px}'
                                      f'td{{padding:10px;border-bottom:1px solid #8884}}[dir=rtl]{{font-size:20px}}</style><h1>Yaqin\'s voice</h1><p>AI voice, ElevenLabs.</p><table>{rows}</table></html>', encoding="utf-8")
    print("Listen:", CLIPS / "index.html")


def hear():
    """A number clip is good only if its digits come back right. The other clips: read the two lines and compare."""
    import sirocco_modal
    from number_fixer import fix
    from yaqin_voice_test import ffmpeg
    clips = [{"id": f.stem, "audio_key": "phone", "digits": False, "wav": ffmpeg(f.read_bytes(), "-ar", "8000", "-c:a", "pcm_mulaw")} for f in CLIPS.glob("*.mp3")]
    with sirocco_modal.app.run():
        got = [h for i in range(0, len(clips), 25) for h in sirocco_modal.Sirocco().run.remote(clips[i:i + 25])]
    for h in sorted(got, key=lambda h: list(LINES).index(h["id"])):
        if not h["id"].isdigit():
            print(f"{h['id']}\n   written: {LINES[h['id']]}\n   heard:   {h['text']}")
        elif fix(h["text"]) != h["id"]:
            print("WRONG", h["id"], "| heard:", h["text"])


def check():
    global CLIPS
    import re
    import tempfile
    from unittest.mock import patch
    assert len(CALL) == 48 and len(NUMBERS) == 117 and len(LINES) == 165
    assert not any(re.search(r"[0-9a-zA-Z]", t) for t in LINES.values())  # numbers in words, so they are said in Darija
    mine, sent = CLIPS, []
    with tempfile.TemporaryDirectory() as tmp:
        CLIPS = Path(tmp)
        fake = lambda text: sent.append(text) or b"new"
        assert make(["call_yours"], speak=fake) == 1 and make(["call_yours"], speak=fake) == 0 and len(sent) == 1  # never paid twice
        (CLIPS / "wla.mp3").write_bytes(b"old")

        def broken(*a):
            raise OSError
        try:
            make(["wla"], again=True, speak=broken)
        except OSError:
            pass
        assert (CLIPS / "wla.mp3").read_bytes() == b"old"  # an error keeps the old clip
        with patch.dict(os.environ, clear=True), patch("urllib.request.urlopen") as web:
            try:
                make(["call_hello"])
                raise AssertionError("it needs a key")
            except SystemExit:
                assert not web.called
    CLIPS = mine


if __name__ == "__main__":
    what = sys.argv[1:]
    if not what:
        check()
        size = lambda ids: sum(len(LINES[i]) for i in ids if not (CLIPS / f"{i}.mp3").exists())
        print(f"ok. Characters to pay for: scam call {size(CALL)}, numbers {size(NUMBERS)}")
    elif what == ["check"]:
        hear()
    elif what[0] == "make" and what[1:]:
        for name in what[1:]:
            make(*({"call": (CALL,), "numbers": (NUMBERS,)}.get(name) or ([name], True)))
        listen_page()
    else:
        sys.exit(__doc__)
