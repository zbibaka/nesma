"""Yaqin's voice: every sentence it can say, made once with ElevenLabs, then only played.

    python -X utf8 build/yaqin_voice.py                # self-check, then the characters to pay for; sends nothing
    python -X utf8 build/yaqin_voice.py try            # 3 sentences with 2 ElevenLabs models, to choose by ear
    python -X utf8 build/yaqin_voice.py make call      # the missing clips of the scam call (or: numbers, or ids such as warn_bank to make them again)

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
MODEL = "eleven_v4"  # their newest; "try" compares it with OTHER
OTHER = "eleven_multilingual_v2"
TRY = ("call_hello", "call_who_told", "warn_bank")
PAY = {"pay_1": (3500, "فالانترنيت، بالليل"), "pay_2": (2000, "من كيشي فمدينة خرى"), "pay_3": (5000, "تحويل لواحد جديد"),
       "pay_4": (200, "روشارج ديال التيليفون"), "pay_5": (4200, "أوطيل برا المغرب"), "pay_6": (850, "فواحد الحانوت")}
CALL = {
    "call_hello": "السلام، معاك يقين، المساعد الآلي ديال بنك تجربة. عمري ما نطلب منك شي كود ولا رقم الكارط.",
    **{k: f"كاينة واحد العملية ديال {number(n)} درهم، {where}." for k, (n, where) in PAY.items()},
    "call_yours": "واش هاد العملية ديالك؟",
    "call_who_told": "شكون قال ليك تخلص هاد الشي؟",
    "call_stopped": "صافي، وقفت العملية. نوقف حتى الكارط؟",
    "call_through": "شكرا، العملية غادي تدوز. بسلامة.",
    "call_blocked": "الكارط راها موقوفة، والبنك غادي يعيط ليك. بسلامة.",
    "call_held": "العملية باقا موقوفة حتى يعيط ليك شي واحد من البنك. بسلامة.",
    "call_again": "سمح ليا، ما سمعتش مزيان. عاود عافاك.",
    "call_code": "عنداك! ما تعطي الكود لحتى واحد، حتى ليا أنا.",
    "call_prove": "عندك الحق. قطع، وعيط للرقم لي مكتوب فاللور ديال الكارط. العملية غادي تبقا موقوفة.",
    "warn_bank": "حبس! البنك عمرو ما يعيط ليك باش تصيفط الفلوس. العملية باقا موقوفة. قطع، وعيط للرقم لي فاللور ديال الكارط.",
    "warn_prize": "حبس! الجائزة ديال بصح ما كتخلصش عليها. العملية باقا موقوفة.",
    "warn_job": "حبس! الخدمة ديال بصح ما كتطلبش منك الفلوس. العملية باقا موقوفة.",
    "warn_family": "عيط ليه نتا، فالنمرة لي عندك من قبل، وتأكد بلي هو. العملية باقا موقوفة.",
    "warn_other": "إلا شي واحد قال ليك تخلص، تأكد منو قبل. العملية باقا موقوفة.",
}
NUMBERS = {
    **{f"{i:02d}": group(f"{i:02d}") + "." for i in range(100)},
    "wla": "ولا", "hada_huwa": "واش هادا هو؟", "3awd": "عاود ليا الرقم عافاك.", "sjjelt": "صافي، سجلت الرقم.",
    "ma_sme3tch": "سمح ليا، ما سمعتش مزيان.", "ma_sme3t_walo": "ما سمعت والو.", "yallah": "يالله، قرا الرقم.",
}
LINES = {**CALL, **NUMBERS}


def speak(text: str, model: str) -> bytes:
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        sys.exit("No key: set ELEVENLABS_API_KEY first. Nothing was sent.")
    body = {"text": text, "model_id": model, "seed": 1, **({} if model == OTHER else {"language_code": "ar"})}
    ask = urllib.request.Request(f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE}?output_format=mp3_44100_128",
                                 json.dumps(body).encode(), {"xi-api-key": key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(ask, timeout=60) as r:
            sound = r.read()
    except urllib.error.HTTPError as e:
        sys.exit(f"ElevenLabs refused ({e.code}): {e.read(400).decode('utf-8', 'replace')}")
    assert len(sound) > 1000, "empty clip"
    return sound


def make(ids, model: str = MODEL, end: str = "", again: bool = False, speak=speak) -> int:
    """Makes the clips that are missing (or all of them, with again). A clip is only replaced once the new one has arrived."""
    CLIPS.mkdir(parents=True, exist_ok=True)
    made = 0
    for i in ids:
        file = CLIPS / f"{i}{end}.mp3"
        if again or not file.exists():
            file.write_bytes(speak(LINES[i], model))
            made += 1
            print("made", file.name, flush=True)
    return made


def listen_page():
    rows = "".join(f'<tr><td>{f.stem}</td><td dir="rtl" lang="ar">{escape(LINES[f.stem.split("@")[0]])}</td><td><audio controls preload="none" src="{f.name}"></audio></td></tr>'
                   for f in sorted(CLIPS.glob("*.mp3"), key=lambda f: ("@" not in f.stem, list(LINES).index(f.stem.split("@")[0]))))
    (CLIPS / "index.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Yaqin\'s voice</title><style>:root{color-scheme:light dark}body{font:16px system-ui;max-width:1000px;margin:32px auto;padding:0 20px}'
                                      f'td{{padding:10px;border-bottom:1px solid #8884}}[dir=rtl]{{font-size:20px}}</style><h1>Yaqin\'s voice</h1><p>AI voice, ElevenLabs.</p><table>{rows}</table></html>', encoding="utf-8")
    print("Listen:", CLIPS / "index.html")


def check():
    global CLIPS
    import re
    import tempfile
    from unittest.mock import patch
    assert len(CALL) == 21 and len(NUMBERS) == 107 and len(LINES) == 128 and set(TRY) <= set(LINES)
    assert not any(re.search(r"[0-9a-zA-Z]", t) for t in LINES.values())  # numbers in words, so they are said in Darija
    mine, sent = CLIPS, []
    with tempfile.TemporaryDirectory() as tmp:
        CLIPS = Path(tmp)
        fake = lambda text, model: sent.append(text) or b"new"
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
        print(f"ok. Characters to pay for: scam call {size(CALL)}, numbers {size(NUMBERS)}, the trial {sum(len(LINES[i]) for i in TRY) * 2}")
    elif what == ["try"]:
        make(TRY, MODEL, "@v4")
        make(TRY, OTHER, "@v2")
        listen_page()
    elif what[0] == "make" and what[1:]:
        for name in what[1:]:
            make(*({"call": (CALL,), "numbers": (NUMBERS,)}.get(name) or ([name], MODEL, "", True)))
        listen_page()
    else:
        sys.exit(__doc__)
