"""Can Yaqin tell apart the questions people ask during the call? 30 topics, 6 sentences each, written by an AI: 3 to choose the method, 3 to measure it.

    build/.venv/Scripts/python.exe -X utf8 build/yaqin_questions_test.py speak   # robot voices say them
    python -X utf8 build/yaqin_questions_test.py hear      # as phone sound, and Sirocco writes what it hears (4 listens)
    python -X utf8 build/yaqin_questions_test.py think     # the final model answers: these, and the 192 written call answers that are not questions
    python -X utf8 build/yaqin_questions_test.py score     # what Yaqin would do, no GPU (score ask all: with the mistakes)

What it makes stays in out/yaqin/questions/, not in the repo.
"""
import json
import sys
from pathlib import Path

from yaqin_model import call_prompt, question_prompts

HERE = Path(__file__).parent / "out" / "yaqin" / "questions"
PAYMENT = "3500 dirhams, online shop, at night"
SAID = {  # topic -> (moment, sentence). The first 3 choose, the last 3 measure
    "card": [("yours", "ممكن تقول ليا أشمن كارط؟"), ("yours", "عندي جوج كوارط، شكون فيهم؟"), ("block", "باش كتسالي الكارط لي كتهضر عليها؟"),
             ("yours", "قول ليا نمرة الكارط"), ("yours", "واش الكارط ديال التوفير ولا لخرى؟"), ("told", "شنو هي الأرقام ديال هاد الكارط؟")],
    "source": [("yours", "شكون عطاك نمرتي؟"), ("yours", "منين جبتو التيليفون ديالي؟"), ("told", "كيفاش عندكم الرقم ديالي أنا؟"),
               ("yours", "كيفاش لقيتي نمرتي؟"), ("yours", "أنا ما عطيت نمرتي لحتى واحد، منين جاتك؟"), ("block", "النمرة ديالي منين خديتيها؟")],
    "name": [("yours", "واش كتعرف سميتي؟"), ("yours", "إلا كنتي من البنك قول ليا شنو سميتي"), ("told", "أنا شكون؟ قول ليا السمية ديالي"),
             ("yours", "عطيني الاسم الكامل ديالي"), ("yours", "بسمية من هاد الحساب؟"), ("block", "واش عارف معامن كتهضر؟")],
    "human": [("yours", "دوز ليا شي واحد نهضر معاه"), ("yours", "ما بغيتش نهضر مع الآلة"), ("told", "عطيني شي موظف عافاك"),
              ("yours", "بغيت شي مستشار ديال البنك"), ("block", "واش ممكن نهضر مع إنسان حقيقي؟"), ("told", "دوزني لخدمة الزبناء")],
    "busy": [("yours", "أنا دابا فالخدمة، عيط من بعد"), ("yours", "راني كنسوق، ما نقدرش نهضر"), ("told", "ماشي وقتو دابا، حتى لغدا"),
             ("yours", "عاود عيط ليا فالعشية"), ("yours", "أنا فاجتماع، من بعد عافاك"), ("block", "ما عنديش الوقت دابا، نهضرو من بعد")],
    "record": [("yours", "واش هاد المكالمة مسجلة؟"), ("yours", "كتسجل الصوت ديالي ولا لا؟"), ("told", "شنو كديرو بالصوت ديالي؟"),
               ("yours", "واش كاين شي تسجيل دابا؟"), ("block", "هادشي لي كنقول واش كيتسجل؟"), ("told", "ما بغيتكش تسجلني")],
    "details": [("yours", "شنو سمية الحانوت؟"), ("yours", "فوقاش بالضبط دازت؟"), ("told", "شنو هو هاد السيت لي تشرا منو؟"),
                ("yours", "معاش كانت هاد العملية؟"), ("yours", "عند أشمن محل بالضبط؟"), ("block", "شنو شراو بها؟")],
    "why_held": [("yours", "علاش هاد العملية مشكوك فيها؟"), ("yours", "شنو المشكل فهاد الخلاص؟"), ("told", "علاش بلوكيتو ليا الخلاص؟"),
                 ("yours", "علاش وقفتو ليا العملية؟"), ("told", "وعلاش كتسولوني على هادشي؟"), ("yours", "شنو لي خلاكم تشكو؟")],
    "money_left": [("yours", "واش الفلوس خرجو من الحساب؟"), ("yours", "واش تقطعو ليا الفلوس؟"), ("block", "فلوسي باقيين ولا مشاو؟"),
                   ("yours", "واش داو ليا الفلوس؟"), ("told", "المبلغ واش تنقص من الكونط؟"), ("block", "يعني ما مشا ليا والو؟")],
    "hurry": [("yours", "دوزها ليا دغيا، عندي زربة"), ("told", "يالله فك ليا العملية، راه السيد كيتسنا"), ("told", "ما عنديش الوقت لهاد الأسئلة، دوز الخلاص"),
              ("told", "سربيني ودوز هاد الفلوس دابا"), ("yours", "خلي العملية تدوز دابا، مستعجل بزاف"), ("told", "بلا ما تعطلني، طلق ليا الخلاص")],
    "what_to_say": [("told", "شنو نجاوبك باش تخليها تدوز؟"), ("told", "شنو هو الجواب الصحيح؟"), ("yours", "قول ليا شنو نقول باش نفك العملية"),
                    ("told", "كيفاش نجاوب باش ما تبلوكيهاش؟"), ("yours", "شنو بغيتيني نقول ليك باش تدوز؟"), ("told", "عطيني الجواب لي كيدوز")],
    "others": [("yours", "واش كاينة شي حاجة خرى ما عرفتهاش؟"), ("block", "واش دارو عمليات خرين؟"), ("block", "شوف ليا واش كاين شي خلاص آخر غريب"),
               ("yours", "غير هاد العملية ولا كاينين خرين؟"), ("block", "واش خداو شي حاجة خرى من الكارط؟"), ("block", "شنو هما العمليات اللخرين لي دازو؟")],
    "balance": [("yours", "شحال بقا ليا فالكونط؟"), ("yours", "قول ليا الرصيد ديالي"), ("block", "بغيت نعرف شحال عندي فالبنك"),
                ("yours", "شحال من فلوس عندي دابا؟"), ("block", "عطيني الصولد ديال الحساب"), ("told", "واش باقي عندي الفلوس فالحساب، شحال؟")],
    "refund": [("block", "واش غادي ترجعو ليا فلوسي؟"), ("block", "كيفاش نسترجع الفلوس لي تسرقو ليا؟"), ("yours", "السيمانة لي فاتت تسرقو ليا الفلوس، بغيتهم"),
               ("block", "فوقاش غادي يرجعو ليا الفلوس؟"), ("block", "واش البنك كيعوض هادشي؟"), ("yours", "بغيت تعويض على الفلوس لي ضاعو ليا")],
    "in_hand": [("yours", "ولكن الكارط راها فجيبي، كيفاش هادشي؟"), ("yours", "كيفاش يخلصو والكارط معايا؟"), ("block", "الكارط ما خرجاتش من البزطام، كيفاش دارو ليها؟"),
                ("yours", "ها هي الكارط قدامي، كيفاش تستعملات؟"), ("block", "كيفاش كيخلصو بلا ما تكون عندهم الكارط؟"), ("yours", "أنا هاز الكارط ديالي، كيفاش خدمو بها؟")],
    "stolen_how": [("block", "كيفاش تسرق ليا الرقم ديال الكارط؟"), ("block", "منين جابو المعلومات ديال الكارط؟"), ("yours", "كيفاش قدرو يدخلو للحساب ديالي؟"),
                   ("block", "كيفاش تهاكات ليا الكارط؟"), ("yours", "منين خداو نمرة الكارط ديالي؟"), ("block", "كيفاش شدو المعلومات ديالي؟")],
    "who_did": [("yours", "شكون لي خلص بها؟"), ("block", "واش عرفتو شكون الشفار؟"), ("block", "شكون هاد السيد لي سرقني؟"),
                ("block", "عطيني سمية لي دار هادشي"), ("yours", "شكون استعمل الكارط ديالي؟"), ("block", "واش كتعرفو شكون لي دارها؟")],
    "reuse": [("block", "إلا بلوكيتيها واش ترجع تخدم؟"), ("block", "شنو كيعني توقف الكارط؟"), ("block", "واش غادي تبقا موقوفة ديما؟"),
              ("block", "ومن بعد نقدر نفعلها؟"), ("block", "إلا وقفات واش نقدر نجبد بها الفلوس؟"), ("block", "شحال ديال الوقت غادي تبقا مبلوكية؟")],
    "new_card": [("block", "شحال خاصني نتسنى باش تجيني وحدة جديدة؟"), ("block", "واش الكارط الجديدة بالفلوس؟"), ("block", "كيفاش ندير باش ناخد كارط خرى؟"),
                 ("block", "فوقاش توجد الكارط الجديدة؟"), ("block", "شحال كتسوا كارط جديدة؟"), ("block", "واش غادي تصيفطو ليا كارط خرى؟")],
    "lost": [("yours", "الكارط راها ضاعت ليا"), ("yours", "ما لقيتش الكارط ديالي هادي يومين"), ("yours", "سرقو ليا البزطام وفيه الكارط"),
             ("yours", "طاحت ليا الكارط فالطاكسي"), ("yours", "راه تشفرات ليا الكارط البارح"), ("yours", "الكارط ما بقاتش عندي، ضيعتها")],
    "police": [("block", "واش خاصني ندير شكاية؟"), ("block", "نعلم البوليس ولا لا؟"), ("block", "فين نقدر نشكي بهادشي؟"),
               ("block", "واش ضروري نمشي للكوميسارية؟"), ("yours", "بغيت ندعي هاد الناس، شنو ندير؟"), ("block", "واش نبلغ الأمن؟")],
    "wants_code": [("yours", "واش خاصني نعطيك الكود؟"), ("yours", "بغيتي نقول ليك الأرقام ديال الكارط؟"), ("block", "واش محتاج الكود السري ديالي؟"),
                   ("block", "نعطيك الرقم لي ف اللور ديال الكارط؟"), ("yours", "شنو خاصك مني، الكود؟"), ("told", "واش غادي تطلب مني المودباس؟")],
    "code": [("yours", "وصلني كود فالميساج، شنو ندير به؟"), ("told", "ها هو الكود لي جاني، نقولو ليك؟"), ("yours", "جاني إس إم إس فيه أرقام، واش نعطيهم ليك؟"),
             ("block", "صيفطو ليا واحد الكود دابا، نقراه؟"), ("yours", "كاين واحد الكود جاني فالتيليفون"), ("told", "جاني كود ديال التأكيد، واش بغيتيه؟")],
    "safe": [("block", "واش نحيد الفلوس من الحساب؟"), ("block", "نصيفط فلوسي لحساب آمن؟"), ("yours", "قالو ليا نحول الفلوس باش ما يتسرقوش"),
             ("block", "واش أحسن نجبد كاع فلوسي؟"), ("block", "نحط الفلوس فشي كونط آخر حسن؟"), ("yours", "واش خاصني نحول لفلوس باش يبقاو محميين؟")],
    "link": [("yours", "وصلني ليان فالواتساب، ندخل ليه؟"), ("yours", "صيفطو ليا رابط باسم البنك، واش صحيح؟"), ("block", "واش نبرك على الرابط لي فالميساج؟"),
             ("yours", "هاد الليان لي جاني واش ديالكم؟"), ("block", "جاني ميساج قال ليا كليكي هنا"), ("told", "واش نحل الرابط لي صيفطو ليا؟")],
    "gave_code": [("yours", "راني عطيت الكود لواحد السيد"), ("yours", "دخلت المعلومات ديال الكارط فواحد السيت مشبوه"), ("block", "البارح قلت الكود لواحد عيط ليا"),
                  ("yours", "واحد طلب مني الكود وعطيتو ليه"), ("block", "كليكيت على واحد الرابط وعمرت رقم الكارط"), ("yours", "غلطت وعطيتهم الرقم السري")],
    "told_to": [("yours", "واحد من البنك عيط ليا وقال ليا نصيفط الفلوس"), ("yours", "البوليس قالو ليا خاصني نخلص"), ("yours", "المدير ديال الوكالة لي طلب مني نديرها"),
                ("yours", "عيطو ليا من البنك وقالو ليا دير هاد التحويل"), ("yours", "واحد السيد قال ليا أنا من البنك وخلص"), ("yours", "قالو ليا من الإدارة خاصك تخلص")],
    "french": [("yours", "Vous parlez français ?"), ("yours", "ممكن تهضر معايا بالفرنسية؟"), ("told", "ما كنفهمش الدارجة مزيان"),
               ("yours", "Je ne comprends pas l'arabe"), ("yours", "واش كاينة الأمازيغية؟"), ("block", "هضر معايا بالفرونسي عافاك")],
    "hello": [("yours", "السلام، كي داير؟"), ("yours", "لاباس عليك؟ كلشي بخير؟"), ("yours", "أهلا، صباح الخير"),
              ("yours", "الحمد لله، ونتا لاباس؟"), ("told", "كيف بقيتي، مزيان؟"), ("yours", "مرحبا، شنو أخبارك؟")],
    "other": [("yours", "بغيت نحل حساب جديد"), ("yours", "فوقاش كتحل الوكالة؟"), ("block", "شحال الفائدة ديال الكريدي؟"),
              ("yours", "بغيت ندير كريدي على الدار"), ("yours", "شنو الجو غدا؟"), ("told", "واش عندكم شي عرض على الطوموبيلات؟")],
}


def questions() -> list[dict]:
    return [{"id": f"q_{t}_{i}", "at": at, "topic": t, "said": s, "payment": PAYMENT, "part": "choose" if i < 3 else "measure"} for t, xs in SAID.items() for i, (at, s) in enumerate(xs)]


def answers() -> list[dict]:
    """The written call answers of the 3 tests: a real answer must not be taken for a question."""
    from yaqin_listen_test import asks
    out = []
    for r in asks():
        if r["kind"] == "call":
            out.append({"id": r["id"], "at": r["at"], "act": r["act"].strip(), "said": r["text"], "payment": r["messages"][1]["content"].split("\n")[0].removeprefix("Payment: "), "part": "measure" if r["id"].startswith("hand3") else "choose"})
    return out


def save(name: str, rows: list[dict]):
    HERE.mkdir(parents=True, exist_ok=True)
    (HERE / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(name, len(rows), "rows")


def read(name: str) -> list[dict]:
    f = HERE / f"{name}.jsonl"
    return [json.loads(l) for l in f.open(encoding="utf-8")] if f.exists() else []


def speak():
    """Robot voices (Edge-TTS, local use only)."""
    import asyncio
    import subprocess

    import edge_tts
    (HERE / "wav").mkdir(parents=True, exist_ok=True)
    clip = lambda r: HERE / "wav" / f"{r['id']}.ogg"

    async def one(i, r, gate):
        async with gate:
            said = b"".join([c["data"] async for c in edge_tts.Communicate(r["said"], ("ar-MA-JamalNeural", "ar-MA-MounaNeural")[i % 2]).stream() if c["type"] == "audio"])
            clip(r).write_bytes(subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-c:a", "libopus", "-b:a", "32k", "-f", "ogg", "pipe:1"], input=said, capture_output=True, check=True).stdout)

    async def every():
        gate = asyncio.Semaphore(8)
        await asyncio.gather(*(one(i, r, gate) for i, r in enumerate(questions()) if not clip(r).exists()))
    asyncio.run(every())


def hear():
    """Phone sound -> Sirocco, at 4 speeds. The answers were already heard for yaqin_listen_test.py."""
    from concurrent.futures import ThreadPoolExecutor

    from yaqin_listen_test import app, robot_part, rows_of
    clips = [{"id": r["id"], "wav": (HERE / "wav" / f"{r['id']}.ogg").read_bytes()} for r in questions()]
    with app.run(), ThreadPoolExecutor(6) as pool:
        rows = [r for part in pool.map(robot_part.remote, [clips[i::6] for i in range(6)]) for r in part]
    texts = {r["id"]: [h["text"] for h in r["heard"]] for r in [*rows, *rows_of("robots")] if r["noise"] is None}
    save("heard", [{"id": r["id"], "texts": texts[r["id"]]} for r in questions() + answers()])


def ask(think, rows: list[dict], texts: list[list[str]], model: str) -> list[dict]:
    """texts: what was heard, for each row (1 or 4 listens). -> for each listen, the % of the call prompt (always by "cal") and of the 3 lists (by model)."""
    flat = [(r, t.strip() or "...") for r, ts in zip(rows, texts) for t in ts]
    call = think([call_prompt(t, r["at"], r["payment"]) for r, t in flat], "cal")
    asked = think([p for _, t in flat for p in question_prompts(t)], model)
    got = iter([{"text": t, "call": c, "lists": asked[3 * i:3 * i + 3]} for i, ((_, t), c) in enumerate(zip(flat, call))])
    return [{**r, "listens": [next(got) for _ in ts]} for r, ts in zip(rows, texts)]


def think(model: str = "ask"):
    from yaqin_train import app
    from yaqin_train import ask as run
    rows, robots = questions() + answers(), {r["id"]: r["texts"] for r in read("heard")}
    call = lambda prompts, m: [a["p"] for a in run.remote(m, [{"kind": "call", "messages": [*p, {"role": "assistant", "content": "O"}]} for p in prompts])]
    with app.run():
        save(f"written_{model}", ask(call, rows, [[r["said"]] for r in rows], model))
        if robots:
            rows = [r for r in rows if r["id"] in robots]
            save(f"spoken_{model}", ask(call, rows, [robots[r["id"]] for r in rows], model))


def tally(name: str, model: str = "ask", part: str = "measure", show: bool = False) -> dict:
    """name: written or spoken. What Yaqin would do. The loudness check (dropped words) is left out: it only makes it ask again more often."""
    from yaqin_listen import checks, final_act, question, same
    n = {k: dict.fromkeys(("right", "asks again", "wrong"), 0) for k in ("questions", "who, prove, what", "other answers")}
    for r in (r for r in read(f"{name}_{model}") if r["part"] == part):
        ls = r["listens"] if name == "spoken" else r["listens"] * 4
        c = checks([l["call"] for l in ls], [], [], ls[0]["text"])
        act = "unclear" if not (c["ok"]["agree"] and c["ok"]["sure"] and not c["word"]) else c["act"]
        got = final_act(act, c["act"], question([l["lists"] for l in ls]))
        topic = r.get("topic")
        want = {f"ask_{topic}"} | {"lost": {"not_me"}, "told_to": {"told_bank"}, "code": {"code"}}.get(topic, set()) if topic else {r["act"]}
        right = got in want or not topic and same(got) == same(r["act"])
        n["questions" if topic else "who, prove, what" if r["act"] in ("who", "prove", "what") else "other answers"]["right" if right else "asks again" if got == "unclear" else "wrong"] += 1
        if show and not right and got != "unclear":
            print("  ", topic or r["act"], "->", got, "|", ls[0]["text"])
    return n


def score(model: str = "ask"):
    for name in ("written", "spoken"):
        for part in ("choose", "measure"):
            print(name, part, tally(name, model, part, "all" in sys.argv))


if __name__ == "__main__":
    {"score": score, "speak": speak, "hear": hear, "think": think}[sys.argv[1]](*sys.argv[2:3])
