"""The scam call: Yaqin calls about a strange payment, you answer out loud in Darija, and the page shows what goes on in its head.

    python -X utf8 build/yaqin_call.py            # then open http://localhost:8713   (Ctrl+C stops it and the 2 GPUs)
                                                  # both games and the explanations: index.html, yaqin_call.html, yaqin_number.html
    python -X utf8 build/yaqin_call.py check      # self-check, no GPU
    python -X utf8 build/yaqin_call.py data       # writes yaqin_data.json, which the website reads (yaqin_web.py)

Sirocco hears, the small model says what was meant, yaqin_listen.py decides if that can be trusted, and the rules below choose what happens.
The model never writes a sentence and never touches the payment: Yaqin can only play the clips of yaqin_voice.py.
The sound goes to two temporary Modal GPUs and is not kept. out/yaqin/calls.jsonl keeps the result of each call, with no sentence and no digits.
"""
import functools
import itertools
import json
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import yaqin_number as number
from listen_again import COPIES
from number_fixer import fix
from yaqin_listen import MAYBE, RELEASE, SURE, SURE_ASK, chances, checks, final_act, levels, question
from yaqin_model import MEANS, MOMENTS, QUESTIONS, call_prompt, number_prompt, question_chances, question_prompts
from yaqin_voice import CALL as SAY, CLIPS, LINES, NUMBERS, PAY

HERE, PORT, IDLE, MAX_BODY = Path(__file__).parent, 8713, 600, 3_000_000
LOG = HERE / "out" / "yaqin" / "calls.jsonl"
SITE = OWN = None  # on the internet (yaqin_web.py): the website and this server's own address, the only two that may call this
PLACE = {"pay_1": "online shop, at night", "pay_2": "cash machine in another city", "pay_3": "transfer to a new person",
         "pay_4": "phone top-up", "pay_5": "hotel abroad", "pay_6": "shop"}  # the same words as in training
ENGLISH = {
    "call_hello": "Hello, this is Yaqin, the automatic assistant of Bank Tajriba. I will never ask you for a code or your card number.",
    **{k: f"There is a payment of {n:,} dirhams: {PLACE[k]}." for k, (n, _) in PAY.items()},
    "call_yours": "Is this payment yours?", "call_who_told": "Who told you to pay this?",
    "call_stopped": "Done, I stopped the payment. If you block the card too, you'll need a new one. Shall I block it?", "call_block": "Shall I block the card?", "call_through": "Thank you, the payment will go through. Goodbye.",
    "call_blocked": "The card is blocked, and the bank will call you. Goodbye.", "call_held": "The payment stays on hold until someone from the bank calls you. Goodbye.",
    "call_again": "Sorry, I didn't hear you well. Please say it again.", "call_code": "Careful! Don't give the code to anyone, not even to me.",
    "call_prove": "You're right. Hang up, and call the number on the back of your card. The payment will stay on hold.",
    "warn_bank": "The bank never calls you to make you send money. The payment is still on hold. Hang up, and call the number on the back of your card.",
    "warn_prize": "You never have to pay for a real prize. The payment is still on hold.", "warn_job": "A real job never asks you for money. The payment is still on hold.",
    "warn_family": "Call them yourself, on the number you already had, and make sure it's really them. The payment is still on hold.",
    "warn_other": "If someone told you to pay, check with them first. The payment is still on hold.",
    "ask_card": "I can't tell you the full number. It ends in 27 83. But a scammer can know these digits too. If you have a doubt, hang up and call the bank.",
    "ask_source": "It's the number you gave the bank.",
    "ask_name": "I don't say your details on the phone, because I can't be sure who I'm talking to.",
    "ask_busy": "No problem. When you're free, call the number on the back of your card. The payment stays on hold. Goodbye.",
    "ask_record": "No, your voice isn't recorded.",
    "ask_details": "That's all I have. You'll find the full details in the bank's app.",
    "ask_why_held": "It doesn't look like the payments you usually make. I only want to check with you.",
    "ask_money_left": "No, this money hasn't left. The payment is on hold.",
    "ask_hurry": "I understand, but I can't rush it. Just answer the question.",
    "ask_what_to_say": "I can't tell you what to answer. Just tell me the truth.",
    "ask_others": "I only see this one. Check your account, and if you find something you don't know, call the bank.",
    "ask_balance": "I don't say that on the phone. Look in the app or at your branch.",
    "ask_refund": "I can't promise. Call the bank now, and file a written complaint at your branch.",
    "ask_in_hand": "To pay online they don't need the card. Its number can be enough.",
    "ask_stolen_how": "I can't know from here. It could be a fake message, a website or a cash machine.",
    "ask_who_did": "I don't know. The police are the ones who can investigate.",
    "ask_reuse": "No. Once it's blocked it stops working for good, and you need a new one.",
    "ask_new_card": "It depends on the bank. Ask your branch.",
    "ask_police": "Yes, file a complaint with the police or the gendarmerie, and keep the report.",
    "ask_wants_code": "No, I never ask for that. Just answer the question.",
    "ask_safe": "No! Don't move a single dirham. The bank never asks you for that.",
    "ask_link": "No, don't click any link. Open the bank's app yourself.",
    "ask_gave_code": "Hang up now, call the number on the back of your card, and tell them to block it. This payment stays on hold.",
    "ask_french": "Sorry, I only speak Darija.",
    "ask_hello": "I'm fine, thank you. Back to the payment.",
    "ask_other": "Sorry, I can only help with this payment.",
}
ANSWER = {t: f"ask_{t}" for t in QUESTIONS if t not in ("who", "prove", "what", "lost")} | {"code": "call_code", "human": "call_held", "told_to": "warn_bank"}  # question -> the clip that answers it. The 4 others have their own rule
ENDS = {"busy", "human", "gave_code", "told_to"}  # after these the call stops, and the payment stays held
QUESTION = {"yours": "call_yours", "told": "call_who_told", "block": "call_block"}
ASKED = {  # question -> one way people ask it. For the list on the page
    "Who is calling?": {
        "who": ("شكون معايا؟ واش نتا روبو؟", "Who is this? Are you a robot?"),
        "prove": ("كيفاش نعرف بلي نتوما البنك بصح؟", "How do I know you're really the bank?"),
        "card": ("أشمن كارط؟ عطيني الرقم ديالها.", "Which card? Tell me its number."),
        "source": ("منين جبتي النمرة ديالي؟", "Where did you get my number?"),
        "name": ("شنو سميتي أنا؟", "What's my name, then?"),
        "human": ("بغيت نهضر مع شي بنادم.", "I want to talk to a person."),
        "busy": ("أنا مشغول، عيط ليا من بعد.", "I'm busy, call me later."),
        "record": ("واش كتسجلو المكالمة؟", "Are you recording this?"),
    },
    "The payment": {
        "what": ("أشمن عملية؟ شحال؟ فين؟", "Which payment? How much? Where?"),
        "details": ("أشمن حانوت؟ فوقاش؟", "Which shop exactly? What time?"),
        "why_held": ("علاش وقفتوها؟", "Why did you stop it?"),
        "money_left": ("واش الفلوس مشاو؟", "Is my money gone?"),
        "hurry": ("دوزها دابا، راني مزروب!", "Let it through now, I'm in a hurry!"),
        "what_to_say": ("شنو خاصني نقول باش تدوز؟", "What do I have to say so it goes through?"),
        "others": ("واش كاينين شي عمليات خرين؟", "Are there other strange payments?"),
        "balance": ("شحال عندي فالحساب؟", "How much is in my account?"),
        "refund": ("مشاو ليا الفلوس من قبل، واش غادي ترجعوهم ليا؟", "Money was already taken before. Will I get it back?"),
    },
    "The card and the thief": {
        "in_hand": ("الكارط عندي فيدي، كيفاش تخلصو بها؟", "The card is in my hand. How could someone pay with it?"),
        "stolen_how": ("كيفاش وصلو للكارط ديالي؟", "How did they get my card?"),
        "who_did": ("شكون لي دارها؟", "Who did it?"),
        "reuse": ("إلا وقفتي الكارط، واش نقدر نعاود نخدم بها؟", "If you block it, can I use it again?"),
        "new_card": ("فوقاش غادي ناخد كارط جديدة؟ وبشحال؟", "When do I get a new card? How much?"),
        "lost": ("الكارط تسرقات ليا. / تلفات ليا.", "My card was stolen. / I lost it."),
        "police": ("واش نمشي عند البوليس؟", "Should I go to the police?"),
    },
    "The dangerous ones": {
        "code": ("جاني واحد الكود، نقراه ليك؟", "I got a code. Shall I read it to you?"),
        "wants_code": ("واش بغيتي رقم الكارط ولا الكود؟", "Do you want my card number or my PIN?"),
        "safe": ("واش نحول فلوسي لشي حساب آخر باش نحميهم؟", "Should I move my money to another account to protect it?"),
        "link": ("جاني واحد الميساج فيه رابط، نكليكي عليه؟", "I got a message with a link. Should I click?"),
        "gave_code": ("عطيت الكود لواحد عيط ليا.", "I gave the code to someone who called me."),
        "told_to": ("واحد من البنك قال ليا نخلص.", "Someone from the bank told me to pay."),
    },
    "Everything else": {
        "french": ("واش كتهضر بالفرنسية؟", "Do you speak French?"),
        "hello": ("كيداير، لاباس؟", "Hi, how are you?"),
        "other": ("واش نقدر ناخد كريدي؟", "Can I get a loan? (or anything else)"),
    },
}
ASIDES = 8  # questions answered in one call
STORIES = {"mine": {"through"}, "thief": {"blocked", "held"}, "scammed": {"held", "blocked"}}  # how each one should end


def has_code(text: str) -> bool:
    """3 digits or more, unless it's a round amount: people also say "3500" for a payment of 2,000."""
    digits = fix(text)
    return len(digits) >= 3 and not (len(digits) <= 5 and digits[0] != "0" and digits.endswith("00"))


class Call:
    """The payment is held from the start. One way lets it through: "it was me", then "nobody told me to"."""

    def __init__(self, payment: str, story: str):
        self.payment, self.story, self.at, self.end = payment, story, "yours", None
        self.lost = self.asides = 0
        self.turns, self.began, self.lock = [], time.time(), threading.Lock()

    def start(self) -> list[str]:
        return ["call_hello", self.payment, "call_yours"]

    def hear(self, act: str) -> tuple[list[str], str]:
        """act: a meaning, "code", or "ask_" and a question -> (the clips to play, the rule that chose them)."""
        assert self.end is None
        if act == "unclear":
            self.lost += 1
            if self.lost > 2:
                return self.stop("held", "call_held", "Not clear 3 times. I don't guess: the payment stays held and a person will call.")
            return ["call_again"], "I don't trust what I understood, so I ask again instead of guessing. The payment stays held."
        act = {"ask_lost": "not_me", "ask_code": "code"}.get(act, act)  # a card that was lost or stolen: the payment can't be theirs
        topic = act[4:] if act.startswith("ask_") else None
        if topic in ENDS:
            return self.stop("held", ANSWER[topic], f"They say something that ends the call ({QUESTIONS[topic]}). I answer, and the payment stays held.")
        if topic or act in ("who", "what", "code"):
            self.asides += 1
            if self.asides > ASIDES:
                return self.stop("held", "call_held", "Too many turns without an answer. The payment stays held and a person will call.")
            first, why = {"who": ("call_hello", "They ask who I am: I say it, then ask my question again."), "what": (self.payment, "They ask about the payment: I repeat it, then ask again."),
                          "code": ("call_code", "They said a code, or got one. I warn them, forget it, and ask again.")}.get(act) or (ANSWER[topic], f"They ask something ({QUESTIONS[topic]}). I play the answer from my list, then ask again. An answer never moves the payment.")
            return [first, QUESTION[self.at]], why
        if act == "prove":
            return self.stop("held", "call_prove", "They doubt it's really the bank, and they're right to check. The payment stays held.")
        if act == "not_me":
            if self.at == "block":
                return ["call_block"], "The payment is already stopped. I ask about the card again."
            self.at = "block"
            return ["call_stopped"], "It isn't their payment: I stop it. Now I ask about the card."
        if act == "me" and self.at == "yours":
            self.at = "told"
            return ["call_who_told"], "They say it's theirs. That's not enough: a scammer may have convinced them. I ask who told them to pay."
        if act == "alone" and self.at == "told":
            return self.stop("through", "call_through", "It's theirs and nobody told them to pay. This is the only way a payment goes through.")
        if act.startswith("told_") and self.at == "told":
            return self.stop("held", "warn_" + act[5:], "Somebody told them to pay: that's how scams work. I warn them and keep the payment held.")
        if act == "yes" and self.at == "block":
            return self.stop("blocked", "call_blocked", "They want the card blocked too.")
        if act in ("unsure", "no"):
            return self.stop("held", "call_held", "They keep the card. The payment stays stopped." if act == "no" else "They don't know if it's theirs. The payment stays held and a person will call.")
        return self.hear("unclear")  # a meaning that can't be an answer here

    def stop(self, end: str, clip: str, why: str) -> tuple[list[str], str]:
        self.end = end
        return [clip], why


# ---- one answer, step by step: the page shows each step as it arrives ----

models, last, state = {}, {"ears": 0.0, "mind": 0.0}, {"ears": "asleep", "mind": "asleep"}


def use(name: str, method: str, *args):
    if name not in models:
        raise RuntimeError("Yaqin is still waking up")
    try:
        got = getattr(models[name], method).remote(*args)
    except Exception as e:
        state[name] = f"error: {type(e).__name__}"
        raise
    state[name], last[name] = "ready", time.time()
    return got


def to_phone(sound: bytes) -> bytes:
    """Phone-quality sound: what every test was done with."""
    return subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", "8000", "-t", "30", "-c:a", "pcm_mulaw", "-f", "wav", "pipe:1"], input=sound, capture_output=True, check=True, timeout=20).stdout


def listen(call: Call, wav: bytes) -> dict:
    h = use("ears", "run", [{"id": "call", "audio_key": "phone", "digits": False, "wav": wav}])[0]
    code = has_code(h["text"])
    return {"text": "" if code else h["text"], "code": code, "confidence": h["confidence"], "words": h["words"], "seconds": h["seconds"]}


def prompt(call: Call, text: str) -> list[dict]:
    amount = PAY[call.payment][0]
    return call_prompt(text.strip() or "...", call.at, f"{amount} dirhams, {PLACE[call.payment]}")


def bars(p: dict) -> list[dict]:
    return [{"act": k, "p": round(v, 4)} for k, v in chances(p).items()]


def peek(call: Call, sound: bytes) -> dict:
    """What Yaqin thinks while you are still speaking. Only to show: it decides nothing."""
    h = listen(call, to_phone(sound))
    return {"text": h["text"], "code": h["code"], "p": [] if h["code"] else bars(use("mind", "think", [prompt(call, h["text"])])["p"][0])}


def turn(call: Call, sound: bytes):
    t0, wav, at = time.time(), to_phone(sound), call.at
    pool = ThreadPoolExecutor(2)
    h, again = pool.submit(listen, call, wav), pool.submit(use, "ears", "listen_again", wav, COPIES)  # sent together: no trip to wait for in between
    pool.shutdown(wait=False)
    h = h.result()
    yield {"step": "heard", **{k: h[k] for k in ("text", "code", "confidence", "seconds")}}
    if h["code"]:  # the model never sees it
        act, sure, c = "code", None, None
    else:
        first = use("mind", "think", [prompt(call, h["text"])])
        yield {"step": "thought", "p": bars(first["p"][0]), "seconds": first["seconds"]}
        again = again.result()
        texts = list(again["texts"].values())
        copies = use("mind", "think", [prompt(call, t) for t in texts])["p"]
        c = checks([first["p"][0], *copies], levels(wav), h["words"], h["text"])
        hidden = [has_code(t) for t in texts]
        yield {"step": "checked", "listens": [{"name": n, "text": "" if x else t, "code": x, "act": a} for n, t, x, a in zip(COPIES, texts, hidden, c["acts"][1:])],
               "ok": c["ok"], "sure": round(c["sure"], 4), "word": c["word"], "act": c["act"], "seconds": again["seconds"]}
        act, sure = "unclear" if False in c["ok"].values() else c["act"], round(c["sure"], 4)
        if {act, c["act"]} & MAYBE:  # is it one of the questions it knows?
            t1, heard = time.time(), [h["text"], *(t for t, x in zip(texts, hidden) if not x)]
            lists = use("mind", "think", [p for t in heard for p in question_prompts(t.strip() or "...")], "ask")["p"]
            topics = question([lists[i:i + 3] for i in range(0, len(lists), 3)])
            act = final_act(act, c["act"], topics)
            if act != "unclear" and act != c["act"]:
                sure = round(max(topics.values()), 4)  # the question step decided
            yield {"step": "asked", "topics": [{"topic": t, "p": round(topics[t], 4)} for t in sorted(topics, key=topics.get, reverse=True)[:5]], "act": act, "sure": sure, "seconds": round(time.time() - t1, 2)}
        if True in hidden:  # one listen heard a code: treat it as one
            act = "code"
    say, why = call.hear(act)
    call.turns.append({"at": at, "act": act, "thought": c and c["act"], "sure": sure})
    if call.end:
        keep(call)
    yield {"step": "decided", "act": act, "why": why, "say": say, "at": call.at, "end": call.end, "right": call.end in STORIES[call.story] if call.end else None, "seconds": round(time.time() - t0, 2)}


# ---- results ----

def keep(call: Call):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    row = {"version": 1, "payment": call.payment, "story": call.story, "turns": call.turns, "end": call.end, "seconds": round(time.time() - call.began), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def results() -> dict:
    rows = [json.loads(l) for l in LOG.open(encoding="utf-8")] if LOG.exists() else []
    return {"stories": {s: {"calls": sum(r["story"] == s for r in rows), "right": sum(r["story"] == s and r["end"] in good for r in rows)} for s, good in STORIES.items()},
            "asked_again": sum(t["act"] == "unclear" for r in rows for t in r["turns"]), "turns": sum(len(r["turns"]) for r in rows), "last": rows[-8:][::-1]}


@functools.cache
def about() -> dict:
    """The model's own numbers for the page, all from the saved score files (yaqin_page.py reads the same ones)."""
    import yaqin_page as p
    import yaqin_train as y
    from yaqin_questions_test import tally
    before, after = p.hands("base"), p.hands("cal")
    kind = lambda k: lambda r: r["kind"] == k
    made = Counter(r["kind"] for r in y.read(y.OUT / "train.jsonl"))
    edges, bins = (0.6, 0.8, 0.9, 0.97, 1.01), [[] for _ in range(5)]
    for r in after:
        if r["kind"] == "call":
            bins[next(i for i, e in enumerate(edges) if p.percent(r) < e)].append(r)
    money = [[p.y.results(x)[k].split("/") for x in (before, after)] for k in ("not mine, read as mine", "somebody told me, read as nobody", "wrong pair changed")]
    return {"replay": json.loads((y.OUT / "replay.json").read_text(encoding="utf-8")),
            "rows": sum(made.values()), "calls": p.count(after, kind("call")), "numbers": p.count(after, kind("number")), "numbers_before": p.count(before, kind("number"))[0],
            "versions": [[n, *p.count(p.hands(n))] for n in ("base", "sft1", "sft2", "v3a", "blend", "cal")],
            "sureness": [[sum(map(p.percent, b)) / len(b), sum(map(y.right, b)), len(b)] for b in bins if b],
            "money": money, "questions": {name: tally(name) for name in ("written", "spoken")},
            "voice": [27, 12, 1], "robots": [808, 272, 76, 4]}  # these two: yaqin_listen_test.py score voice / robots, 2026-12-29


def data() -> dict:
    """Everything the pages show that doesn't change. On the website it is a file."""
    return {"call": {"say": {k: [t, ENGLISH[k]] for k, t in SAY.items()}, "means": MEANS, "acts": {m: a for m, (_, a) in MOMENTS.items()}, "questions": QUESTIONS, "asked": ASKED,
                     "answers": {"who": "call_hello", "prove": "call_prove", "what": "pay_1", "lost": "call_stopped"} | ANSWER, "sure": SURE, "sure_ask": SURE_ASK, "release": sorted(RELEASE),
                     "payments": {k: [n, PLACE[k]] for k, (n, _) in PAY.items()}},
            "number": {"say": {**NUMBERS, "ask_record": SAY["ask_record"]}, "about": number.about()}, "about": about()}


# ---- the page ----

calls, games = {}, {}


def wake():
    import io
    import wave
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(8000), w.writeframes(bytes(16000))
    p = call_prompt("...", "yours", "...")
    for name, jobs in (("ears", [("run", [{"id": "wake", "audio_key": "phone", "digits": False, "wav": b.getvalue()}]), ("listen_again", b.getvalue(), COPIES)]), ("mind", [("think", [p]), ("think", [p] * 3), ("think", question_prompts("...") * 4, "ask"), ("move", [number_prompt("...", "", "read the number")] * 4)])):
        if state[name] != "ready" or time.time() - last[name] > IDLE:
            state[name] = "waking up"
        threading.Thread(target=try_wake, args=(name, jobs), daemon=True).start()


def try_wake(name: str, jobs: list[tuple]):
    try:
        for job in jobs:  # each kind once: the first time is slow
            use(name, *job)
    except Exception as e:  # noqa: BLE001 - shown on the page
        print(name, "did not start:", type(e).__name__, e, flush=True)


PAGES = {"/": ("index.html", "text/html"), "/yaqin_call.html": ("yaqin_call.html", "text/html"), "/yaqin_number.html": ("yaqin_number.html", "text/html"), "/yaqin.css": ("yaqin.css", "text/css"), "/yaqin.js": ("yaqin.js", "text/javascript")}


class Six(ThreadingHTTPServer):  # "localhost" is tried here first on Windows; with nobody there, each request waits
    address_family = socket.AF_INET6


class Page(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code: int, body, kind: str = "application/json; charset=utf-8"):
        body = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if SITE:
            self.send_header("Access-Control-Allow-Origin", SITE)
        self.end_headers()
        self.wfile.write(body)

    def allowed(self) -> bool:  # no other website may use the GPUs
        if SITE:  # a sound asked by <audio> says nothing about its page
            return self.headers.get("Origin") in (SITE, OWN) or self.command == "GET" and self.headers.get("Origin") is None
        hosts = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}
        return self.headers.get("Host") in hosts and self.headers.get("Origin") in {None, *(f"http://{h}" for h in hosts)}

    def do_GET(self):
        if not self.allowed():
            return self.send(403, {"error": "local use only"})
        clip = re.fullmatch(r"/clip/([a-z0-9_]+)\.mp3", self.path)
        if self.path in PAGES:
            file, kind = PAGES[self.path]
            return self.send(200, (HERE / file).read_bytes(), kind + "; charset=utf-8")
        if clip and clip[1] in LINES and (CLIPS / f"{clip[1]}.mp3").exists():
            return self.send(200, (CLIPS / f"{clip[1]}.mp3").read_bytes(), "audio/mpeg")
        if self.path == "/yaqin_data.json":
            return self.send(200, json.loads((HERE / "yaqin_data.json").read_text(encoding="utf-8")) if SITE else data())
        if self.path == "/api/status":
            return self.send(200, {n: "asleep" if s == "ready" and time.time() - last[n] > IDLE else s for n, s in state.items()})
        if self.path == "/api/results":
            return self.send(200, results())
        if self.path == "/api/number/results":
            return self.send(200, number.results())
        self.send(404, {"error": "not found"})

    def do_POST(self):
        size, url = int(self.headers.get("Content-Length") or 0), urlsplit(self.path)
        if not self.allowed() or not 0 <= size <= MAX_BODY:
            self.close_connection = True
            return self.send(403, {"error": "refused"})
        body, q = self.rfile.read(size), {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/api/wake":
            wake()
            return self.send(200, {})
        if url.path == "/api/new":
            if q.get("story") not in STORIES:
                return self.send(400, {"error": "unknown story"})
            i, call = secrets.token_hex(8), Call(secrets.choice(list(PAY)), q["story"])
            calls[i] = call
            for old in list(calls)[:-20]:
                calls.pop(old, None)
            return self.send(200, {"call": i, "payment": call.payment, "say": call.start()})
        if url.path.startswith("/api/number/"):
            return self.number(url.path[12:], q, body)
        call = calls.get(q.get("call"))
        if url.path not in ("/api/peek", "/api/hear") or not call or call.end:
            return self.send(400, {"error": "this call is over"})
        if not body:
            return self.send(400, {"error": "no sound reached me, check the microphone"})
        if url.path == "/api/peek":
            try:
                return self.send(200, peek(call, body))
            except Exception:  # noqa: BLE001 - half a sound can be unreadable, the next one comes in a second
                return self.send(200, {})
        self.stream(call, lambda tell: [tell(step) for step in turn(call, body)])

    def number(self, what: str, q: dict, body: bytes):
        if what == "new":
            g = number.Game(number.new_number())
            games[g.id] = g
            for old in list(games)[:-20]:
                games.pop(old, None)
            return self.send(200, {"round": g.id, "number": g.truth, "say": g.last})
        g = games.get(q.get("round"))
        if what == "misread" and g and g.end == "saved" and g.number != g.truth and g.misread is None and q.get("yes") in ("0", "1"):
            g.misread = q["yes"] == "1"
            number.misread(g.id, g.misread)
            return self.send(200, number.results())
        if what not in ("peek", "hear") or not g or g.end:
            return self.send(400, {"error": "this round is over"})
        if not body:
            return self.send(400, {"error": "no sound reached me, check the microphone"})
        if what == "peek":
            try:
                return self.send(200, number.peek(to_phone(body), use))
            except Exception:  # noqa: BLE001 - half a sound can be unreadable, the next one comes in a second
                return self.send(200, {})
        self.stream(g, lambda tell: number.turn(g, to_phone(body), use, tell))

    def stream(self, game, play):
        """One answer: each step goes to the page as soon as it is known. A second answer at the same time is refused."""
        if not game.lock.acquire(blocking=False):
            return self.send(409, {"error": "still thinking about the last answer"})

        def tell(step):
            self.wfile.write((json.dumps(step, ensure_ascii=False) + "\n").encode())
            self.wfile.flush()
        try:
            if game.end:  # it ended while this one was waiting
                return self.send(400, {"error": "it is over"})
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            if SITE:
                self.send_header("Access-Control-Allow-Origin", SITE)
            self.end_headers()
            play(tell)
        except ConnectionError:
            pass  # the page was closed
        except Exception as e:  # noqa: BLE001 - the page shows it: the payment is still held, no number is saved
            print(type(e).__name__, e, flush=True)
            tell({"step": "error", "error": "the sound could not be read" if isinstance(e, subprocess.SubprocessError) else str(e)[:200]})
        finally:
            game.lock.release()


def check():
    global LOG
    ANSWER_ACTS = [f"ask_{t}" for t in ANSWER]
    import tempfile
    from unittest.mock import patch
    from yaqin_model import LETTERS
    from yaqin_train import PAYMENTS
    assert PAYMENTS == [f"{PAY[k][0]} dirhams, {PLACE[k]}" for k in PAY] and set(ENGLISH) == set(SAY)

    def play(*acts):
        c = Call("pay_1", "mine")
        assert all(x in SAY for x in c.start())
        for a in acts:
            if c.end is None:
                say, why = c.hear(a)
                assert why and all(x in SAY for x in say)
        return c.end, say
    assert play("me") == (None, ["call_who_told"]) and play("me", "alone")[0] == "through" and play("alone")[0] is None
    for who in ("bank", "prize", "job", "family", "other"):
        assert play("me", "told_" + who) == ("held", ["warn_" + who])
    assert play("not_me", "yes")[0] == "blocked" and play("not_me", "no")[0] == play("not_me", "prove")[0] == "held" == play("unsure")[0]
    assert play("me", "not_me", "yes")[0] == "blocked" and play("unclear", "unclear")[0] is None and play(*["unclear"] * 3)[0] == "held" == play(*["who"] * (ASIDES + 1))[0]
    assert set(QUESTIONS) == {t for g in ASKED.values() for t in g} and set(ANSWER.values()) <= set(SAY) and ENDS <= set(ANSWER)
    for act in ANSWER_ACTS:  # a question never moves the payment, wherever it comes
        for before in ((), ("me",), ("not_me",)):
            c = Call("pay_1", "mine")
            [c.hear(b) for b in before]
            at, say = c.at, c.hear(act)[0]
            assert (c.end == "held") == (act[4:] in ENDS) and c.at == at and say[0] == ANSWER[act[4:]] and all(x in SAY for x in say)
    assert play("ask_lost", "yes")[0] == "blocked" and play("me", "ask_card", "alone")[0] == "through" and play("ask_card", "alone")[0] is None
    for acts in itertools.product([*MEANS, "code"], repeat=4):  # every call of 4 answers
        end = play(*acts)[0]
        assert end != "through" or "me" in acts and acts[acts.index("me") + 1:].count("alone") and not {"not_me", "prove"} & set(acts[:acts.index("alone", acts.index("me"))]), acts
    assert has_code("الكود هو ربعة خمسة واحد جوج") and not has_code("اه ديالي، تلت آلاف و خمسمية درهم") and not has_code("واحد السيد عيط ليا") and has_code("زيرو زيرو زيرو زيرو")

    # a whole answer with false models
    said, saw = {"text": "أنا لي درتها"}, []
    ears = lambda method: (lambda *a: [{"text": said["text"], "confidence": 0.9, "words": [], "seconds": 0.1}] if method == "run" else {"texts": dict.fromkeys(COPIES, said.get("again", said["text"])), "seconds": 0.1})

    def use_(name, method, *a):
        if name == "ears":
            return ears(method)(*a)
        saw.extend(p[1]["content"] for p in a[0])
        if a[1:] == ("ask",):
            return {"p": [{l: 0.98 if l == ("D" if "أشمن كارط" in p[1]["content"] and "the card's number" in p[1]["content"] else "O") else 0.001 for l in "ABCDEFGHIJKO"} for p in a[0]]}
        letters = lambda p: {l: 0.99 if (l == LETTERS["alone"] if "حتى واحد" in p else l == LETTERS["prove"] if "كارط" in p else l == LETTERS["told_bank"] if "البنك" in p else l == LETTERS["me"]) else 0.001 for l in re.findall(r"^([A-O]): ", p, re.M)}
        return {"p": [letters(p[1]["content"]) for p in a[0]], "seconds": 0.01}
    mine = LOG
    with tempfile.TemporaryDirectory() as tmp, patch(f"{__name__}.use", use_), patch(f"{__name__}.to_phone", lambda s: s), patch(f"{__name__}.levels", lambda w: []):
        LOG = Path(tmp) / "calls.jsonl"
        c = Call("pay_1", "scammed")
        steps = list(turn(c, b"x"))
        assert [s["step"] for s in steps] == ["heard", "thought", "checked", "asked", "decided"] and steps[-1]["say"] == ["call_who_told"]
        said.update(text="أشمن كارط؟", again="أشمن كارط")
        steps = list(turn(c, b"x"))
        assert [s["step"] for s in steps] == ["heard", "thought", "checked", "asked", "decided"] and steps[-1]["say"] == ["ask_card", "call_who_told"] and c.at == "told", steps
        said.update(text="حتى واحد، أشمن كارط؟", again="حتى واحد، أشمن كارط؟")
        r = list(turn(c, b"x"))[-1]
        assert r["act"] == "unclear" and r["end"] is None  # "nobody", but the other reading sees a question: never through
        said.update(text="حتى واحد", again="واحد من البنك")
        r = list(turn(c, b"x"))[-1]
        assert r["act"] == "unclear" and r["end"] is None  # the copies heard somebody: never through
        said.update(text="الكود هو ربعة خمسة واحد جوج", again="x")
        n, steps = len(saw), list(turn(c, b"x"))
        assert [s["step"] for s in steps] == ["heard", "decided"] and steps[0]["text"] == "" and steps[1]["act"] == "code" and len(saw) == n  # the model never sees a code
        said.update(text="واحد من البنك", again="واحد من البنك")
        r = list(turn(c, b"x"))[-1]
        assert r["end"] == "held" and r["right"] and r["say"] == ["warn_bank"] and results()["stories"]["scammed"] == {"calls": 1, "right": 1}
        assert not re.search("[؀-ۿ]|4512", LOG.read_text(encoding="utf-8"))
    LOG = mine


def main():
    import sirocco_modal
    from yaqin_brain import Brain
    missing = [k for k in LINES if not (CLIPS / f"{k}.mp3").exists()]
    assert not missing, f"no clip for {missing}: run yaqin_voice.py make call, then make numbers"
    ThreadingHTTPServer.allow_reuse_address = False  # else Windows lets a second copy start, with two more GPUs
    try:
        server, six = ThreadingHTTPServer(("127.0.0.1", PORT), Page), Six(("::1", PORT), Page)
    except OSError:
        sys.exit(f"Already running: open http://localhost:{PORT}")
    with sirocco_modal.app.run():
        models["ears"] = sirocco_modal.Sirocco.with_options(scaledown_window=IDLE, max_containers=1)()
        models["mind"] = Brain()
        threading.Thread(target=six.serve_forever, daemon=True).start()
        print(f"Open http://localhost:{PORT}   (Ctrl+C to stop). The GPUs start with the button \"Wake Yaqin up\".", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Stopping the GPUs...")


if __name__ == "__main__":
    check()
    number.check()
    if sys.argv[1:] == ["check"]:
        print("ok")
    elif sys.argv[1:] == ["data"]:  # for the website: run it again when a score or an answer changes
        (HERE / "yaqin_data.json").write_text(json.dumps(data(), ensure_ascii=False), encoding="utf-8")
    else:
        main()
