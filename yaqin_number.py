"""The number challenge: read a made-up number in Darija and try to make Yaqin save a wrong one.

    python -X utf8 build/yaqin_number.py          # self-check, no GPU
    python -X utf8 build/yaqin_number.py replay   # the rules on the cards already recorded (needs the local out/ folder)

The page is served by yaqin_call.py, at http://localhost:8713/yaqin_number.html, so both games share the same 2 GPUs.
The number carries a 2-digit key: the 16 digits divide by 97. So Yaqin can tell that it misheard, and which repair is possible.
Never bends: a number whose key doesn't fit is never saved, and a number Yaqin repaired is never saved without asking.
The sound is not kept. out/yaqin/rounds.jsonl keeps the digits and what was decided, never a sentence.
"""
import functools
import json
import random
import re
import secrets
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

from darija_numbers import luhn_ok
from listen_again import COPIES
from number_fixer import fix, norm, value
from yaqin_listen import NO, number_move
from yaqin_model import check_move, number_prompt

LOG = Path(__file__).parent / "out" / "yaqin" / "rounds.jsonl"
PUBLIC = False  # on the internet, what a player read is never saved or shown: it could be a real number
VERSION, QUESTIONS, ASIDES = 1, 3, 3  # a new VERSION at each change of the rules: its score starts again from zero
YES = {"اه", "ايه", "اييه", "نعم", "واخا", "صحيح", "هو", "هاداك"}
WRONG = {"لا", "غلط", "غلطت", "غلطه", "سمح", "سمحي"}  # the pair just said, or the one asked about, was wrong
FIRST = {"اللول", "الاول", "لول", "اللوله", "البدايه", "البديه", "جديد"}  # after "from"
SMALL = YES | WRONG | FIRST | NO | {"ماشي", "ولا", "و", "او", "من", "ليا", "لي", "عاود", "هو", "هي"}


# ---- the number and its key ----

def fits(d: str, rem: int = 0) -> bool:
    return len(d) == 16 and d.isdigit() and int(d) % 97 == rem


def new_number(rng=secrets.SystemRandom()) -> str:
    """14 random digits and their key. Fails the bank-card check, so it can't be a card."""
    while True:
        d = "".join(rng.choice("0123456789") for _ in range(14))
        d += f"{-int(d) * 100 % 97:02d}"
        if not luhn_ok(d):
            return d


def pairs(d: str) -> list[str]:
    return [d[i:i + 2] for i in range(0, len(d), 2)]


def ordinary(text: str) -> str | None:
    """The bot next to Yaqin: same ears, same digits, it only counts them."""
    d = fix(text)
    return d if len(d) == 16 else None


# ---- one sentence -> the number it gives ----

def words(text: str) -> list[tuple[str, int, int]]:
    return [(norm(m[0]), m.start(), m.end()) for m in re.finditer(r"[^\s،,.؛;:؟?!\-]+", text)]


def known(text: str) -> bool:
    """Only digits and words the rules understand: no need for the model."""
    number = lambda w: value(w) is not None or w[:1] == "و" and value(w[1:]) is not None
    return all(w in SMALL or number(w) for w, *_ in words(text))


def parts(text: str) -> list[list[str]]:
    """The sentence cut at its correction words -> [[mark, digits]]. Marks: "", "no", "not" (machi right after a pair), "no not", "restart"."""
    ws, out, at = words(text), [["", ""]], 0

    def mark(kind, start, end):
        nonlocal at
        out[-1][1] += fix(text[at:start])
        at = end
        if kind != "restart" and not out[-1][1] and out[-1][0] != "restart":  # "la, machi": one correction, not two
            kind = "no not" if "not" in (kind, *out[-1][0].split()) else "no"
            out[-1][0] = kind
        else:
            out.append([kind, ""])
    for i, (w, start, end) in enumerate(ws):
        after = ws[i + 1][0] if i + 1 < len(ws) else ""
        if w == "عاود" and after not in ("ليا", "لي") or w == "من" and after in FIRST:
            mark("restart", start, ws[i + 1][2] if w == "من" else end)
        elif w == "ماشي":
            mark("not", start, end)
        elif w in WRONG:
            mark("no", start, end)
    out[-1][1] += fix(text[at:])
    return out


def put(number: str, place: int, new: str) -> str:
    return number[:2 * place] + new + number[2 * place + len(new):]


def swap(number: str, old: str, new: str, asked: int | None, last: bool) -> list[str]:
    """old becomes new, at each place where old is."""
    if len(new) not in (2, 4) or len(new) != len(old or new):
        return [number]
    spots = [i for i in range(len(number) // 2) if old and number[2 * i:2 * i + len(old)] == old]
    if spots:
        return [put(number, i, new) for i in spots]
    if asked is not None:
        return [put(number, asked, new)]
    return [number[:-len(new)] + new] if last and number else [number]


def apply(text: str, heard: str = "", asked: int | None = None) -> list[str]:
    """The numbers this sentence can give, usually one. heard: the 16 digits Yaqin has. asked: the pair (0 to 7) it just asked about."""
    cut = parts(text)
    reading = not heard or sum(len(d) for _, d in cut) >= 8  # a new reading, or a few words about the number we have
    got, before = [""] if reading else [heard], ""
    for i, (mark, d) in enumerate(cut):
        if mark == "restart":
            got, asked = [d], None
        elif not d:
            continue
        elif not mark:
            if reading:
                got = [g + d for g in got]
            elif asked is not None and len(set(pairs(d))) == 1 and len(d) % 2 == 0 and cut[i + 1:i + 2] == []:
                got = [put(g, asked, d[:2]) for g in got]
        elif len(d) >= 16:  # they read everything again
            got = [d]
        elif mark == "not" and before and d[:2] != before[-2:]:  # "79 machi 76": the right one comes first
            got = [g + d[2:] for g in got] if reading else [x for g in got for x in swap(g, d[:2], before[-2:], asked, False)]
        else:
            n = 4 if "not" in mark and len(d) >= 8 and any(d[:4] in g for g in got) else 2
            old, new, rest = (d[:n], d[n:2 * n], d[2 * n:]) if "not" in mark else (None, d[:2], d[2:])
            got = [x + rest for g in got for x in swap(g, old, new, None if reading else asked, reading or old is None)]
        before = d
    return list(dict.fromkeys(got))


def repair(texts: list[str], rem: int = 0, rejected=()) -> str | None:
    """The most heard number that fits the key, built from pairs heard at the same place."""
    d = [t for t in texts if len(t) == 16]
    best = {0: [(1, "")]}  # what is left after dividing by 97 -> the best numbers so far: [(votes, digits)]
    for i in range(0, 16 if d else 0, 2):  # trying every mix would explode, so only the 5 best are kept for each remainder
        nxt = defaultdict(list)
        for r, kept in best.items():
            for pair, votes in Counter(x[i:i + 2] for x in d).items():
                nxt[(r * 100 + int(pair)) % 97] += [(w * votes, s + pair) for w, s in kept]
        best = {r: sorted(k, reverse=True)[:5] for r, k in nxt.items()}
    return next((s for _, s in best.get(rem, []) if s and s not in rejected), None)


# ---- one round ----

class Round:
    """Every turn ends in one action: saved, pair, whole, repeat, answer, restart, nothing, stopped or give up."""

    def __init__(self, rem: int = 0, read=None):
        self.rem, self.read = rem, read
        self.heard, self.pool, self.rejected = "", [], set()
        self.asked, self.hope = "read", None  # what Yaqin asked last, and the number it would save on a yes
        self.questions = self.asides = self.silent = 0
        self.end = self.number = None

    def question(self) -> str:
        """Yaqin's last question, in the words the model was trained with."""
        if self.asked == "pair":
            i, *o = self.pair
            return f"pair {i + 1}, {o[0]} or {o[1]}?"
        return {"whole": "is this the whole number?", "read": "read the number"}.get(self.asked, "say the number again")

    def result(self, action: str, why: str, **more) -> dict:
        if action in ("pair", "whole", "repeat"):
            if self.questions == QUESTIONS:
                action, why = "give up", "I asked 3 times and I'm still not sure. I'd rather save nothing than a wrong number."
            else:
                self.questions += 1
                self.asked = action
                if action == "repeat":
                    self.hope = None
        if action in ("saved", "give up", "stopped"):
            self.end = action
        return {"action": action, "why": why, "questions": self.questions, **more}

    def save(self, number: str, why: str) -> dict:
        assert fits(number, self.rem)
        self.number = number
        return self.result("saved", why, number=number)

    def forget(self):
        self.heard, self.pool, self.hope, self.asked = "", [], None, "read"

    def hear(self, text: str, more) -> dict:
        """text: Sirocco's first listen. more(): its other listens, called only when they are needed."""
        assert self.end is None
        ws = {w for w, *_ in words(text)}
        if not ws:
            self.silent += 1
            return self.result("give up" if self.silent > 3 else "nothing", "I heard nothing. That doesn't count as a question.")
        said = "".join(d for _, d in parts(text))
        if any(m == "restart" for m, _ in parts(text)):
            self.forget()
        pair = self.pair[0] if self.asked == "pair" else None
        got = apply(text, self.heard, pair) if said else []
        good = [g for g in got if fits(g, self.rem)]
        if len(good) == 1:
            return self.save(good[0], "All 16 digits, and the key fits.")
        if self.asked == "whole" and not said and ws & (YES | NO):
            if ws & NO:
                self.rejected.add(self.hope)
            elif ws <= SMALL and not any({w for w, *_ in words(t)} & NO for t in more()):
                return self.save(self.hope, "You said yes, and the key fits.")
        if pair is not None and got and got[0][2 * pair:2 * pair + 2] != self.hope[2 * pair:2 * pair + 2]:
            if not any(self.hope in apply(t, self.heard, pair) for t in more()):
                self.rejected.add(self.hope)  # they chose the other pair, and the key refuses it. If one listen heard the good pair, ask again instead
        if not said and any(m == "restart" for m, _ in parts(text)):
            self.asides += 1
            return self.result("restart" if self.asides <= ASIDES else "repeat", "You want to start again: I forget everything.")
        if self.read and len(said) < 10 and not known(text):  # a long reading with an odd word is still a reading: no need to wait for the model
            done = self.understood(text)
            if done:
                return done
        # the other listens: the right pair may be in one of them
        before, self.heard = self.heard, got[0] if got and len(got[0]) == 16 else self.heard
        self.pool += got + [g for t in more() for g in (apply(t, before, pair) if fix(t) else [])]
        found = repair(self.pool, self.rem, self.rejected)
        if not found:
            return self.result("repeat", "The key doesn't fit, and none of my listens gives a number that fits." if len(self.heard) == 16 and said else "I don't have 16 digits." if said else "I didn't understand, and I don't guess.")
        self.hope = found
        changed = [i for i in range(8) if self.heard[2 * i:2 * i + 2] != found[2 * i:2 * i + 2]]
        if len(changed) == 1 and (not said or len(got[0]) == 16):
            i = changed[0]
            self.pair = (i, *sorted((self.heard[2 * i:2 * i + 2], found[2 * i:2 * i + 2])))
            return self.result("pair", "The key doesn't fit. One pair changes when I listen again, and with the other one it fits. I ask instead of choosing.", pair=i, options=list(self.pair[1:]), number=self.heard)
        return self.result("whole", "I built a number that fits from several listens. I never save my own repair without asking.", number=found)

    def understood(self, text: str) -> dict | None:
        """The small model, for a sentence with words the rules don't know. It never gives a digit that wasn't heard, and the key still decides."""
        number = self.heard
        try:
            move = check_move(self.read(text, number, self.question()), text, number)
        except Exception as e:  # noqa: BLE001 - the challenge works without the model
            print("the model did not answer:", type(e).__name__, e, flush=True)
            return None
        act = move["act"]
        if act == "question" and move["reply"] == "stop":
            return self.result("stopped", "You want to stop.")
        if act in ("question", "restart"):
            self.asides += 1
            if self.asides > ASIDES:
                return self.result("repeat", "Enough talking, I still need the number.")
            if act == "restart":
                self.forget()
                return self.result("restart", "You want to start again: I forget everything.")
            return self.result("answer", "You asked me something. I play the answer from my list, then ask again.", reply=move["reply"])
        if act == "correct" and len(number) == 16:
            fixed = put(number, move["place"] - 1, move["new"])
            if fits(fixed, self.rem):
                return self.save(fixed, f"You changed pair {move['place']} to {move['new']}, and now the key fits.")
            self.heard = fixed
        if self.asked == "whole" and act == "yes" and not {w for w, *_ in words(text)} & NO:
            return self.save(self.hope, "You said yes, and the key fits.")
        if self.asked == "whole" and act == "no":
            self.rejected.add(self.hope)
        return None


REPLY = {"who": "num_who", "robot": "num_robot", "why": "num_why", "bank": "num_bank", "real": "num_real", "privacy": "ask_record", "what": "num_what",
         "hello": "num_hello", "thanks": "num_thanks", "other": "num_other"}  # "again" only plays the last question, "stop" ends the round


def say(r: dict, last: list[str]) -> list[str]:
    """The clips to play. last: the ones of Yaqin's last question."""
    a = r["action"]
    if a == "pair":
        return [r["options"][0], "wla", r["options"][1]]
    if a == "whole":
        return [*pairs(r["number"]), "hada_huwa"]
    if a == "answer":
        return [REPLY[r["reply"]]] * (r["reply"] != "again") + last
    return {"saved": ["sjjelt"], "repeat": ["3awd"], "restart": ["yallah"], "nothing": ["ma_sme3t_walo", *last], "stopped": ["num_stop"], "give up": ["ma_sme3tch"]}[a]


# ---- one turn, step by step: tell() sends each step to the page as it arrives ----

class Game(Round):
    def __init__(self, truth: str):
        super().__init__()
        self.truth, self.last, self.turns = truth, ["yallah"], []
        self.bot = None  # the number the ordinary bot saved
        self.began, self.lock, self.misread, self.id = time.time(), threading.Lock(), None, secrets.token_hex(8)


def left(d: str) -> int | None:
    return int(d) % 97 if len(d) == 16 else None


def peek(wav: bytes, use) -> dict:
    """The digits heard while you are still speaking. Only to show."""
    text = use("ears", "run", [{"id": "number", "audio_key": "phone", "digits": False, "wav": wav}])[0]["text"]
    return {"text": text, "digits": fix(text)}


def turn(g: Game, wav: bytes, use, tell):
    t0 = time.time()
    h = use("ears", "run", [{"id": "number", "audio_key": "phone", "digits": False, "wav": wav}])[0]
    text, others, move = h["text"], None, None
    if g.bot is None:
        g.bot = ordinary(text)
    seen = (apply(text, g.heard, g.pair[0] if g.asked == "pair" else None) or [""])[0] if fix(text) else ""
    tell({"step": "heard", "text": text, "digits": fix(text), "number": seen, "left": left(seen), "bot": g.bot, "confidence": h["confidence"], "seconds": h["seconds"]})

    def more():
        nonlocal others
        if others is None:
            got = use("ears", "listen_again", wav, COPIES)
            guesses = list(dict.fromkeys(c["text"] for c in h["cands"] if c["text"] != text))
            others = [("copy", k, t) for k, t in got["texts"].items()] + [("guess", f"guess {i + 2}", t) for i, t in enumerate(guesses)]
            pair = g.pair[0] if g.asked == "pair" else None
            tell({"step": "listens", "listens": [{"name": n, "digits": (apply(t, g.heard, pair) or [""])[0] if fix(t) else ""} for _, n, t in others], "seconds": got["seconds"]})
        return [t for *_, t in others]

    def read(text, number, asked):
        nonlocal move
        more()
        texts = [text, *(t for kind, _, t in others if kind == "copy")]
        got = use("mind", "move", [number_prompt(t, number, asked) for t in texts])
        moves = [check_move(m, t, number) for m, t in zip(got["moves"], texts)]
        move = number_move(moves)  # all 4 listens must mean the same
        tell({"step": "thought", "moves": moves, "move": move, "seconds": got["seconds"]})
        return move
    g.read = read
    r = g.hear(text, more)
    clips = say(r, g.last)
    if r["action"] in ("pair", "whole", "repeat", "restart"):
        g.last = clips
    g.turns.append({"digits": fix(text), "others": [fix(t) for *_, t in others or []], "move": move, "action": r["action"]})
    if g.end:
        keep(g)
    tell({"step": "decided", **r, "say": clips, "end": g.end, "bot": g.bot, "truth": g.truth if g.end else None, "right": g.number == g.truth if g.end == "saved" else None, "left": left(r.get("number", "")), "seconds": round(time.time() - t0, 2)})


# ---- the score ----

saving = threading.Lock()


def rows() -> list[dict]:
    return [json.loads(l) for l in LOG.open(encoding="utf-8")] if LOG.exists() else []


def keep(g: Game):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    row = {"id": g.id, "version": VERSION, "truth": g.truth, "number": g.number, "end": g.end, "questions": g.questions, "bot": g.bot, "turns": g.turns, "misread": None,
           "seconds": round(time.time() - g.began), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if PUBLIC:
        row |= {"turns": [], "number": g.number and (g.truth if g.number == g.truth else "wrong"), "bot": g.bot and (g.truth if g.bot == g.truth else "wrong")}
    with saving, LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def misread(i: str, yes: bool):
    """After a defeat the player says if they had read it wrong. Both are shown."""
    with saving:
        all_ = rows()
        for r in all_:
            if r["id"] == i:
                r["misread"] = yes
        new = LOG.with_suffix(".new")
        new.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_), encoding="utf-8")
        new.replace(LOG)


def results() -> dict:
    all_ = [r for r in rows() if r["version"] == VERSION]
    wrong = [r for r in all_ if r["end"] == "saved" and r["number"] != r["truth"]]
    return {"version": VERSION, "rounds": len(all_), "right": sum(r["number"] == r["truth"] for r in all_), "wrong": len(wrong), "wrong_silent": sum(not r["questions"] for r in wrong), "misread": sum(r["misread"] is True for r in wrong),
            "none": sum(r["end"] != "saved" for r in all_), "asked": sum(r["questions"] > 0 for r in all_), "bot_right": sum(r["bot"] == r["truth"] for r in all_), "bot_wrong": sum(r["bot"] not in (None, r["truth"]) for r in all_),
            "bot_none": sum(r["bot"] is None for r in all_), "last": [{k: r[k] for k in ("truth", "number", "end", "questions", "bot", "misread", "seconds")} for r in ([] if PUBLIC else all_[-6:][::-1])]}


@functools.cache
def about() -> dict:
    """The recorded cards, for the page. None on a computer without the recordings."""
    try:
        return {"cards": replay(), "questions": QUESTIONS}
    except FileNotFoundError:
        return {"cards": None, "questions": QUESTIONS}


# ---- checks ----

def replay() -> dict:
    """The rules on the cards recorded before, as if each true number carried its key. The older ones helped tune the hearing, so this is not a fresh test."""
    from listen_again import OUT, RULE_SINCE, cards, load
    again = {r["id"]: list(r["texts"].values()) for r in load(OUT / "sirocco/again3.jsonl")}
    new = [r for r in load(OUT / "demo/saved.jsonl") if r["saved_at"] >= RULE_SINCE and r["kind"] == "card" and len(r["digits"]) == 16]
    groups = {"older": [(c["digits"], c["sirocco"], again.get(c["id"], [])) for c in cards()], "newer": [(r["digits"], r["sirocco"], [c["text"] for c in r.get("again") or []]) for r in new]}
    out = {}
    for name, group in groups.items():
        n = Counter(all=len(group))
        for truth, h, copies in group:
            bot = ordinary(h["text"])
            n["bot right" if bot == truth else "bot wrong" if bot else "bot repeat"] += 1
            r = Round(int(truth) % 97).hear(h["text"], lambda: [*copies, *(c["text"] for c in h["cands"])])
            a = r["action"]
            offered = a == "pair" and truth in [put(r["number"], r["pair"], o) for o in r["options"]] or a == "whole" and r["number"] == truth
            n[("saved right" if r["number"] == truth else "saved wrong") if a == "saved" else "asks, right offered" if offered else "asks, right not offered" if a in ("pair", "whole") else "repeat"] += 1
        out[name] = dict(n)
    return out


def check():
    global LOG
    import itertools
    import tempfile
    from yaqin_voice import LINES
    N, BAD = "4107799083016667", "4107769083016667"
    assert fits(N) and not fits(BAD) and not fits(N[:-2])
    assert all(fits(n) and not luhn_ok(n) for n in (new_number(random.Random(i)) for i in range(200)))
    # corrections, in the middle of the number or as an answer
    assert apply("41 07 76 90 83 01 66 67 لا ماشي 76، 79") == [N]
    assert apply("41 07 76 لا ماشي 76، 79، 90 83 01 66 67") == [N]  # then the rest of the number
    assert apply("41 07 76 لا، 79 90 83 01 66 67") == [N]  # no old value: the last pair said
    assert apply("41 07 لا لا من اللول 41 07 79 90 83 01 66 67") == [N] == apply("41 07 76 عاود 41 07 79 90 83 01 66 67")
    assert apply("41 07 79 ماشي 76 90 83 01 66 67") == [N] == apply("41 07 76 ماشي 76، 79 90 83 01 66 67")
    assert apply("41 07 76 90 83 01 66 67 لا ماشي 7690 7990") == [N]  # said as groups of 4
    assert apply("79 ماشي 76", BAD) == [N] == apply("79", BAD, 2) == apply("لا، ماشي 76، 79", BAD) == apply("لا 79", BAD, 2) == apply("79، 79", BAD, 2)
    assert len(apply("لا ماشي 76، 79", "7607769083016667")) == 2  # 76 twice: both, the key decides
    assert apply("79 ولا 76") == ["7976"] and apply(N, BAD, 2) == [N] == apply("لا، " + " ".join(pairs(N)), BAD)
    assert known("41 07 لا ماشي 76، 79") and known("ستة وسبعين") and not known("علاش بغيتي الرقم")
    # rounds without the model
    good, bad, none = " ".join(pairs(N)), " ".join(pairs(BAD)), lambda: []
    r = Round()
    a = r.hear(bad, lambda: [good])
    assert (a["action"], a["pair"], set(a["options"])) == ("pair", 2, {"79", "76"})
    assert r.hear("76", none)["action"] == "repeat" and r.hear(good, None)["action"] == "saved"  # the key refuses 76, and 79 isn't offered twice
    r = Round()
    r.hear(bad, lambda: [good])
    assert r.hear("79", None)["number"] == N
    r = Round()
    r.hear(bad, lambda: [good])
    assert r.hear("76", lambda: ["79", "76"])["action"] == "pair" and r.questions == 2  # maybe misheard: the right pair isn't thrown away
    assert Round().hear(good, None)["action"] == "saved"  # a clear reading waits for nothing
    r = Round()
    assert r.hear("", none)["action"] == "nothing" and r.questions == 0
    r = Round()
    assert [r.hear("12 34", none)["action"] for _ in range(4)] == ["repeat"] * 3 + ["give up"]
    r = Round()
    assert r.hear("41 07 79", lambda: [good])["action"] == "whole" and r.hear("اه", lambda: ["لا"])["action"] == "whole" and r.hear("اه", none)["number"] == N
    r = Round()
    r.hear("41 07 79", lambda: [good])
    assert r.hear("لا", none)["action"] == "repeat"
    # with the model
    move, asked = {"act": "correct", "place": 3, "new": "79"}, []
    reader = lambda m: lambda *a: asked.append(a) or m
    assert Round(read=reader(move)).hear(good, None)["action"] == "saved" and not asked  # a good number never waits for it
    r = Round(read=reader(move))
    assert r.hear(bad, none)["action"] == "repeat" and r.hear("سمح ليا ديك 76 راه 79", none)["number"] == N and asked[0][1:] == (BAD, "say the number again")
    n = len(asked)
    assert Round(read=reader(move)).hear("راه " + bad, none)["action"] == "repeat" and len(asked) == n
    r = Round(read=reader({"act": "question", "reply": "why"}))
    assert [r.hear("علاش بغيتي الرقم", none)["action"] for _ in range(4)] == ["answer"] * 3 + ["repeat"] and r.questions == 1

    def broken(*a):
        raise TimeoutError
    from contextlib import redirect_stdout
    from io import StringIO
    with redirect_stdout(StringIO()):
        assert Round(read=broken).hear("علاش بغيتي الرقم", none)["action"] == "repeat"
    # whatever is said and whatever the model answers: nothing is saved without its key, and no repair without a question
    SAID = ["", "اه", "لا", "79", bad, "41 07 79", "واش هادا هو الرقم", "عاود", "لا ماشي 76، 79"]
    for texts in itertools.product(SAID, repeat=3):
        for m in ({"act": "yes"}, {"act": "correct", "place": 3, "new": "79"}, {"act": "restart"}):
            r = Round(read=reader(m))
            for t in texts:
                if r.end is None:
                    before, a = r.questions, r.hear(t, lambda: [good])
                    r.last = say(a, ["yallah"])
                    assert all(x in LINES for x in r.last)
                    assert r.end != "saved" or fits(r.number) and before, texts
    # a whole turn with false models
    mine = LOG
    said = {"text": bad, "cands": [], "copies": [good, bad, bad]}

    def use(name, method, *a):
        if method == "run":
            return [{"text": said["text"], "cands": said["cands"], "confidence": 0.9, "seconds": 0.1}]
        if method == "listen_again":
            return {"texts": dict(zip(COPIES, said["copies"])), "seconds": 0.1}
        return {"moves": ['{"act":"question","reply":"why"}'] * len(a[0]), "seconds": 0.1}
    with tempfile.TemporaryDirectory() as tmp:
        LOG = Path(tmp) / "rounds.jsonl"
        g, steps = Game(N), []
        turn(g, b"", use, steps.append)
        assert [s["step"] for s in steps] == ["heard", "listens", "decided"] and steps[-1]["say"] == ["76", "wla", "79"] and steps[-1]["truth"] is None and g.bot == BAD
        said.update(text="علاش بغيتي الرقم", copies=["علاش بغيتي الرقم"] * 3)
        turn(g, b"", use, steps.append)
        assert steps[-2]["step"] == "thought" and steps[-1]["say"] == ["num_why", "76", "wla", "79"] and not LOG.exists()
        said.update(text="79")
        turn(g, b"", use, steps.append)
        assert steps[-1]["right"] and results()["right"] == 1 == results()["bot_wrong"] and not re.search("[؀-ۿ]", LOG.read_text(encoding="utf-8"))
        g = Game(BAD[:-2] + "00")  # they read another number than the one on the screen, and its key fits
        said.update(text=good)
        turn(g, b"", use, steps.append)
        misread(g.id, True)
        s = results()
        assert not steps[-1]["right"] and (s["rounds"], s["wrong"], s["wrong_silent"], s["misread"]) == (2, 1, 1, 1)
    LOG = mine


if __name__ == "__main__":
    if sys.argv[1:] == ["replay"]:
        for name, n in replay().items():
            print(name, n)
    else:
        check()
        print("ok")
