"""Can Yaqin trust what it heard? If not, the answer is "unclear": it asks again, and the payment stays held.

Four checks. The limits were set on robot voices with people talking behind and on real DODa clips (yaqin_listen_test.py), never on the owner's voice test:
1. Misheard: Sirocco also listens to a slower, a slightly slower and a faster copy (listen_again.COPIES). All 4 must mean the same thing.
2. Not sure: the model must be at least 70% sure.
3. Dropped words: sound with no word written for it. "Nobody... only the man from the bank" must not become "nobody". Only for the answers that can release money.
4. The words say the opposite: "it was me" from a sentence with a "no" or a question in it, "nobody" from one that names the bank, a prize... Also only for those answers.

It can't catch a sentence Sirocco hears wrong the same way 4 times. Run this file to self-check.
"""
import math
import subprocess
from array import array

from number_fixer import norm
from yaqin_model import LETTERS, TEMPERATURE, question_chances

SURE = 0.7
SURE_ASK = 0.7  # the question step, same limit: 0.6 gave 8 more wrong answers on the robot voices for 2 more questions understood
RELEASE = {"me", "alone"}
NAME = {v: k for k, v in LETTERS.items()}
NO = {"لا", "ماشي", "مشي", "نو", "نون", "نونو", "ابدا"}
ASK = {"علاش", "كيفاش", "شكون", "واش", "امتي", "فوقاش", "شنو", "اشنو", "اشمن", "شحال", "فين", "منين"}
SOMEBODY = ("بنك", "بوليس", "جدارم", "جائز", "ربحت", "خدم", "فيزا", "ولد", "بنت", "مرات", "راجل", "خويا", "ختي", "صاحب", "صحاب", "عيط", "السيد")


def levels(wav: bytes) -> list[int]:
    """Loudness of each 20 ms of a clip, in dB."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", "8000", "-f", "s16le", "pipe:1"], input=wav, capture_output=True, check=True, timeout=30).stdout
    a = array("h", raw)
    return [round(10 * math.log10(sum(x * x for x in a[i:i + 160]) / 160 / 32768 ** 2 + 1e-9)) for i in range(0, len(a) - 159, 160)]


def dropped(loudness: list[int], words: list[dict]) -> bool:
    """At least 0.2 s of sound, 16 dB above the quiet parts, more than 0.3 s away from any written word."""
    quiet = sorted(x for x in loudness if x > -80)  # below: digital silence, not a room
    if not quiet:
        return False
    limit = quiet[len(quiet) // 10] + 16
    # shortcut: with no pause at all in the clip there is no quiet part to compare with, use a real speech detector if that happens
    return sum(x > limit and not any(w["start"] - 0.3 <= i / 50 <= w["end"] + 0.3 for w in words) for i, x in enumerate(loudness)) >= 10


def same(act: str) -> str:
    return "told" if act.startswith("told_") else act  # whoever told them, the payment is held


def opposite(act: str, text: str) -> str:
    """The word that goes against an answer that can release money, or ""."""
    said = norm(text).split()
    said = [w for i, w in enumerate(said) if not (w in NO and said[i + 1:i + 2] and said[i + 1].startswith("مشكل"))]  # "machi mochkil" is no refusal
    if act == "me":
        return next((w for w in said if w in NO | ASK), "")
    return next((w for w in said if any(x in w for x in SOMEBODY)), "") if act == "alone" else ""


def chances(p: dict) -> dict:
    """The model's % for each letter -> an honest % for each meaning."""
    p = {NAME[k]: v ** (1 / TEMPERATURE) for k, v in p.items()}
    return {k: v / sum(p.values()) for k, v in p.items()}


def checks(answers: list[dict], loudness: list[int], words: list[dict], text: str) -> dict:
    """answers: the model's % for each letter, from Sirocco's first listen, then from each copy. loudness, words, text: of the first listen."""
    acts, p = [NAME[max(a, key=a.get)] for a in answers], chances(answers[0])
    act, sure = acts[0], sum(v for k, v in p.items() if same(k) == same(acts[0]))
    release = act in RELEASE
    return {"act": act, "sure": sure, "acts": acts, "word": opposite(act, text), "ok": {
        "agree": len(acts) == 4 and len(set(map(same, acts))) == 1, "sure": sure >= SURE,  # fewer than 4: a listen failed
        "whole": not dropped(loudness, words) if release else None, "words": not opposite(act, text) if release else None}}  # None: not needed, the payment stays held


def call_act(*heard) -> str:
    c = checks(*heard)
    return "unclear" if False in c["ok"].values() else c["act"]


MAYBE = {"who", "prove", "what", "unclear", "unsure"} | RELEASE  # is it one of the questions of yaqin_model.QUESTIONS? Also asked before an answer that could release money, where it can only object: "I lost my card" was once read as "it was me"


def question(lists: list[list[dict]]) -> dict[str, float]:
    """lists: for each listen, what the model "ask" gave for the 3 lists. -> % for each topic and "none", the mean of the listens."""
    each = [question_chances(x) for x in lists]
    return {t: sum(p[t] for p in each) / len(each) for t in each[0]}


def final_act(act: str, first: str, topics: dict[str, float]) -> str:
    """act: what the checks left ("unclear" if they failed). first: the first reading. topics: from question(). Never an answer that can release money, unless it was already there."""
    if act not in MAYBE and first not in MAYBE:
        return act
    top = max(topics, key=topics.get)
    if topics[top] < SURE_ASK:
        return "unclear" if act == "prove" else act  # "prove" ends the call: not on a doubt
    if act in RELEASE and top != "none":
        return "unclear"  # one reading says "it was me", the other says it's a question: ask again
    return act if top == "none" else top if top in ("who", "prove", "what") else f"ask_{top}"


def number_move(moves: list[dict]) -> dict:
    """moves: what check_move gave for the first listen, then for each copy."""
    return moves[0] if len(moves) == 4 and all(m == moves[0] for m in moves) else {"act": "unclear"}


if __name__ == "__main__":
    word = lambda a, b: {"word": "x", "start": a, "end": b}
    clip = [-60] * 25 + [-20] * 50 + [-60] * 25 + [-30] * 40 + [-60] * 10  # speech from 0.5 to 1.5 s, then quieter from 2.0 to 2.8 s
    assert dropped(clip, [word(0.5, 1.5)]) and not dropped(clip, [word(0.5, 1.5), word(2.0, 2.8)]) and dropped(clip, [])
    assert not dropped([], []) and not dropped([-90] * 100, []) and not dropped([-60] * 100, [])
    NOBODY, BANK, FAMILY, ME = {"I": 0.98, "J": 0.02}, {"I": 0.02, "J": 0.98}, {"I": 0.02, "M": 0.98}, {"A": 0.98, "B": 0.02}
    both = [word(0.5, 1.5), word(2.0, 2.8)]
    assert call_act([NOBODY] * 4, clip, both, "") == "alone" and call_act([ME] * 4, clip, both, "") == "me"
    assert call_act([NOBODY] * 4, clip, both[:1], "") == "unclear" == call_act([ME] * 4, clip, both[:1], "")  # the end was not written
    assert call_act([BANK] * 4, clip, both[:1], "") == "told_bank"  # held anyway: no need to ask
    assert call_act([NOBODY, NOBODY, BANK, NOBODY], clip, both, "") == "unclear" and call_act([BANK, FAMILY, BANK, BANK], clip, both, "") == "told_bank"
    assert call_act([{"I": 0.6, "J": 0.4}] * 4, clip, both, "") == "unclear" and call_act([{"J": 0.5, "M": 0.5}] * 4, clip, both, "") == "told_bank"
    assert call_act([NOBODY] * 3, clip, both, "") == "unclear"
    assert opposite("me", "لا لا راه أنا") and opposite("me", "ديال أمتى هادي") and not opposite("me", "اه انا، ماشي مشكل") and not opposite("not_me", "لا")
    assert opposite("alone", "حتى واحد غير السيد ديال البنك") and not opposite("alone", "لا، حتى واحد") and not opposite("alone", "بوحدي أسيدي") and call_act([ME] * 4, clip, both, "لا") == "unclear"
    sure = lambda i: [{**dict.fromkeys("ABCDEFGHIJK", 0.001), "O": 0.01, **({"ABCDEFGHIJK"[i % 11]: 0.98} if g == i // 11 else {"O": 0.98})} for g in range(3)]
    card, none = question([sure(3)] * 4), question([sure(99)] * 4)
    assert final_act("prove", "prove", card) == final_act("unclear", "me", card) == "ask_card" and final_act("prove", "prove", none) == "prove" and final_act("me", "me", none) == "me" and final_act("me", "me", card) == final_act("alone", "alone", card) == "unclear"
    assert final_act("not_me", "not_me", card) == "not_me" and final_act("alone", "alone", question([sure(3), sure(20), sure(99), sure(8)])) == "alone"
    assert final_act("prove", "prove", question([sure(3), sure(20), sure(99), sure(8)])) == "unclear" and final_act("unclear", "me", none) == "unclear"
    fix, yes = {"act": "correct", "place": 3, "new": "79"}, {"act": "yes"}
    assert number_move([fix] * 4) == fix and number_move([fix, fix, yes, fix]) == {"act": "unclear"} == number_move([yes] * 3)
    print("ok")
