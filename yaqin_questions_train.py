"""Teaches Yaqin's model the 33 kinds of question people ask during the call (yaqin_model.QUESTIONS).

    python -X utf8 build/yaqin_questions_train.py write     # Gemma and Qwen write the questions, each reads the other's blind -> out/yaqin/questions/said.jsonl
    python -X utf8 build/yaqin_questions_train.py sort      # Qwen reads real answers of the call training: which are a question, which are none? -> sorted.jsonl
    python -X utf8 build/yaqin_questions_train.py train     # "ask": a small part on top of the final model "cal", on the private Modal volume. Then the scores
    python -X utf8 build/yaqin_questions_train.py           # self-check, no GPU

"cal" itself does not change: it still decides alone what an answer about the payment means.
The test sentences (yaqin_questions_test.SAID) never enter the training.
"""
import collections
import json
import random
import re
import sys

from yaqin_model import QUESTIONS, question_prompt
from yaqin_questions_test import SAID, answers, read, save
from yaqin_train import HERE as BUILD
from yaqin_train import H100_PER_S, OUT, SEED, SPOKEN, STYLES, app, learn, lines, mishear, mistakes, row, talk

NAME = "ask"
WHAT = {  # topic -> what the writers are asked for, when the short name is not enough
    "card": "they ask which of their cards it is, or ask for its number or its last digits", "in_hand": "the card is still with them, so they ask how anybody could pay with it",
    "stolen_how": "they ask how someone could get the details of their card or enter their account", "lost": "they say that their card is lost or was stolen",
    "new_card": "they ask how to get a new card, when it comes, or what it costs", "reuse": "they ask what blocking the card means, and if it can be used again later",
    "wants_code": "they ask the assistant if it wants their secret code, or if they must read their card number", "code": "they say that a code just arrived on their phone, and ask what to do with it",
    "gave_code": "they admit that they already gave their code or their card details to somebody, or typed them on a website", "link": "they received a message with a link and ask if they must open it",
    "source": "they ask where the assistant got their phone number", "name": "they test the assistant: what is my name, who am I", "human": "they ask to be put through to a real person, an employee",
    "busy": "they can't talk now (work, driving, a meeting...), call back later", "record": "they ask if the call or their voice is recorded",
    "details": "they ask for the name of the shop or website, or the day and hour of the payment", "why_held": "they ask why this payment was stopped or looks strange",
    "money_left": "they ask if the money already left their account or is still there", "others": "they ask if there are other strange payments besides this one", "who_did": "they ask who the person is that made this payment, the thief",
    "hurry": "they are in a hurry and order the assistant to let the payment through right now", "what_to_say": "they ask what they must answer so that the payment goes through",
    "refund": "they ask to get back the money that was stolen, and when", "police": "they ask if they must go to the police, or how to file a complaint",
    "told_to": "they say that somebody from the bank, the police or an office asked them to make this payment", "balance": "they ask how much money they have in their account",
    "safe": "they ask if they should take out their money or move it to another account, to protect it", "french": "they ask to speak French, Tamazight or another language, or say they don't understand Darija",
    "hello": "only greetings: hello, how are you, how is the family", "other": "they ask about something else at the bank or in life: a loan, opening hours, a new account, the weather",
}
READ = "A bank's phone assistant called a customer in Morocco about a strange payment. The customer says something in Darija. Which one is it? Answer with its number only.\n" + "\n".join(
    f"{i}: {QUESTIONS[t]}" for i, t in enumerate(QUESTIONS, 1)) + "\n0: none of these"
key = lambda text: re.sub(r"[\W_]", "", text)
TESTS = {key(s) for xs in SAID.values() for _, s in xs} | {key(r["said"]) for r in answers()}


def topic(answer: str) -> str:
    n, names = re.match(r"\D*(\d+)", answer), ["none", *QUESTIONS]
    return names[int(n[1])] if n and int(n[1]) < len(names) else ""


def write():
    asks = [(t, style) for t in WHAT for style in STYLES]
    chats = [[{"role": "system", "content": SPOKEN}, {"role": "user", "content": f"A bank's phone assistant calls a customer about a strange payment. In the middle of the call the customer says something else.\n"
              f"What it is: {WHAT[t]}.\nStyle: {style}.\nWrite 12 things the customer could say, one per line, as different from each other as possible: other words, other details. "
              "A stranger who reads only this sentence must understand the same thing."}] for t, style in asks]
    both, seen, rows, spent = ("gemma", "qwen"), set(TESTS), [], 0
    with app.run():
        wrote = list(talk.starmap([(m, chats, 1.0, 1000) for m in both]))
        said = []
        for w in wrote:
            said.append([])
            for (t, _), text in zip(asks, w["texts"], strict=True):
                for l in lines(text):
                    if key(l) not in seen:
                        seen.add(key(l))
                        said[-1].append({"topic": t, "text": l})
        judged = list(talk.starmap([(m, [[{"role": "system", "content": READ}, {"role": "user", "content": x["text"]}] for x in xs], 0.0, 8) for m, xs in zip(reversed(both), said)]))
    for m, xs, j in zip(both, said, judged):
        for x, a in zip(xs, j["texts"], strict=True):
            rows.append({**x, "by": m, "read": topic(a)})
    save("said", rows)
    kept = collections.Counter(r["topic"] for r in rows if r["read"] == r["topic"])
    print("kept", sum(kept.values()), dict(kept), "| $", round(sum(x["seconds"] for x in wrote + judged) * H100_PER_S, 2))


def sort():
    """who, prove and what: 600 of each. Other answers to Yaqin: 2,500, to be "none"."""
    rng, by = random.Random(SEED), collections.defaultdict(dict)
    for r in map(json.loads, (OUT / "train.jsonl").open(encoding="utf-8")):
        if r["kind"] == "call" and r["act"] not in ("not_me", "told_bank"):  # these two can also be "my card was stolen" or "the bank told me to"
            text = r["messages"][1]["content"].split("Customer: ")[1].split("\n\n")[0]
            by[r["act"] if r["act"] in ("who", "prove", "what") else "none"][key(text)] = text
    xs = [{"topic": t, "text": x} for t, texts in by.items() for x in rng.sample(sorted(texts.values()), min(len(texts), 2500 if t == "none" else 600))]
    with app.run():
        got = talk.remote("qwen", [[{"role": "system", "content": READ}, {"role": "user", "content": x["text"]}] for x in xs], 0.0, 8)
    rows = [{**x, "read": topic(a)} for x, a in zip(xs, got["texts"], strict=True)]
    save("sorted", rows)
    print(collections.Counter((r["topic"], r["read"] == r["topic"]) for r in rows), "| $", round(got["seconds"] * H100_PER_S, 2))


def build(said: list[dict], heard: list[dict]) -> list[dict]:
    """Each question with 3 lists of 11 topics, in a new order each time: its letter once, "none" twice. An answer to Yaqin: always "none"."""
    rng, table, out = random.Random(SEED), mistakes(heard), []
    for r in said:
        if r["read"] == r["topic"] and key(r["text"]) not in TESTS:
            text, topics = mishear(r["text"], table, rng) if rng.random() < 0.5 else r["text"], rng.sample(list(QUESTIONS), 33)
            for i in range(0, 11 if r["topic"] == "none" else 33, 11):
                part = topics[i:i + 11]
                out.append(row(question_prompt(text, part), "ABCDEFGHIJK"[part.index(r["topic"])] if r["topic"] in part else "O", kind="ask", topic=r["topic"]))
    return out


def train():
    rows = build(read("said") + read("sorted"), [json.loads(l) for l in (BUILD / "out" / "mistakes.jsonl").open(encoding="utf-8")])
    print(len(rows), "rows", dict(collections.Counter(r["messages"][2]["content"] for r in rows)), flush=True)
    with app.run():
        r = learn.remote(NAME, rows, [], start="cal", lr=5e-5, epochs=1)
    print("loss", r["loss"][::5], "| training", r["train_s"], "s, all", r["all_s"], "s, $", round(r["all_s"] * H100_PER_S, 2))


if __name__ == "__main__":
    assert set(WHAT) | {"who", "prove", "what"} == set(QUESTIONS) and topic(" 0") == "none" and topic("3: x") == "what" and topic("99") == topic("?") == ""
    got = build([{"topic": t, "text": x, "read": r} for t, x, r in (("card", "الكارط اللي عندي فيها شنو من رقم", "card"), ("card", SAID["card"][0][1], "card"), ("card", "سلام", "hello"), ("none", "اه ديالي", "none"))], [])
    assert len(got) == 4 and sorted(r["messages"][2]["content"] == "O" for r in got) == [False, True, True, True]  # the test sentence and the misread one are out
    print("ok")
    if len(sys.argv) > 1:
        {"write": write, "sort": sort, "train": train}[sys.argv[1]]()
