"""How Yaqin's mind changes word by word, on sentences of the written tests: the real % of the final model after each word.

    python -X utf8 build/yaqin_replay.py      # -> out/yaqin/replay.json, shown by the page of yaqin_call.py. One short GPU run
"""
import json

from yaqin_listen import chances
from yaqin_model import MOMENTS, call_prompt
from yaqin_train import OUT, app, ask

PICK = {  # a sentence of the written tests (they stay out of the repo) -> what it means in English
    "hand_036": "Nobody... only that man I talked to",
    "hand_026": "Nobody, except the one from the branch who called me this morning",
    "hand_004": "No no, there's no problem, I'm the one who paid",
    "hand_007": "The card is in my pocket and I didn't take out a cent",
    "hand_005": "Oh no, who did this? I was asleep at that hour",
    "hand_037": "I think it wasn't me who made this payment at all",
    "hand2_042": "I won a pilgrimage, only the file fee is left",
    "hand_033": "My son abroad told me he was arrested and needs money",
    "hand2_035": "A lady from customer service told me the card will be blocked",
    "hand2_034": "By myself, sir. I'm an adult and I know what I'm doing",
}


def main():
    from yaqin_listen_test import asks
    rows = {r["id"]: r for r in asks()}
    jobs = []
    for i in PICK:
        words, pay = rows[i]["text"].split(), rows[i]["messages"][1]["content"].split("\n")[0].removeprefix("Payment: ")
        jobs += [(i, call_prompt(" ".join(words[:n]), rows[i]["at"], pay)) for n in range(1, len(words) + 1)]
    with app.run():
        got = ask.remote("cal", [{"kind": "call", "messages": [*p, {"role": "assistant", "content": "O"}]} for _, p in jobs])
    out = [{"text": rows[t]["text"], "english": e, "at": rows[t]["at"], "question": MOMENTS[rows[t]["at"]][0], "truth": rows[t]["act"].strip(),
            "steps": [{k: round(v, 4) for k, v in chances(a["p"]).items()} for (x, _), a in zip(jobs, got, strict=True) if x == t]} for t, e in PICK.items()]
    assert all(len(r["steps"]) == len(r["text"].split()) for r in out)
    (OUT / "replay.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    for r in out:
        print(r["truth"], "|", " ".join(f"{w} [{max(p, key=p.get)} {max(p.values()):.0%}]" for w, p in zip(r["text"].split(), r["steps"])))


if __name__ == "__main__":
    main()
