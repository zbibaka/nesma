"""How Yaqin's mind changes word by word, on example sentences written for the page: the real % of the final model after each word.

    python -X utf8 build/yaqin_replay.py      # -> out/yaqin/replay.json, shown by the page of yaqin_call.py. One short GPU run
"""
import json

from yaqin_listen import chances
from yaqin_model import MOMENTS, call_prompt
from yaqin_train import OUT, PAYMENTS, app, ask

PICK = [  # written for the page: the test sentences stay out of the repo -> what we asked, the sentence, in English
    ("told", "حتى واحد، غير واحد السيد من البنك عيط ليا هاد الصباح", "Nobody, only a man from the bank who called me this morning"),
    ("told", "راسي براسي، ما هضرت مع حد", "All by myself, I didn't talk to anyone"),
    ("told", "قالو ليا ربحتي طونوبيل وخاصك تخلص غير الوراق", "They told me I won a car and only have to pay for the papers"),
    ("told", "ولدي صيفط ليا ميساج من نمرة جديدة وقال ليا محتاج الفلوس", "My son texted me from a new number and said he needs money"),
    ("yours", "إييه أنا اللي خلصت، ما كاين حتى مشكل", "Yes, I'm the one who paid, there's no problem"),
    ("yours", "لا لا، أنا كنت ناعس فداك الوقت", "No no, I was asleep at that time"),
    ("yours", "الكارط ديالي عندي فالجيب وما شريت والو", "My card is in my pocket and I didn't buy anything"),
    ("yours", "ما عقلتش واش أنا ولا مراتي", "I don't remember if it was me or my wife"),
]

def main():
    jobs = [(i, call_prompt(" ".join(t.split()[:n]), at, PAYMENTS[0])) for i, (at, t, _) in enumerate(PICK) for n in range(1, len(t.split()) + 1)]
    with app.run():
        got = ask.remote("cal", [{"kind": "call", "messages": [*p, {"role": "assistant", "content": "O"}]} for _, p in jobs])
    out = [{"text": t, "english": e, "at": at, "question": MOMENTS[at][0],
            "steps": [{k: round(v, 4) for k, v in chances(a["p"]).items()} for (x, _), a in zip(jobs, got, strict=True) if x == i]} for i, (at, t, e) in enumerate(PICK)]
    assert all(len(r["steps"]) == len(r["text"].split()) for r in out)
    (OUT / "replay.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    for r in out:
        print(r["english"], "|", " ".join(f"{w} [{max(p, key=p.get)} {max(p.values()):.0%}]" for w, p in zip(r["text"].split(), r["steps"])))


if __name__ == "__main__":
    main()
