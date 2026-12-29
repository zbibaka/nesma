"""One page with all of Yaqin's results, from the saved score files. Rerun after each training.

    python -X utf8 build/yaqin_page.py [model name, default cal]     # -> dashboard/yaqin.html
"""
import collections
import json
import sys
from html import escape
from pathlib import Path

import yaqin_train as y
from yaqin_model import TEMPERATURE
from yaqin_voice_test import SITUATIONS

NAME = sys.argv[1] if len(sys.argv) > 1 else "cal"
STEPS = [("base", "Before any training"), ("sft1", "1st training: 21,068 rows"), ("sft2", "2nd: 28,029 rows, more varied Darija"), ("v3a", "3rd: 31,348 rows, the missing situations added"),
         ("v3b", "3rd, learns more slowly"), ("v3c", "3rd, reads the data once"), ("v3d", "3rd, short answers seen 3 times"), ("blend", "The four 3rd versions blended into one"),
         ("g3a", "3rd + GRPO"), ("cal", "Blend + calibration")]
HANDS = ("hand", "hand2", "hand3")
ASKED = {"yours": "Is this payment yours?", "told": "Who told you to pay it?", "block": "Block the card too?"}
MEANS = {"me": "It was me", "not_me": "It wasn't me", "unsure": "Not sure", "yes": "Yes", "no": "No", "who": "Asks who is calling",
         "prove": "Doubts it's the bank", "what": "Asks which payment, or to repeat", "alone": "Nobody told me", "told_bank": "“The bank” or police told me",
         "told_prize": "Paying to get a prize", "told_job": "Paying for a job, visa or investment", "told_family": "Family or friend asked",
         "told_other": "Somebody else told me", "unclear": "Didn't understand"}
LETTER = {v: MEANS[k] for k, v in y.LETTERS.items()}
MOVES = {"yes": "Yes, correct", "no": "No, wrong", "restart": "Start again", "number": "Saying the number", "unclear": "Didn't understand"}
GROUPS = [("“It was me”", {"me"}), ("“It wasn't me”", {"not_me"}), ("“I'm not sure”", {"unsure"}), ("Questions and doubts to Yaqin", {"who", "prove", "what"}),
          ("“Nobody told me”", {"alone"}), ("“Somebody told me to pay”", {a for a in MEANS if a.startswith("told_")}),
          ("Yes / no to blocking the card", {"yes", "no"}), ("Can't be understood", {"unclear"})]


def percent(r: dict) -> float:
    """The % Yaqin gives, after the temperature."""
    p = [v ** (1 / TEMPERATURE) for v in r["p"].values()]
    return max(p) / sum(p)


def move(text: str) -> str:
    try:
        m = json.loads(text.strip("`json \n"))
        if m["act"] == "correct":
            return f"Change pair {m['place']} to {m['new']}"
        return "Asks: " + m["reply"] if m["act"] == "question" else MOVES[m["act"]]
    except (ValueError, KeyError, TypeError):
        return "Broken answer"


def words(r: dict, key: str) -> str:
    return move(r[key]) if r["kind"] == "number" else LETTER[r[key]]


def said(r: dict) -> str:
    return r["said"].split("Customer: ")[-1].split("Caller: ")[-1].split("\n")[0]


def bar(label: str, n: int, of: int, cls: str, note: str = "") -> str:
    p = 100 * n / of
    return (f'<div class="bar" title="{escape(label)}: {n} of {of}"><span class="who">{escape(label)}</span><span class="track"><i class="{cls}" style="width:{p:.1f}%"></i></span>'
            f'<b>{p:.0f}%</b><span class="of">{n} of {of}{note}</span></div>')


def count(rows: list[dict], test=lambda r: True) -> tuple[int, int]:
    xs = [r for r in rows if test(r)]
    return sum(map(y.right, xs)), len(xs)


def pair(title: str, before: list[dict], after: list[dict], test) -> str:
    return f"<h3>{title}</h3>" + bar("Before training", *count(before, test), "grey") + bar("After training", *count(after, test), "blue")


def hands(name: str) -> list[dict]:
    return sum((y.read(y.OUT / f"{t}_{name}.jsonl") for t in HANDS), [])


def steps() -> str:
    out = ""
    for n, what in STEPS:
        if not all((y.OUT / f"{t}_{n}.jsonl").exists() for t in HANDS):
            continue
        both = [y.read(y.OUT / f"hand3_{n}.jsonl"), hands(n)]
        cells = ["{} of {}".format(*count(both[0])), *("{} of {}".format(*count(both[1], lambda r: r["kind"] == k)) for k in ("call", "number")),
                 str(sum(int(y.results(both[1])[k].split("/")[0]) for k in ("not mine, read as mine", "somebody told me, read as nobody", "wrong pair changed")))]
        out += f'<tr{" class=now" if n == NAME else ""}><td>{what}{" ← the one we keep" if n == NAME else ""}</td>' + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
    return out


def voice() -> tuple[str, str]:
    """The voice test: its card, and the table of its 40 answers (local page only, never published)."""
    f = y.OUT / "voice" / "answers.jsonl"
    if not f.exists():
        return '<div class="card">Real voice<b>Not tested</b></div>', ""
    got = y.read(f)
    (n, of), calls = count(got), [r for r in got if r["kind"] == "call"]
    very = [r for r in calls if percent(r) > 0.9]
    trs = "".join(
        f'<tr><td>{escape(s)}</td><td><span lang="ar" dir="rtl">{escape(said(r))}</span></td><td>{escape(words(r, "answer"))}{f"<small>{100 * percent(r):.0f}% sure</small>" if "p" in r else ""}</td>'
        f'<td class="{"ok" if y.right(r) else "bad"}">{"✓ Right" if y.right(r) else "✗ Wrong"}</td></tr>' for r, (_, _, _, s) in zip(got, SITUATIONS, strict=True))
    return (f'<div class="card">Your real voice<b>{100 * n / of:.0f}%</b><span class="soft">{n} of {of}, spoken, heard by Sirocco</span></div>',
            f'<h2>Your voice test: {n} of {of}</h2><p class="soft">Call replies {"{} of {}".format(*count(calls))}, number sentences {"{} of {}".format(*count(got, lambda r: r["kind"] == "number"))}. '
            f'When above 90% sure on the call: right {sum(map(y.right, very))} of {len(very)}. One speaker, 40 sentences: a small test, but the only one with a real voice.</p>'
            '<p class="soft">With the new listening check (not in the table below): 28 understood, 12 asked again, 0 wrong.</p>'
            f'<div class="wrap"><table><tr><th>Your situation</th><th>What Sirocco heard</th><th>What Yaqin understood</th><th></th></tr>{trs}</table></div>')


def page() -> str:
    card, heard = voice()
    hand0, hand1 = hands("base"), hands(NAME)
    held = [r for r in hand1 if r["kind"] == "call" and not y.right(r) and r["act"].startswith("told_") and LETTER[r["answer"]] in {MEANS[a] for a in MEANS if a.startswith("told_")}]
    made = collections.Counter(r["kind"] for r in y.read(y.OUT / "train.jsonl"))
    dev0, dev1 = (y.read(y.OUT / f"score_{n}.jsonl") for n in ("base", NAME))
    kind = lambda k: lambda r: r["kind"] == k
    assert [r["said"] for r in hand0] == [r["said"] for r in hand1] and [r["said"] for r in dev0] == [r["said"] for r in dev1]
    call, num = count(hand1, kind("call")), count(hand1, kind("number"))
    calls = [r for r in hand1 if r["kind"] == "call"]
    sure = 100 * sum(map(percent, calls)) / len(calls)
    very = [r for r in calls if percent(r) > 0.9]
    risk = lambda rows: [y.results(rows)[k] for k in ("not mine, read as mine", "somebody told me, read as nobody", "wrong pair changed")]
    risks = "".join(f"<tr><td>{t}</td>" + "".join(f"<td>{v.replace('/', ' of ')}</td>" for v in vs) + "</tr>"
                    for t, *vs in zip(("Said “it wasn't me”, Yaqin heard “it was me”", "Said “somebody told me”, Yaqin heard “nobody”", "Changed the wrong pair of digits"),
                                      risk(hand0), risk(hand1), risk(dev0), risk(dev1)))
    groups = "".join(f"<tr><td>{g}</td>" + "".join("<td>{} of {}</td>".format(*count(rows, lambda r: r["kind"] == "call" and r["act"] in acts)) for rows in (hand0, hand1, dev1)) + "</tr>" for g, acts in GROUPS)
    rows = "".join(
        f'<tr data-k="{b["kind"]}" data-ok="{int(y.right(b))}"><td><span class="q">{escape(ASKED[b["at"]] if b["kind"] == "call" else b["said"].split(chr(10))[1].replace("Yaqin asked: ", "").capitalize())}</span>'
        f'<span lang="ar" dir="rtl">{escape(said(b))}</span></td><td>{escape(words(b, "truth"))}</td><td>{escape(words(a, "answer"))}</td><td>{escape(words(b, "answer"))}'
        f'{f"<small>{100 * percent(b):.0f}% sure</small>" if "p" in b else ""}</td><td class="{"ok" if y.right(b) else "bad"}">{"✓ Right" if y.right(b) else "✗ Wrong"}</td></tr>' for a, b in zip(hand0, hand1))
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Yaqin results</title><style>
:root{{--bg:#f9f9f9;--card:#fff;--ink:#191919;--soft:#666;--line:#e7e7e7;--blue:#257de0;--grey:#a3a3a3;--ok:#006c10;--bad:#c22f30}}
@media(prefers-color-scheme:dark){{:root{{--bg:#0b0b0b;--card:#191919;--ink:#efefef;--soft:#9c9c9c;--line:#303030;--blue:#338ced;--grey:#7a7a7a;--ok:#53c556;--bad:#eb6263}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,"Segoe UI",sans-serif}}main{{max-width:1000px;margin:auto;padding:32px 20px 64px}}
h1{{font-size:28px;margin:0}}h2{{font-size:20px;margin:40px 0 4px}}h3{{font-size:15px;margin:18px 0 6px}}p{{margin:4px 0 12px;max-width:70ch}}.soft,small,.of,.q,th{{color:var(--soft)}}
.tiles,.two{{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(220px,1fr))}}.two{{grid-template-columns:repeat(auto-fit,minmax(min(100%,430px),1fr))}}.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px}}
.tiles{{margin-top:20px}}.tiles b{{display:block;font-size:34px;line-height:1.2}}.bar{{display:grid;grid-template-columns:118px 1fr 44px 86px;gap:8px;align-items:center;font-size:14px;margin:5px 0}}
.track{{border-left:1px solid var(--soft);height:14px}}.track i{{display:block;height:14px;border-radius:0 4px 4px 0;min-width:2px}}.blue{{background:var(--blue)}}.grey{{background:var(--grey)}}.of{{font-size:13px}}
.wrap{{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:10px}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{text-align:left;padding:9px 12px;border-bottom:1px solid var(--line);vertical-align:top}}tr:last-child td{{border:0}}
th{{font-weight:500}}[dir=rtl]{{display:block;font-size:17px;text-align:right}}tr.now td{{font-weight:600}}small,.q{{display:block;font-size:12px}}.ok{{color:var(--ok);white-space:nowrap}}.bad{{color:var(--bad);font-weight:600;white-space:nowrap}}
button{{font:inherit;font-size:14px;padding:6px 14px;margin:0 6px 10px 0;border:1px solid var(--line);border-radius:99px;background:var(--card);color:var(--ink);cursor:pointer}}button[aria-pressed=true]{{background:var(--ink);color:var(--bg)}}
</style><main><h1>Yaqin results</h1><p class="soft">Model: Qwen3.5-2B, {dict(STEPS)[NAME].lower()}, 29 December 2026. Except for your voice test, the scores are on written sentences made by AI.</p>
<div class="tiles"><div class="card">Understands call replies<b>{100 * call[0] / call[1]:.0f}%</b><span class="soft">{call[0]} of {call[1]}, new style</span></div>
<div class="card">Understands number sentences<b>{100 * num[0] / num[1]:.0f}%</b><span class="soft">{num[0]} of {num[1]}, new style</span></div>
<div class="card">Says it is sure<b>{sure:.0f}%</b><span class="soft">on average, and right {100 * call[0] / call[1]:.0f}%. When above 90% sure: right {sum(map(y.right, very))} of {len(very)}</span></div>
{card}</div>
{heard}
<h2>Every version we trained</h2><p class="soft">Test 3 (118 hard sentences) chose the winner, so its score is a little flattering. Money mistakes: lower is better.</p>
<div class="wrap"><table><tr><th>Version</th><th>Test 3, all</th><th>All 3 tests: call replies</th><th>All 3 tests: number sentences</th><th>Money mistakes</th></tr>{steps()}</table></div>
<p class="soft" style="margin-top:10px">A simple word-counting program trained on the same rows gets 134 of 192 call replies.</p>
<h2>Accuracy, before and after training</h2><p class="soft">The left side is the honest one. The right side uses sentences by the same AI that wrote the training data, so it's too easy.</p>
<div class="two"><div class="card"><strong>New style, {len(hand1)} sentences</strong>{pair("Replies to the scam call", hand0, hand1, kind("call"))}{pair("Number sentences", hand0, hand1, kind("number"))}</div>
<div class="card"><strong>Same style as training, {len(dev1):,} sentences</strong>{pair("Replies to the scam call", dev0, dev1, kind("call"))}{pair("Number sentences", dev0, dev1, kind("number"))}{pair("What a bank question is about", dev0, dev1, kind("topic"))}{pair("Scam call or normal call?", dev0, dev1, kind("scam"))}</div></div>
<h2>Mistakes that could cost money</h2><p class="soft">Lower is better. The model can't release a payment or save a number alone: fixed rules decide.</p>
<div class="wrap"><table><tr><th>Mistake</th><th>New style, before</th><th>New style, after</th><th>Same style, before</th><th>Same style, after</th></tr>{risks}</table></div>
<h2>Where it's strong and weak on the call</h2><p class="soft">In {len(held)} of the mistakes below, Yaqin mixed up who told the person to pay (family, job, somebody else). The payment is still held, so these cost nothing.</p><div class="wrap"><table><tr><th>What the person means</th><th>New style, before</th><th>New style, after</th><th>Same style, after</th></tr>{groups}</table></div>
<h2>Every new-style sentence and its answer</h2><div id="f"><button data-f="all" aria-pressed="true">All {len(hand1)}</button><button data-f="bad" aria-pressed="false">Mistakes only ({sum(not y.right(r) for r in hand1)})</button><button data-f="call" aria-pressed="false">Call</button><button data-f="number" aria-pressed="false">Numbers</button></div>
<div class="wrap"><table id="t"><tr><th>Yaqin asked, and the person said</th><th>Right answer</th><th>Before training</th><th>After training</th><th></th></tr>{rows}</table></div>
<h2>What it was trained on: {sum(made.values()):,} rows</h2><div class="wrap"><table><tr><th>Rows</th><th>What they teach</th><th>Where they come from</th></tr>
<tr><td>{made["call"]:,}</td><td>Replies to Yaqin's call</td><td>New Darija sentences written by Gemma</td></tr><tr><td>{made["number"]:,}</td><td>Saying and correcting numbers</td><td>Gemma's phrases, numbers filled in by code</td></tr>
<tr><td>{made["topic"]:,}</td><td>What a bank question is about</td><td>Public English questions, translated to Darija</td></tr><tr><td>{made["scam"]:,}</td><td>Scam call or normal call</td><td>Scams: public English calls, translated. Normal: about half written in Darija</td></tr></table></div>
<h2>Cost so far: about $37</h2><div class="wrap"><table><tr><td>Translating 15,436 rows, with tests</td><td>$7.85</td></tr><tr><td>Writing new Darija sentences, 3 times</td><td>$2.94</td></tr><tr><td>Sirocco listening to 12,614 clips</td><td>$1–2 (estimate)</td></tr><tr><td>First training, with a trial (Modal)</td><td>$2.72</td></tr><tr><td>All later trainings, GRPO, calibration and tests (Hugging Face)</td><td>$22.44</td></tr></table></div>
<h2>Nesma, the public part</h2><p class="soft">Whole number right on JEDDA: 58 real recordings, phone quality, 6 speakers. The rules were improved on these same clips.</p><div class="card">
{bar("Nesma", 52, 58, "blue")}{bar("fihrIA + our fixes", 42, 58, "grey")}{bar("fihrIA alone", 28, 58, "grey")}{bar("Sirocco alone", 5, 58, "grey")}<p class="soft">In 22 of its misses, Sirocco heard the number right but left it as words. Nesma turns words into digits.</p></div>
</main><script>document.querySelectorAll('#f button').forEach(b=>b.onclick=()=>{{document.querySelectorAll('#f button').forEach(x=>x.setAttribute('aria-pressed',x===b));
document.querySelectorAll('#t tr[data-k]').forEach(r=>{{const f=b.dataset.f;r.hidden=!(f==='all'||(f==='bad'?r.dataset.ok==='0':r.dataset.k===f))}})}})</script></html>"""


if __name__ == "__main__":
    out = Path(__file__).parent.parent / "dashboard" / "yaqin.html"
    out.write_text(page(), encoding="utf-8", newline="\n")
    print(out)
