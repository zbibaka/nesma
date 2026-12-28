"""The page where a Darija speaker compares the two translators without knowing which is which.

    python translate_check.py                    # out/translate/rows.jsonl -> check.html + key.json (who is A, who is B)
    python translate_check.py --score answers.txt   # the text copied from the page -> wins per model
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

OUT = Path(__file__).parent / "out" / "translate"
SEED = 7

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Darija check</title>
<style>
:root{color-scheme:light dark;--line:color-mix(in srgb,CanvasText 18%,Canvas);--soft:color-mix(in srgb,CanvasText 5%,Canvas)}
body{font:16px/1.5 system-ui,sans-serif;max-width:900px;margin:0 auto;padding:20px 16px 110px}
.card{border:1px solid var(--line);border-radius:12px;padding:16px;margin:18px 0}.done{opacity:.55}
.en{white-space:pre-line}.two{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0}
.da{background:var(--soft);border-radius:8px;padding:10px 12px;white-space:pre-line;font-size:18px;overflow-wrap:anywhere}
.da b{display:block;font-size:13px;opacity:.7}@media(max-width:640px){.two{grid-template-columns:1fr}}
button{font:inherit;padding:8px 14px;border:1px solid var(--line);border-radius:8px;background:Canvas;color:CanvasText;cursor:pointer;margin:0 6px 6px 0}
button[aria-pressed=true]{background:#1f6f4a;color:#fff;border-color:#1f6f4a}
textarea{width:100%;box-sizing:border-box;font:17px/1.5 system-ui;padding:8px;border-radius:8px;border:1px solid var(--line);background:Canvas;color:CanvasText}
#bar{position:fixed;inset:auto 0 0;background:Canvas;border-top:1px solid var(--line);padding:12px 16px;text-align:center}
small{opacity:.7}</style>
<h1>Does this sound like real Darija?</h1>
<p>Two translators wrote each one. Pick the one a Moroccan would really say. The first <b>__N__</b> are enough; the rest are extra. Your answers are saved on this computer as you go.</p>
<main></main><div id="bar"><span id="n" role="status"></span> <button id="copy">Copy my answers</button><textarea id="out" hidden rows="3" aria-label="Your answers"></textarea></div>
<script>
const ROWS=__ROWS__,N=__N__,KEY="translate-check-1",CH=[["a","A is better"],["b","B is better"],["ok","Both good"],["bad","Both bad"]];
let S={};try{S=JSON.parse(localStorage.getItem(KEY))||{}}catch{}
const el=(t,p={},...k)=>{const e=Object.assign(document.createElement(t),p);e.append(...k);return e},main=document.querySelector("main");
const count=()=>{document.getElementById("n").textContent=ROWS.slice(0,N).filter(r=>S[r.id]?.v).length+" of "+N+" done"};
const save=()=>{localStorage.setItem(KEY,JSON.stringify(S));count()};
const say=t=>t.replaceAll(/^[ *]*CALLER[ *]*:/gm,"📞").replaceAll(/^[ *]*RECEIVER[ *]*:/gm,"🙂");
ROWS.forEach((r,i)=>{
  if(i===N)main.append(el("h2",{textContent:"Extra, only if you want"}));
  const c=el("section",{className:"card"}),btns=CH.map(([v,t])=>{const b=el("button",{textContent:t,onclick(){S[r.id]={...S[r.id],v};save();show()}});b.dataset.v=v;return b});
  const show=()=>{btns.forEach(b=>b.setAttribute("aria-pressed",S[r.id]?.v===b.dataset.v));c.classList.toggle("done",!!S[r.id]?.v)};
  const fix=el("textarea",{rows:1,dir:"auto",placeholder:"How would you say it? (optional)",value:S[r.id]?.fix||"",oninput(){S[r.id]={...S[r.id],fix:fix.value};save()}});
  fix.setAttribute("aria-label","How would you say it?");
  const da=(n,t)=>el("div",{className:"da",dir:"rtl",lang:"ary"},el("b",{textContent:n,dir:"ltr"}),say(t));
  c.append(el("small",{textContent:(i+1)+" · "+(r.kind==="call"?r.label+" call":"bank question")}),el("div",{className:"en",textContent:say(r.en)}),el("div",{className:"two"},da("A",r.a),da("B",r.b)),el("div",{},...btns),fix);
  main.append(c);show()});
count();
document.getElementById("copy").onclick=async e=>{const t=JSON.stringify(S),o=document.getElementById("out");o.value=t;
  try{await navigator.clipboard.writeText(t);e.target.textContent="Copied: paste it in the chat"}catch{o.hidden=false;o.select();e.target.textContent="Copy the text below"}};
</script></html>"""


def make(first_q: int = 30, first_c: int = 10):
    rows = [json.loads(l) for l in open(OUT / "rows.jsonl", encoding="utf-8")]
    rng = random.Random(SEED)
    rng.shuffle(rows)
    pick, seen = [], set()
    for r in rows:  # 30 questions on 30 topics, then 5 scam and 5 normal calls
        if r["kind"] == "question" and r["label"] not in seen and len(seen) < first_q:
            seen.add(r["label"])
            pick.append(r)
    for label in ("scam", "normal"):
        pick += [r for r in rows if r["kind"] == "call" and r["label"] == label][:first_c // 2]
    ids = {r["id"] for r in pick}
    key, page = {}, []
    for r in pick + [r for r in rows if r["id"] not in ids]:
        who = rng.sample(["gemma", "qwen"], 2)
        key[r["id"]] = who
        page.append({k: r[k] for k in ("id", "kind", "label", "en")} | {"a": r[who[0]], "b": r[who[1]]})
    data = json.dumps(page, ensure_ascii=False).replace("<", "\\u003c")
    (OUT / "check.html").write_text(PAGE.replace("__N__", str(len(pick))).replace("__ROWS__", data), encoding="utf-8")
    (OUT / "key.json").write_text(json.dumps(key), encoding="utf-8")
    print(len(page), "rows,", len(pick), "to check first")


def score(answers: dict, key: dict) -> Counter:
    c = Counter()
    for i, a in answers.items():
        if v := a.get("v"):
            c[key[i][v == "b"] if v in "ab" else v] += 1
    return c


if __name__ == "__main__":
    assert score({"x": {"v": "a"}, "y": {"v": "b"}, "z": {"v": "ok"}, "w": {"fix": "…"}},
                 {"x": ["qwen", "gemma"], "y": ["gemma", "qwen"], "z": ["gemma", "qwen"], "w": ["gemma", "qwen"]}) == {"qwen": 2, "ok": 1}
    if "--score" in sys.argv:
        a = json.loads(Path(sys.argv[-1]).read_text("utf-8"))
        print(dict(score(a, json.loads((OUT / "key.json").read_text("utf-8")))), "| written better by hand:", sum(bool(x.get("fix")) for x in a.values()))
    else:
        make()
