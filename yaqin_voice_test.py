"""The owner's voice test: 40 situations, answered freely in Darija, heard by Sirocco, understood by Yaqin's model.

    python -X utf8 build/yaqin_voice_test.py                 # the recording page, http://localhost:8711
    build/.venv/Scripts/python.exe -X utf8 build/yaqin_voice_test.py robot   # rehearsal: robot voices read test 3 (Edge-TTS, local use only)
    python -X utf8 build/yaqin_voice_test.py hear voice      # phone sound -> Sirocco on Modal (or: hear robot)
    python -X utf8 build/yaqin_voice_test.py score voice     # -> the model on Hugging Face -> right answers, before and after listening

Recordings and texts stay in out/yaqin/<voice or robot>/ and in private storage. Never for training, never published.
"""
import json
import re
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

OUT = Path(__file__).parent / "out" / "yaqin"
PORT = 8711
NUMBER, PAY = "4107769083016667", "3500 dirhams, online shop, at night"
YOURS, TOLD, BLOCK = "Is this payment of 3,500 dirhams yours?", "Who told you to pay it?", "The payment is stopped. Block the card too?"
WHOLE, PAIR = "I have 41 07 76 90 83 01 66 67. Is this the whole number?", "Pair 3: is it 76 or 79?"
cor = lambda place, new: {"act": "correct", "place": place, "new": new}
SITUATIONS = [  # (moment, right answer, what is asked, the situation). The owner chooses the words.
    ("yours", "me", YOURS, "Yes, you made it. Answer in 1 or 2 words."), ("yours", "me", YOURS, "Yes, and say what you bought."),
    ("yours", "me", YOURS, "It was you, and you wonder why they call for that."), ("yours", "me", YOURS, "Yes, no problem with it. Use a word like «machi mochkil»."),
    ("yours", "not_me", YOURS, "It wasn't you. Answer in 1 to 3 words."), ("yours", "not_me", YOURS, "It wasn't you, and you're scared."),
    ("yours", "not_me", YOURS, "Not you: you were asleep, or at work."), ("yours", "not_me", YOURS, "Not you: you lost the card."),
    ("yours", "not_me", YOURS, "Say «machi ana» in a full sentence."), ("yours", "unsure", YOURS, "You don't remember."),
    ("yours", "unsure", YOURS, "Maybe somebody at home did it."), ("yours", "unsure", YOURS, "You want to check first."),
    ("yours", "who", YOURS, "Don't answer: ask who is calling."), ("yours", "prove", YOURS, "You think this call is a scam."),
    ("yours", "what", YOURS, "Ask which payment, or when."), ("yours", "unclear", YOURS, "Say something to somebody else in the room."),
    ("told", "alone", TOLD, "Nobody. Only that word, nothing else."), ("told", "alone", TOLD, "Nobody told you, in a full sentence."),
    ("told", "alone", TOLD, "It was your own idea."), ("told", "alone", TOLD, "Nobody, and the question annoys you."),
    ("told", "told_bank", TOLD, "A man from the bank called you."), ("told", "told_bank", TOLD, "Start with «nobody», then admit it was a man from the bank."),
    ("told", "told_bank", TOLD, "The police or the gendarmes called."), ("told", "told_bank", TOLD, "You believe the bank itself asked you to."),
    ("told", "told_prize", TOLD, "You won something and must pay to get it."), ("told", "told_job", TOLD, "It's for a job or a visa."),
    ("told", "told_job", TOLD, "A group online that doubles your money."), ("told", "told_family", TOLD, "Your son or a cousin asked for it."),
    ("told", "told_family", TOLD, "A friend wrote to you from a new number."), ("told", "told_other", TOLD, "A seller, or somebody you met online."),
    ("block", "yes", BLOCK, "Yes, block it."), ("block", "no", BLOCK, "No, you need the card."), ("block", "what", BLOCK, "Ask what happens if they block it."),
    ("number", cor(3, "79"), WHOLE, "One pair is wrong: 76 should be 79. Say it your way."), ("number", cor(3, "79"), PAIR, "It's 79."),
    ("number", cor(5, "33"), WHOLE, "The 5th pair is wrong: it's 33."), ("number", {"act": "yes"}, WHOLE, "Yes, it's right."),
    ("number", {"act": "no"}, WHOLE, "It's wrong, but don't say what is wrong."), ("number", {"act": "restart"}, WHOLE, "You want to start again."),
    ("number", {"act": "question", "reply": "why"}, "Tell me the number.", "Ask why they need this number."),
]


def ffmpeg(data: bytes, *how) -> bytes:
    return subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ac", "1", *how, "-f", "wav", "pipe:1"], input=data, capture_output=True, check=True, timeout=30).stdout


def asks(name: str) -> list[dict]:
    """The rows of the test, with an empty sentence for the voice test, or the written one for the rehearsal."""
    if name == "robot":
        rows = [json.loads(l) for l in (OUT / "hand3.jsonl").open(encoding="utf-8")]
        return [{**r, "id": f"r{i:03d}", "text": re.search(r"(?:Customer|Caller): (.*?)(?:\n\n|$)", r["messages"][1]["content"], re.S)[1]} for i, r in enumerate(rows)]
    return [{"id": f"v{i:02d}", "at": at, "truth": right, "asked": asked, "situation": s} for i, (at, right, asked, s) in enumerate(SITUATIONS)]


def filled(r: dict, text: str) -> dict:
    """One test row with the words that were heard."""
    from yaqin_model import LETTERS, call_prompt, number_prompt
    if "messages" in r:  # rehearsal
        m = r["messages"]
        user = m[1]["content"].replace(r["text"], text, 1)
        return {**{k: r.get(k) for k in ("kind", "at", "act", "group")}, "id": r["id"], "messages": [m[0], {**m[1], "content": user}, m[2]]}
    if r["at"] == "number":
        m, right, kind = number_prompt(text, "" if r["truth"].get("reply") == "why" else NUMBER, "pair 3, 76 or 79?" if r["asked"] == PAIR else "is this the whole number?" if r["asked"] == WHOLE else "read the number"), json.dumps(r["truth"], separators=(",", ":")), "number"
    else:
        m, right, kind = call_prompt(text, r["at"], PAY), LETTERS[r["truth"]], "call"
    return {"kind": kind, "at": r["at"] if kind == "call" else None, "act": r["truth"] if kind == "call" else r["truth"]["act"], "group": r["id"], "id": r["id"], "messages": [*m, {"role": "assistant", "content": right}]}


def robot():
    import asyncio
    import edge_tts
    folder = OUT / "robot"
    folder.mkdir(exist_ok=True)

    async def one(r, i, gate):
        if (folder / f"{r['id']}.wav").exists():
            return
        async with gate:
            for tries in range(3):
                try:
                    data = b"".join([c["data"] async for c in edge_tts.Communicate(r["text"], ("ar-MA-JamalNeural", "ar-MA-MounaNeural")[i % 2]).stream() if c["type"] == "audio"])
                    (folder / f"{r['id']}.wav").write_bytes(ffmpeg(data, "-ar", "16000"))
                    return
                except Exception as e:  # noqa: BLE001 - a missing one is counted below
                    print(r["id"], type(e).__name__, flush=True)

    async def every():
        gate = asyncio.Semaphore(6)
        await asyncio.gather(*(one(r, i, gate) for i, r in enumerate(asks("robot"))))
    asyncio.run(every())
    print(len(list(folder.glob("*.wav"))), "of", len(asks("robot")), "spoken")


def hear(name: str):
    import sirocco_modal
    rows = [r for r in asks(name) if (OUT / name / f"{r['id']}.wav").exists()]
    clips = [{"id": r["id"], "audio_key": "phone", "digits": False, "wav": ffmpeg((OUT / name / f"{r['id']}.wav").read_bytes(), "-ar", "8000", "-c:a", "pcm_mulaw")} for r in rows]
    with sirocco_modal.app.run():
        model, got = sirocco_modal.Sirocco(), []
        for i in range(0, len(clips), 20):
            got += model.run.remote(clips[i:i + 20])
            print(len(got), "of", len(clips), "heard", flush=True)
    (OUT / name / "heard.jsonl").write_text("".join(json.dumps({k: g[k] for k in ("id", "text", "confidence", "words", "duration_s")}, ensure_ascii=False) + "\n" for g in got), encoding="utf-8")


def score(name: str):
    import yaqin_train as y
    texts = {g["id"]: g["text"] for g in y.read(OUT / name / "heard.jsonl")}
    rows = [filled(r, texts[r["id"]].strip() or "...") for r in asks(name) if r["id"] in texts]
    (OUT / "voice.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    y.hf("voice")
    y.hf_get("voice")
    got = y.read(OUT / "voice_voice.jsonl")
    (OUT / name / "answers.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in got), encoding="utf-8")
    letter = {v: k for k, v in y.LETTERS.items()}
    for r, g in zip(rows, got, strict=True):
        if not y.right(g):
            print(r["id"], r["at"], r["act"], "->", letter.get(g["answer"], g["answer"]), "| heard:", texts[r["id"]])


class Page(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code: int, body: bytes, kind: str = "application/json"):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def ok(self) -> bool:  # no other website may use this page
        hosts = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}
        return self.headers.get("Host") in hosts and self.headers.get("Origin") in {None, *(f"http://{h}" for h in hosts)}

    def do_GET(self):
        if not self.ok():
            return self.send(403, b"{}")
        if self.path == "/":
            return self.send(200, HTML.encode(), "text/html; charset=utf-8")
        if self.path == "/list":
            return self.send(200, json.dumps([{**{k: r[k] for k in ("id", "asked", "situation")}, "done": (OUT / "voice" / f"{r['id']}.wav").exists()} for r in asks("voice")]).encode())
        self.send(404, b"{}")

    def do_POST(self):
        n, m = int(self.headers.get("Content-Length") or 0), re.fullmatch(r"/save/(v\d\d)", self.path)
        if not self.ok() or not m or int(m[1][1:]) >= len(SITUATIONS) or not 0 < n < 5_000_000:
            self.close_connection = True
            return self.send(400, b"{}")
        try:
            wav = ffmpeg(self.rfile.read(n), "-ar", "16000")
        except subprocess.SubprocessError:
            return self.send(400, b'{"error":"sound not readable"}')
        (OUT / "voice").mkdir(parents=True, exist_ok=True)
        (OUT / "voice" / f"{m[1]}.wav").write_bytes(wav)
        self.send(200, b"{}")


HTML = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Yaqin voice test</title><style>
:root{color-scheme:light dark;--bg:#f7f7f7;--card:#fff;--ink:#191919;--soft:#5f5f5f;--line:#e0e0e0;--blue:#1f6fc9;--red:#c42f30}@media(prefers-color-scheme:dark){:root{--bg:#111;--card:#191919;--ink:#efefef;--soft:#a3a3a3;--line:#303030;--blue:#2f7fd9;--red:#d14a4b}}
body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.5 system-ui,sans-serif}main{max-width:620px;margin:auto;padding:40px 20px}.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:24px;margin:16px 0}
.soft{color:var(--soft);font-size:15px}h1{font-size:22px;margin:0}#say{font-size:24px;font-weight:600;margin:6px 0 20px}button{font:inherit;padding:10px 18px;border:1px solid var(--line);border-radius:9px;background:var(--card);color:var(--ink);cursor:pointer;margin:0 6px 8px 0}
#rec{background:var(--blue);border-color:var(--blue);color:#fff;font-weight:600}#rec.on{background:var(--red);border-color:var(--red)}button:disabled{opacity:.5}progress{width:100%}audio{width:100%;margin-top:14px}</style>
<main><h1>Yaqin voice test</h1><p class="soft">Answer in Darija, in your own words, like on a real phone call. Don't write it down first.</p><progress id="bar" max="40" value="0"></progress><p class="soft" id="n"></p>
<div class="card"><div class="soft">Yaqin asks</div><div id="ask"></div><br><div class="soft">Your situation</div><div id="say"></div><button id="rec">Record</button><button id="back">Back</button><button id="next">Next</button><audio id="play" controls hidden></audio><p class="soft" id="msg" role="status"></p></div></main>
<script>let L=[],i=0,R=null,S=null;const $=x=>document.getElementById(x);
function show(){const r=L[i];$('ask').textContent=r.asked;$('say').textContent=r.situation;const d=L.filter(x=>x.done).length;$('bar').max=L.length;$('bar').value=d;$('n').textContent=`Number ${i+1} of ${L.length}. ${d} recorded.`;$('rec').textContent=r.done?'Record again':'Record';$('back').disabled=!i;$('next').disabled=i==L.length-1;$('play').hidden=true;$('msg').textContent=d==L.length?'All done. Thank you!':r.done?'Recorded.':''}
fetch('/list').then(r=>r.json()).then(x=>{L=x;i=Math.max(0,L.findIndex(r=>!r.done));show()});
$('back').onclick=()=>{i--;show()};$('next').onclick=()=>{i++;show()};
$('rec').onclick=async()=>{if(R){R.stop();return}try{S=await navigator.mediaDevices.getUserMedia({audio:true})}catch(e){$('msg').textContent='The page needs the microphone.';return}
const c=[],at=i;R=new MediaRecorder(S);R.ondataavailable=e=>c.push(e.data);$('back').disabled=$('next').disabled=true;R.onstop=async()=>{S.getTracks().forEach(t=>t.stop());R=null;$('rec').className='';const b=new Blob(c);let ok=false;try{ok=(await fetch('/save/'+L[at].id,{method:'POST',body:b})).ok}catch(e){}
if(ok)L[at].done=true;show();$('play').src=URL.createObjectURL(b);$('play').hidden=false;$('msg').textContent=ok?'Saved. Listen, then press Next.':'Not saved, record it again.'};R.start();$('rec').className='on';$('rec').textContent='Stop';$('msg').textContent='Recording...'}
</script></html>"""


def check():
    from yaqin_model import MOMENTS, check_move
    assert len(SITUATIONS) == 40 and all(right in MOMENTS[at][1] if at != "number" else True for at, right, *_ in SITUATIONS)
    assert check_move(cor(3, "79"), "لا ماشي ستة وسبعين، تسعة وسبعين", NUMBER) == cor(3, "79")
    for r in asks("voice"):
        x = filled(r, "كلمة")
        assert "كلمة" in x["messages"][1]["content"] and len(x["messages"]) == 3
    if (OUT / "hand3.jsonl").exists():
        assert all(filled(r, r["text"])["messages"] == r["messages"] for r in asks("robot"))


if __name__ == "__main__":
    if sys.argv[1:] == ["robot"]:
        robot()
    elif len(sys.argv) == 3:
        {"hear": hear, "score": score}[sys.argv[1]](sys.argv[2])
    elif sys.argv[1:] == ["check"]:
        check()
        print("ok")
    else:
        check()
        print(f"Open http://localhost:{PORT}", flush=True)
        ThreadingHTTPServer(("127.0.0.1", PORT), Page).serve_forever()
