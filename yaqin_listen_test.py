"""Sounds that set the limits of yaqin_listen.py: what Sirocco drops, and what it mishears. Never the owner's voice test.

    build/.venv/Scripts/python.exe -X utf8 build/yaqin_listen_test.py speak   # robot voices read tests 1 and 2 too (Edge-TTS, local use only)
    python -m modal run build/yaqin_listen_test.py::real                      # real DODa clips: alone, and two in a row with a quieter second one
    python -m modal run build/yaqin_listen_test.py::robots                    # robot voices with people talking behind, each heard at 4 speeds
    python -X utf8 build/yaqin_listen_test.py voice                           # the owner's 40 answers, 3 more listens (only to report, never to choose)
    python -X utf8 build/yaqin_listen_test.py understand robots               # the model "cal" answers every text, on Hugging Face (or: understand voice)
    python -X utf8 build/yaqin_listen_test.py score robots                    # with and without the checks (or: score voice)
    python -X utf8 build/yaqin_listen_test.py topics robots                   # before score: the question step on the same sentences (or: topics voice)

Everything goes to out/yaqin/listen/ (not in the repo).
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import modal

from sirocco_modal import Sirocco, app

OUT = Path(__file__).parent / "out" / "yaqin"
HERE = OUT / "listen"
data = modal.Volume.from_name("yaqin-data").read_only()
image = modal.Image.debian_slim(python_version="3.12").apt_install("ffmpeg").pip_install("numpy").add_local_python_source("sirocco_modal")
NOISE = (None, 10, 5, 0)  # how much louder the caller is than the people behind, in dB
SPEEDS = (1.0, 0.8, 0.9, 1.1)  # 1.0, then listen_again.COPIES


def sound(source):
    """Any clip (a path or bytes) as 8 kHz samples."""
    import numpy as np
    file = isinstance(source, str)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", source if file else "pipe:0", "-ac", "1", "-ar", "8000", "-f", "f32le", "pipe:1"],
                         input=None if file else source, capture_output=True, check=True, timeout=30).stdout
    return np.frombuffer(raw, dtype=np.float32)


def phone(a, speed: float = 1.0) -> bytes:
    return subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", "8000", "-ac", "1", "-i", "pipe:0", "-af", f"atempo={speed}", "-c:a", "pcm_mulaw", "-f", "wav", "pipe:1"],
                          input=a.astype("float32").tobytes(), capture_output=True, check=True, timeout=30).stdout


def levels(a) -> list[int]:
    """Loudness of each 20 ms, in dB."""
    import numpy as np
    x = a[:len(a) // 160 * 160].reshape(-1, 160)
    return np.round(10 * np.log10((x ** 2).mean(1) + 1e-9)).astype(int).tolist()


def loud(a) -> float:
    return float((a ** 2).mean() ** 0.5 + 1e-6)


def hear(items: list[dict]) -> dict:
    parts = [items[i:i + 60] for i in range(0, len(items), 60)]
    return {h["id"]: {k: h[k] for k in ("text", "confidence", "words", "duration_s")} for part in Sirocco().run.map(parts, order_outputs=False) for h in part}


def doda() -> list[dict]:
    import random
    rows = [r for r in map(json.loads, Path("/data/darija_asr/data/doda.jsonl").open(encoding="utf-8")) if r["utteranceTextArabic"]]
    random.Random(7).shuffle(rows)
    return [{"id": r["fileName"], "text": r["utteranceTextArabic"], "path": f"/data/darija_asr/{r['audioPath']}"} for r in rows]


@app.function(image=image, volumes={"/data": data}, timeout=1800, cpu=8)
def real_part(n: int = 300) -> list[dict]:
    """n clips alone, then n joins: one clip, half a second of quiet, another clip at 0, -12 or -20 dB."""
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    rows = doda()[:3 * n]
    with ThreadPoolExecutor(16) as pool:
        sounds = list(pool.map(lambda r: sound(r["path"]), rows))
        out = [({"id": r["id"], "parts": [r["text"]], "quieter": 0}, a) for r, a in zip(rows[:n], sounds)]
        for i in range(n):
            x, y, down = sounds[n + 2 * i], sounds[n + 2 * i + 1], (0, 12, 20)[i % 3]
            out.append(({"id": f"join{i}", "parts": [rows[n + 2 * i]["text"], rows[n + 2 * i + 1]["text"]], "quieter": down, "cut": len(x) / 8000 + 0.25},
                        np.concatenate([x, np.zeros(4000, "float32"), y * loud(x) / loud(y) * 10 ** (-down / 20)])))
        wavs = list(pool.map(lambda o: phone(o[1]), out))
    heard = hear([{"id": r["id"], "audio_key": "phone", "digits": False, "wav": w} for (r, _), w in zip(out, wavs)])
    return [{**r, **heard[r["id"]], "levels": levels(a)} for r, a in out]


@app.function(image=image, volumes={"/data": data}, timeout=3600, cpu=8)
def robot_part(clips: list[dict]) -> list[dict]:
    from concurrent.futures import ThreadPoolExecutor
    import random
    import numpy as np
    others = doda()[-400:]

    def mixes(c):
        a, rng = sound(c["wav"]), random.Random(c["id"])
        talk = np.zeros_like(a)
        for o in rng.sample(others, 3):
            b = sound(o["path"])
            talk += np.resize(b, len(a)) / loud(b)
        return [({"id": c["id"], "noise": db}, a if db is None else a + talk / loud(talk) * loud(a) * 10 ** (-db / 20)) for db in NOISE]

    with ThreadPoolExecutor(16) as pool:
        rows = [m for ms in pool.map(mixes, clips) for m in ms]
        jobs = [(f"{r['id']}|{r['noise']}|{s}", a, s) for r, a in rows for s in SPEEDS]
        wavs = list(pool.map(lambda j: phone(j[1], j[2]), jobs))
    heard = hear([{"id": i, "audio_key": "phone", "digits": False, "wav": w} for (i, _, _), w in zip(jobs, wavs)])
    return [{**r, "levels": levels(a), "heard": [heard[f"{r['id']}|{r['noise']}|{s}"] for s in SPEEDS]} for r, a in rows]


def write(name: str, rows: list[dict]):
    HERE.mkdir(parents=True, exist_ok=True)
    (HERE / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(name, len(rows), "rows")


def asks() -> list[dict]:
    """The 289 written test sentences, as rows of the rehearsal (see yaqin_voice_test.filled)."""
    rows = [(t, i, json.loads(l)) for t in ("hand", "hand2", "hand3") for i, l in enumerate((OUT / f"{t}.jsonl").open(encoding="utf-8"))]
    return [{**r, "id": f"{t}_{i:03d}", "text": re.search(r"(?:Customer|Caller): (.*?)(?:\n\n|$)", r["messages"][1]["content"], re.S)[1]} for t, i, r in rows]


def clip(r: dict) -> Path:  # test 3 was already spoken for the rehearsal
    return OUT / "robot" / f"r{r['id'][-3:]}.wav" if r["id"].startswith("hand3") else HERE / "wav" / f"{r['id']}.wav"


@app.local_entrypoint()
def real():
    write("real", real_part.remote())


@app.local_entrypoint()
def robots():
    from concurrent.futures import ThreadPoolExecutor
    small = lambda f: subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-c:a", "libopus", "-b:a", "32k", "-f", "ogg", "pipe:1"], capture_output=True, check=True).stdout
    clips = [{"id": r["id"], "wav": small(clip(r))} for r in asks()]
    print(sum(len(c["wav"]) for c in clips) // 1000, "kB to send", flush=True)
    with ThreadPoolExecutor(6) as pool:  # small plain calls: map() and big uploads fail on this network
        write("robots", [r for part in pool.map(robot_part.remote, [clips[i::12] for i in range(12)]) for r in part])


def speak():
    import asyncio
    import edge_tts
    (HERE / "wav").mkdir(parents=True, exist_ok=True)

    async def one(i, r, gate):
        async with gate:
            for _ in range(3):
                try:
                    said = b"".join([c["data"] async for c in edge_tts.Communicate(r["text"], ("ar-MA-JamalNeural", "ar-MA-MounaNeural")[i % 2]).stream() if c["type"] == "audio"])
                    clip(r).write_bytes(subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ar", "16000", "-ac", "1", "-f", "wav", "pipe:1"], input=said, capture_output=True, check=True).stdout)
                    return
                except Exception as e:  # noqa: BLE001 - a missing one is counted below
                    print(r["id"], type(e).__name__, flush=True)

    async def every():
        gate = asyncio.Semaphore(8)
        await asyncio.gather(*(one(i, r, gate) for i, r in enumerate(asks()) if not clip(r).exists()))
    asyncio.run(every())
    print(sum(clip(r).exists() for r in asks()), "of", len(asks()), "spoken")


def voice():
    """Same rows as robots.jsonl, for the real voice test."""
    from concurrent.futures import ThreadPoolExecutor
    from listen_again import COPIES
    from yaqin_listen import levels as loudness
    from yaqin_voice_test import ffmpeg
    first = [json.loads(l) for l in (OUT / "voice" / "heard.jsonl").open(encoding="utf-8")]
    wavs = [ffmpeg((OUT / "voice" / f"{h['id']}.wav").read_bytes(), "-ar", "8000", "-c:a", "pcm_mulaw") for h in first]
    with app.run(), ThreadPoolExecutor(4) as pool:
        again = list(pool.map(lambda w: Sirocco().listen_again.remote(w, COPIES), wavs))
    print("seconds for the 3 more listens:", sorted(a["seconds"] for a in again)[len(again) // 2])
    write("voice", [{"id": h["id"], "noise": None, "levels": loudness(w), "heard": [h, *({"text": t} for t in a["texts"].values())]} for h, w, a in zip(first, wavs, again)])


def rows_of(name: str) -> list[dict]:
    return [json.loads(l) for l in (HERE / f"{name}.jsonl").open(encoding="utf-8")]


def understand(name: str):
    import yaqin_train as y
    import yaqin_voice_test as v
    known = {r["id"]: r for r in (asks() if name == "robots" else v.asks("voice"))}
    texts = dict.fromkeys((r["id"], h["text"]) for r in rows_of(name) for h in r["heard"])
    asked = [v.filled(known[i], t.strip() or "...") for i, t in texts]
    (OUT / "voice.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in asked), encoding="utf-8")  # the "voice" job reads this file
    y.hf("voice")
    y.hf_get("voice")
    write(f"{name}_answers", [{"id": i, "text": t, **a} for (i, t), a in zip(texts, y.read(OUT / "voice_voice.jsonl"), strict=True)])


def topics(name: str):
    """The question step of the call (yaqin_questions_train.py) on the same sentences: which question is it?"""
    from yaqin_model import question_prompts
    from yaqin_train import app as brain, ask
    calls = {(a["id"], a["text"]) for a in rows_of(f"{name}_answers") if a["kind"] == "call"}
    texts = sorted({t for _, t in calls})
    with brain.run():
        got = ask.remote("ask", [{"kind": "call", "messages": [*p, {"role": "assistant", "content": "O"}]} for t in texts for p in question_prompts(t.strip() or "...")])
    write(f"{name}_topics", [{"text": t, "lists": [a["p"] for a in got[3 * i:3 * i + 3]]} for i, t in enumerate(texts)])


def score(name: str):
    import yaqin_train as y
    from yaqin_listen import NAME, RELEASE, call_act, final_act, number_move, question, same
    from yaqin_model import check_move
    got = {(a["id"], a["text"]): a for a in rows_of(f"{name}_answers")}
    lists = {r["text"]: r["lists"] for r in rows_of(f"{name}_topics")}

    def move(a):
        return check_move(a["answer"].strip("`json \n"), a["said"].split("\nCaller: ")[1], "".join(re.findall(r"\d:(\d\d)", a["said"].split("\n")[0])))
    for noise in dict.fromkeys(r["noise"] for r in rows_of(name)):
        n = [dict.fromkeys(("right", "asks again", "wrong", "release"), 0) for _ in range(3)]
        for r in (r for r in rows_of(name) if r["noise"] == noise):
            a = [got[r["id"], h["text"]] for h in r["heard"]]
            if a[0]["kind"] == "call":
                before, after, truth = NAME[a[0]["answer"]], call_act([x["p"] for x in a], r["levels"], r["heard"][0]["words"], r["heard"][0]["text"]), a[0]["act"]
                held = lambda act: same(act) == same(truth)
                last = final_act(after, before, question([lists[h["text"]] for h in r["heard"]]))
                last = {"ask_lost": "not_me", "ask_told_to": "told_bank", "ask_code": "code"}.get(last, last)  # the call does the same thing for both (yaqin_call.py)
            else:
                before, after, truth = move(a[0]), number_move([move(x) for x in a]), json.loads(a[0]["truth"])
                held, last = lambda act: act == truth, after
            for m, act in zip(n, (before, after, last)):
                kind = "right" if held(act) else "asks again" if act in ("unclear", {"act": "unclear"}) else "wrong"
                m[kind] += 1
                m["release"] += kind == "wrong" and a[0]["kind"] == "call" and act in RELEASE
                if name == "voice" and before != after and m is n[1]:
                    print(" ", r["id"], truth, "| before:", before, "| now:", after)
                if name == "voice" and after != last and m is n[2]:
                    print(" ", r["id"], truth, "| checks:", after, "| with the question step:", last)
        for title, m in zip(("without the checks", "with the checks", "with the question step too"), n):
            print(f"people behind {'none' if noise is None else f'{noise} dB quieter'}, {title}: right {m['right']}, asks again {m['asks again']}, wrong {m['wrong']} (could release money: {m['release']})")


if __name__ == "__main__":
    {"speak": speak, "voice": voice, "understand": understand, "topics": topics, "score": score}[sys.argv[1]](*sys.argv[2:])
