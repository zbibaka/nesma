"""Does Sirocco hear "machi" (not)? If it loses the word, "machi ana" (it wasn't me) becomes "ana" (it was me).

    python -m modal run build/machi_modal.py::machi
    python -m modal run --detach build/machi_modal.py::mistakes   # all DODa clips -> out/mistakes.jsonl (id, text, heard), for Yaqin's training text

DODa clips already on the volume "yaqin-data", human text: 200 sentences with ماشي and 200 without, turned into phone sound.
Writes build/out/machi.jsonl (id, has, text, heard, seconds). Audio stays on Modal and is not saved again.
"""
import json
import re
from pathlib import Path

import modal

from sirocco_modal import Sirocco, app

data = modal.Volume.from_name("yaqin-data").read_only()
image = modal.Image.debian_slim(python_version="3.12").apt_install("ffmpeg").add_local_python_source("sirocco_modal")
MACHI = re.compile(r"(?<!\w)[وف]?(ماشي|ماشى)(?!\w)")


def phone(r: dict) -> dict:
    import subprocess
    wav = subprocess.run(["ffmpeg", "-v", "error", "-i", f"/data/darija_asr/{r['audioPath']}", "-ar", "8000", "-c:a", "pcm_mulaw", "-f", "wav", "pipe:1"],
                         capture_output=True, check=True, timeout=30).stdout
    return {"id": r["fileName"], "audio_key": "audio", "digits": False, "wav": wav}


@app.function(image=image, volumes={"/data": data}, timeout=3600, cpu=8, memory=8192)
def listen_all(skip: list[str]) -> list[dict]:
    """Every DODa clip with Arabic text, except the texts in skip (our own dev clips)."""
    from concurrent.futures import ThreadPoolExecutor
    squash = lambda t: re.sub(r"[\W_]", "", t)
    skip = {squash(t) for t in skip}
    rows = [json.loads(l) for l in Path("/data/darija_asr/data/doda.jsonl").open(encoding="utf-8")]
    rows = [r for r in rows if r["utteranceTextArabic"] and squash(r["utteranceTextArabic"]) not in skip]
    with ThreadPoolExecutor(16) as pool:
        items = list(pool.map(phone, rows))
    heard = {h["id"]: h["text"] for part in Sirocco().run.map([items[i:i + 100] for i in range(0, len(items), 100)], order_outputs=False) for h in part}
    return [{"id": r["fileName"], "text": r["utteranceTextArabic"], "heard": heard[r["fileName"]]} for r in rows]


@app.function(image=image, volumes={"/data": data}, timeout=900, cpu=4)
def listen(each: int = 200) -> list[dict]:
    import random
    from concurrent.futures import ThreadPoolExecutor
    root = Path("/data/darija_asr")
    rows = [json.loads(l) for l in (root / "data/doda.jsonl").open(encoding="utf-8")]
    rows = [r for r in rows if r["utteranceTextArabic"]]  # some have Latin letters only
    random.Random(0).shuffle(rows)
    rows = list({r["utteranceId"]: r for r in rows}.values())  # one speaker per sentence
    picked = [r for has in (True, False) for r in [r for r in rows if bool(MACHI.search(r["utteranceTextArabic"])) == has][:each]]

    with ThreadPoolExecutor(8) as pool:
        items = list(pool.map(phone, picked))
    heard = {h["id"]: h for part in Sirocco().run.map([items[i::4] for i in range(4)]) for h in part}
    return [{"id": r["fileName"], "has": bool(MACHI.search(r["utteranceTextArabic"])), "text": r["utteranceTextArabic"],
             "heard": heard[r["fileName"]]["text"], "seconds": heard[r["fileName"]]["duration_s"]} for r in picked]


@app.local_entrypoint()
def machi():
    rows = listen.remote()
    (Path(__file__).parent / "out" / "machi.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    yes, no = [r for r in rows if r["has"]], [r for r in rows if not r["has"]]
    miss = [r for r in yes if not MACHI.search(r["heard"])]
    print(f"machi said: {len(yes)}, heard {len(yes) - len(miss)} | not said: {len(no)}, heard anyway {sum(bool(MACHI.search(r['heard'])) for r in no)}")
    for r in miss:
        print(r["seconds"], "s |", r["text"], "|", r["heard"])


@app.local_entrypoint()
def mistakes():
    out = Path(__file__).parent / "out"
    dev = [r["text"] for r in map(json.loads, (out / "manifest.jsonl").open(encoding="utf-8")) if r.get("split") != "train"]
    rows = listen_all.remote(dev)
    (out / "mistakes.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(len(rows), "clips,", len(dev), "dev texts skipped")
