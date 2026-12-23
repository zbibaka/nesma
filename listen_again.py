"""Sirocco listens to changed copies of the same clip. If an answer changes, it was guessing: that part needs a check.

    python listen_again.py        # runs the missing card clips on Modal (resumable), then scores the card rule

Chosen on 2026-12-22 after seeing these 73 cards, so the scores printed here are optimistic. Replaces the second model, fihrIA.
Answers are kept by clip and copy name: delete out/sirocco/again.jsonl if COPIES or the Sirocco version changes.
"""
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from nesma import doubtful, nesma
from number_fixer import fix

OUT = Path(__file__).parent / "out"
COPIES = {"slow80": "atempo=0.8", "slow90": "atempo=0.9", "fast110": "atempo=1.1", "low": "lowpass=f=2600"}  # ffmpeg filters


def copies(phone_wav):
    """Phone-quality WAV -> what to send to Sirocco, one item per changed copy."""
    def change(name):
        wav = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-af", COPIES[name], "-ar", "8000", "-c:a", "pcm_mulaw", "-f", "wav", "pipe:1"],
                             input=phone_wav, capture_output=True, check=True, timeout=20).stdout
        return {"id": "copy", "audio_key": name, "digits": False, "wav": wav}
    with ThreadPoolExecutor(len(COPIES)) as pool:
        return list(pool.map(change, COPIES))


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if path.exists() else []


def cards():
    """Every card we have: id, true digits, phone WAV, Sirocco's first answer."""
    first = {r["id"]: r for r in load(OUT / "sirocco/jedda.jsonl") if r["audio_key"] == "audio" and not r["digits"]}
    rows = [(r, first[r["id"]]) for r in load(OUT / "jedda.jsonl")] + [(r, r["sirocco"]) for r in load(OUT / "demo/saved.jsonl")]
    return [{"id": r["id"], "digits": r["digits"], "wav": OUT / r["audio"], "sirocco": s}
            for r, s in rows if r["kind"] == "card" and len(r["digits"]) == 16]  # one was misread aloud with 17 digits


def run(rows, dst):
    import sirocco_modal
    done = {(r["id"], r["audio_key"]) for r in load(dst)}
    with ThreadPoolExecutor(4) as pool:
        made = pool.map(lambda r: [{**c, "id": r["id"]} for c in copies(r["wav"].read_bytes())], rows)
        todo = [c for four in made for c in four if (c["id"], c["audio_key"]) not in done]
    print(f"{len(todo)} to run, {len(done)} already in {dst}")
    if not todo:
        return
    chunks = [todo[i:i + 8] for i in range(0, len(todo), 8)]  # small uploads: big ones fail on this network
    with sirocco_modal.app.run(), dst.open("a", encoding="utf-8") as f, ThreadPoolExecutor(6) as pool:
        model = sirocco_modal.Sirocco.with_options(max_containers=6, scaledown_window=20)()
        for fu in as_completed([pool.submit(model.run.remote, c) for c in chunks]):
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in fu.result())
            f.flush()


def score(rows, again):
    print(f"{len(rows)} cards, Sirocco right on {sum(fix(r['sirocco']['text']) == r['digits'] for r in rows)}")
    for name, use in (("first answer only", False), ("+ listening again", True)):
        res = []
        for r in rows:
            digits, action = nesma(r["sirocco"]["text"], "card", again[r["id"]] if use else None, r["sirocco"]["confidence"])
            res.append((digits == r["digits"], action))
        n = lambda ok, action: res.count((ok, action))
        for ok in (True, False):
            print(f"  {name}, Sirocco {'right' if ok else 'wrong'}: read back {n(ok, 'read back')}, check a part {n(ok, 'check')}, repeat all {n(ok, 'ask again')}")
    aimed = [{i // 4 for i in range(16) if got[i] != r["digits"][i]} <= set(doubtful(got, [fix(t) for t in again[r["id"]]]))
             for r in rows for got, action in [nesma(r["sirocco"]["text"], "card", again[r["id"]], r["sirocco"]["confidence"])]
             if action == "check" and got != r["digits"]]
    print(f"  checks on wrong cards that include the mistake: {sum(aimed)} of {len(aimed)}")


if __name__ == "__main__":
    dst, rows = OUT / "sirocco/again.jsonl", cards()
    run(rows, dst)
    again = {}
    for r in load(dst):
        again.setdefault(r["id"], {})[r["audio_key"]] = r["text"]
    assert all(len(again[r["id"]]) == len(COPIES) for r in rows), "some copies are missing, run again"
    score(rows, {i: list(t.values()) for i, t in again.items()})
