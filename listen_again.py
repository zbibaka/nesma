"""Sirocco listens to changed copies of the same clip. If an answer changes, it was guessing: that part needs a check.

    python listen_again.py        # runs the missing card clips on Modal (resumable), then scores the card rule

Last changed on 2026-12-23 after seeing these 102 cards, so the scores printed here are optimistic. Replaces the second model, fihrIA.
Answers are kept by clip and copy name: delete out/sirocco/again_batch.jsonl if COPIES or the Sirocco version changes.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nesma import doubtful, nesma
from number_fixer import fix

OUT = Path(__file__).parent / "out"
COPIES = {"slow80": "atempo=0.8", "slow90": "atempo=0.9", "fast110": "atempo=1.1", "low": "lowpass=f=2600"}  # ffmpeg filters


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if path.exists() else []


def cards():
    """The 102 cards the rule was made with: id, true digits, phone WAV, Sirocco's first answer. Later ones are the test."""
    first = {r["id"]: r for r in load(OUT / "sirocco/jedda.jsonl") if r["audio_key"] == "audio" and not r["digits"]}
    rows = [(r, first[r["id"]]) for r in load(OUT / "jedda.jsonl")] + [(r, r["sirocco"]) for r in load(OUT / "demo/saved.jsonl") if r["saved_at"] < "2026-12-23T01:03"]
    return [{"id": r["id"], "digits": r["digits"], "wav": OUT / r["audio"], "sirocco": s}
            for r, s in rows if r["kind"] == "card" and len(r["digits"]) == 16]  # one was misread aloud with 17 digits


def run(rows, dst):
    import sirocco_modal
    done = {r["id"] for r in load(dst)}
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(todo)} to run, {len(done)} already in {dst}")
    if not todo:
        return
    with sirocco_modal.app.run(), dst.open("a", encoding="utf-8") as f, ThreadPoolExecutor(4) as pool:
        model = sirocco_modal.Sirocco.with_options(max_containers=4, scaledown_window=20)()
        for r, heard in zip(todo, pool.map(lambda r: model.listen_again.remote(r["wav"].read_bytes(), COPIES), todo)):
            f.write(json.dumps({"id": r["id"], **heard}, ensure_ascii=False) + "\n")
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
    dst, rows = OUT / "sirocco/again_batch.jsonl", cards()
    run(rows, dst)
    again = {r["id"]: list(r["texts"].values()) for r in load(dst)}
    score(rows, again)
