"""Sirocco listens to changed copies of the same clip. If an answer changes, it was guessing: that part needs a check.

    python listen_again.py        # runs the missing card clips on Modal (resumable), then scores the card rule

Last changed on 2026-12-23 after seeing these 102 cards, so the scores printed here are optimistic. Replaces the second model, fihrIA.
Answers are kept by clip and copy name: delete out/sirocco/again3.jsonl if COPIES or the Sirocco version changes.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nesma import doubtful, nesma
from number_fixer import fix

OUT = Path(__file__).parent / "out"
# ffmpeg filters. A muffled copy (lowpass=f=2600) was dropped on 2026-12-23: it raised more false alarms than it caught mistakes
COPIES = {"slow80": "atempo=0.8", "slow90": "atempo=0.9", "fast110": "atempo=1.1"}
RULE_SINCE = "2026-12-23T01:16"  # update when the card rule changes: older recordings helped make it, so they are not a test

# Experiment, not used by nesma(): a weighted vote, frozen before the next test. Each weight is how much a listen's answer (same number,
# another 16 digits, garbled) speaks for a mistake: log P(answer | first answer wrong) / P(answer | right), from 94 cards with only 14 wrong.
WEIGHTS = {"slow80": (-0.5, 2.5, 2.2), "slow90": (-0.4, 2.8, 0.8), "fast110": (-0.3, 1.9, -0.9)}
THRESHOLD = 0.5


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if path.exists() else []


def cards():
    """The 102 cards the rule was made with: id, true digits, phone WAV, Sirocco's first answer. Later ones are the test."""
    first = {r["id"]: r for r in load(OUT / "sirocco/jedda.jsonl") if r["audio_key"] == "audio" and not r["digits"]}
    rows = [(r, first[r["id"]]) for r in load(OUT / "jedda.jsonl")] + [(r, r["sirocco"]) for r in load(OUT / "demo/saved.jsonl") if r["saved_at"] < RULE_SINCE]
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


def weighted(digits, heard):
    """Same result as nesma.doubtful, decided by the weighted vote. heard: {copy name: digits}."""
    kind = {k: 0 if d == digits else 1 if len(d) == len(digits) else 2 for k, d in heard.items()}
    if sum(WEIGHTS[k][v] for k, v in kind.items()) < THRESHOLD:
        return []
    return doubtful(digits, [heard[k] for k, v in kind.items() if v == 1]) or [0, 1, 2, 3]


def score(title, rows, again):
    """rows as in cards(); again: {id: {copy name: text}}, missing when the first answer is not read back anyway."""
    print(f"{title}: {len(rows)} cards, Sirocco right on {sum(fix(r['sirocco']['text']) == r['digits'] for r in rows)}")
    rules = {"no extra listens": lambda d, h: [], "simple rule (used)": lambda d, h: doubtful(d, list(h.values())), "weighted vote": weighted}
    for name, rule in rules.items():
        n = dict.fromkeys(("needless", "missed", "asked", "failed"), 0)
        for r in rows:
            digits, action = nesma(r["sirocco"]["text"], "card", None, r["sirocco"]["confidence"])
            right = digits == r["digits"]
            if action == "ask again":
                n["needless" if right else "asked"] += 1
            elif r["id"] not in again:
                n["failed"] += 1
            else:
                parts = rule(digits, {k: fix(t) for k, t in again[r["id"]].items()})
                wrong_at = {i // 4 for i in range(16) if digits[i] != r["digits"][i]}
                if right:
                    n["needless"] += bool(parts)
                elif not parts or not wrong_at <= set(parts):
                    n["missed"] += 1
        print(f"  {name:20s} needless {n['needless']}, missed {n['missed']}" + (f", listens failed {n['failed']}" if n["failed"] else ""))


if __name__ == "__main__":
    d = "1234567890123456"
    assert weighted(d, dict.fromkeys(COPIES, d)) == [] and weighted(d, {"slow80": d, "slow90": d, "fast110": "12"}) == []
    assert weighted(d, {"slow80": "12", "slow90": d, "fast110": d}) == [0, 1, 2, 3]
    assert weighted(d, {"slow80": d, "slow90": d, "fast110": "1234567890123457"}) == [3]
    dst, rows = OUT / "sirocco/again3.jsonl", cards()
    run(rows, dst)
    score("Cards the rules were made with", rows, {r["id"]: r["texts"] for r in load(dst)})
    new = [r for r in load(OUT / "demo/saved.jsonl") if r["saved_at"] >= RULE_SINCE and r["kind"] == "card" and len(r["digits"]) == 16]
    score("New cards (the test)", new, {r["id"]: {c["audio_key"]: c["text"] for c in r["again"]} for r in new if r.get("again")})
