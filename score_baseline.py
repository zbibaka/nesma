"""Baseline: plain Sirocco + Number Fixer on JEDDA (whole-number accuracy) and on the no-number set (bluff rate).

    .venv/Scripts/python.exe -X utf8 score_baseline.py
"""
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path

from nesma import nesma
from number_fixer import AR_DIGITS, fix

OUT = Path(__file__).parent / "out"


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def looping(r):
    """Repeats itself (Sirocco's own guard uses a gzip ratio) or more words than a person can say."""
    t = r["text"]
    words = t.split()
    ratio = len(t.encode()) / max(len(gzip.compress(t.encode())), 1)
    return ratio > 2.4 or len(words) / max(r["duration_s"], 0.5) > 5


def mean(xs):
    xs = [x for x in xs if x is not None]
    return f"{sum(xs) / len(xs):.2f}" if xs else "-"


def setting(r):
    return f"{'phone' if r['audio_key'] == 'audio' else 'clean'} / digits={'on ' if r['digits'] else 'off'}"


def main():
    ref = {r["id"]: r for r in load(OUT / "jedda.jsonl")}
    groups = defaultdict(list)
    for r in load(OUT / "sirocco" / "jedda.jsonl"):
        groups[setting(r)].append(r)
    print("JEDDA: whole number right (Sirocco + Number Fixer)")
    print("setting               n   right  wrong-but-right-length  empty  conf(right)  conf(wrong)")
    for k in sorted(groups):
        rs = groups[k]
        ok = [fix(r["text"]) == ref[r["id"]]["digits"] for r in rs]
        sneaky = [not o and nesma(r["text"], ref[r["id"]]["kind"])[1] == "read back" for r, o in zip(rs, ok)]
        empty = [not fix(r["text"]) for r in rs]
        print(f"{k:20s} {len(rs):3d}  {sum(ok) / len(rs):5.0%}  {sum(sneaky):22d}  {sum(empty):5d}"
              f"  {mean([r['confidence'] for r, o in zip(rs, ok) if o]):>11s}  {mean([r['confidence'] for r, o in zip(rs, ok) if not o]):>11s}")
    for kind in ("card", "ref", "amount"):
        rs = [r for r in groups["phone / digits=off"] if ref[r["id"]]["kind"] == kind]
        print(f"  phone / digits=off, {kind:6s}: {sum(fix(r['text']) == ref[r['id']]['digits'] for r in rs)}/{len(rs)} right")

    print("\nWithout and with Nesma: whole number right | let through by the digit count (right / wrong)")
    for name, k, read in (("Sirocco alone, digits as written", "digits=on ", lambda t: "".join(re.findall(r"\d", t.translate(AR_DIGITS)))),
                          ("Nesma v1", "digits=off", fix)):
        for audio in ("phone", "clean"):
            rs = groups[f"{audio} / {k}"]
            ok = [read(r["text"]) == ref[r["id"]]["digits"] for r in rs]
            passed = [nesma(read(r["text"]), ref[r["id"]]["kind"])[1] == "read back" for r in rs]
            print(f"  {name:33s} {audio}: {sum(ok)}/{len(rs)} | {sum(o and p for o, p in zip(ok, passed))}"
                  f" / {sum(p and not o for o, p in zip(ok, passed))}")

    path = OUT / "sirocco" / "nonumber.jsonl"
    if not path.exists():
        return
    hard = {r["id"]: r["hard"] for r in load(OUT / "nonumber.jsonl")}
    groups = defaultdict(list)
    for r in load(path):
        groups[setting(r)].append(r)
    print("\nNo-number clips: bluff = the Fixer still finds a number")
    print("setting               n   bluff  (hard واحد clips)  passes card/ref/amount length  loops  empty")
    for k in sorted(groups):
        rs = groups[k]
        found = [fix(r["text"]) for r in rs]
        b = [bool(f) for f in found]
        bh = [x for r, x in zip(rs, b) if hard[r["id"]]]
        passes = "/".join(str(sum(nesma(r["text"], kind)[1] == "read back" for r in rs)) for kind in ("card", "ref", "amount"))
        print(f"{k:20s} {len(rs):3d}  {sum(b) / len(rs):5.0%}  {sum(bh):>8d} of {len(bh):<8d}  {passes:>29s}"
              f"  {sum(looping(r) for r in rs):5d}  {sum(not r['text'].strip() for r in rs):5d}")
        for r, f in zip(rs, found):
            if f or looping(r):
                print(f"    {r['id']}: '{f}' {'LOOP ' if looping(r) else ''}| {r['text'][:80]}")


if __name__ == "__main__":
    assert looping({"text": "واحد " * 40, "duration_s": 3.0})
    assert not looping({"text": "كنقصد انا مكنقولش هادشي ليك", "duration_s": 3.5})
    main()
