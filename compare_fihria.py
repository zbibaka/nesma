"""Nesma against fihrIA-ASR-1.7B on the same recordings: is the whole number right?

    python -m modal run second_model_modal.py   # fihrIA's answers, once
    python compare_fihria.py

Nesma is Sirocco + the Number Fixer; fihrIA is a speech model alone. So fihrIA is scored twice: the digits as it writes them
(what a user of the model gets), and with Nesma's own Number Fixer, for number words it leaves as words.
Rules fixed on 2026-12-23 before fihrIA heard the clean JEDDA clips and most of the demo recordings:
- One wrong, missing or extra digit makes the number wrong, for both.
- fihrIA writes "zero" in Latin letters, which the Fixer does not know; here it counts as 0, in fihrIA's favour.
- "extra front ignored" is a second look, for its habit of adding "06" or "00:00" in front of long numbers.
"""
import re
from math import comb

from error_score import OUT, load
from labels import truth
from nesma import LENGTH
from number_fixer import AR_DIGITS, fix
from second_model import same_number

zero = lambda t: re.sub(r"z[eé]ro", " 0 ", t, flags=re.I)
written = lambda t: "".join(re.findall(r"\d", zero(t).translate(AR_DIGITS)))
fixed = lambda t: fix(zero(t))


def chance(a, b):
    """Two-sided sign test on the clips only one of them gets right: how often a coin flip gives a gap this big."""
    n = a + b
    return min(1.0, 2 * sum(comb(n, k) for k in range(max(a, b), n + 1)) / 2 ** n) if n else 1.0


def show(name, rows):
    """rows: (true digits, what Sirocco heard, what fihrIA heard, kind)"""
    n = len(rows)
    nes = [fix(s) == t for t, s, _, _ in rows]
    raw = [written(f) == t for t, _, f, _ in rows]
    fx = [fixed(f) == t for t, _, f, _ in rows]
    front = [same_number(t, fixed(f)) for t, _, f, _ in rows]
    best = [a or b for a, b in zip(raw, fx)]
    a, b = sum(x and not y for x, y in zip(nes, best)), sum(y and not x for x, y in zip(nes, best))
    print(f"{name:22s} {n:3d} | Nesma {sum(nes):3d} ({sum(nes) / n:.0%}) | fihrIA as written {sum(raw):3d} ({sum(raw) / n:.0%}),"
          f" + Fixer {sum(fx):3d} ({sum(fx) / n:.0%}), + extra front ignored {sum(front):3d}"
          f" | only Nesma right {a}, only fihrIA right {b} (either reading), chance {chance(a, b):.3f}")
    best = [x or y for x, y in zip(best, front)]  # added after seeing the first scores: every help at once
    a, b = sum(x and not y for x, y in zip(nes, best)), sum(y and not x for x, y in zip(nes, best))
    print(f"{'':26s} | fihrIA at its best {sum(best)} ({sum(best) / n:.0%}): only Nesma right {a}, only fihrIA right {b}, chance {chance(a, b):.3f}")


def sneaky(rows, read, i):
    """Wrong numbers with a normal digit count: nothing but the caller can notice them."""
    return sum(read(r[i]) != r[0] and LENGTH[r[3]][0] <= len(read(r[i])) <= LENGTH[r[3]][1] for r in rows)


def main():
    second = {(r["set"], r["id"]): r["text"] for r in load(OUT / "fihria.jsonl")}
    ref = {r["id"]: r for r in load(OUT / "jedda.jsonl")}
    sir = [s for s in load(OUT / "sirocco" / "jedda.jsonl") if not s["digits"]]
    sets = {name: [(ref[s["id"]]["digits"], s["text"], second[name, s["id"]], ref[s["id"]]["kind"]) for s in sir if s["audio_key"] == key]
            for name, key in (("jedda", "audio"), ("jedda clean", "audio_clean"))}
    sets["demo"] = [(r["digits"], r["sirocco"]["text"], second["demo", r["id"]], r["kind"]) for r in load(OUT / "demo" / "saved.jsonl")]
    for name, rows in sets.items():
        show(name, rows)
        for kind in ("card", "ref", "amount"):
            show("  " + kind, [r for r in rows if r[3] == kind])
        print(f"  wrong but with a normal digit count: Nesma {sneaky(rows, fix, 1)}, fihrIA + Fixer {sneaky(rows, fixed, 2)}")
    man = {r["id"]: truth(r) for r in load(OUT / "manifest.jsonl") if r["origin"] == "real"}
    show("real speech", [(man[s["id"]], s["text"], second["real dev", s["id"]], None) for s in load(OUT / "sirocco" / "manifest.jsonl")
                         if s["audio_key"] == "audio" and not s["digits"] and man.get(s["id"])])
    none = [s for s in load(OUT / "sirocco" / "nonumber.jsonl") if s["audio_key"] == "audio" and not s["digits"]]
    print(f"no number said, {len(none)} clips, invents one: Nesma {sum(bool(fix(s['text'])) for s in none)},"
          f" fihrIA {sum(bool(fixed(second['nonumber', s['id']])) for s in none)}")


if __name__ == "__main__":
    assert written("zero 12 ٣٤") == "01234" and fixed("zero ثمانية وخمسين") == "058"
    assert chance(0, 0) == 1 and chance(5, 0) == 0.0625
    main()
