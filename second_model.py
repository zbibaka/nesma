"""Second-model alarm: Sirocco and fihrIA hear the same clip; if their numbers differ, ask the caller again.

    python second_model.py

Rule, fixed on 2026-12-22 before fihrIA was run on any clip:
- Ask again when fix(Sirocco) != fix(fihrIA), or when Sirocco's number has the wrong digit count.
- Nothing is trained or tuned. The Number Fixer is not changed to suit fihrIA's spelling on JEDDA.
- Compared with Sirocco's own confidence at the SAME ask-again rate, and with the digit count alone.
- It counts as working only if it lets through fewer wrong numbers than confidence on BOTH JEDDA and real dev.
JEDDA was already used to build Nesma, so this is a pilot result either way.
"""
import numpy as np

from error_score import OUT, let_through, load
from labels import truth
from nesma import LENGTH
from number_fixer import fix


def ask_again(sirocco_text, second_text, kind=None):
    got = fix(sirocco_text)
    lo, hi = LENGTH.get(kind, (0, 99))
    return got != fix(second_text) or not lo <= len(got) <= hi


def main():
    second = {(r["set"], r["id"]): r["text"] for r in load(OUT / "fihria.jsonl")}
    phone = lambda f: [s for s in load(OUT / "sirocco" / f) if s["audio_key"] == "audio" and not s["digits"]]
    jref = {r["id"]: r for r in load(OUT / "jedda.jsonl")}
    man = {r["id"]: r for r in load(OUT / "manifest.jsonl") if r["origin"] == "real"}
    sets = {"jedda": [(s, jref[s["id"]]["digits"], jref[s["id"]]["kind"]) for s in phone("jedda.jsonl")],
            "real dev": [(s, truth(man[s["id"]]), None) for s in phone("manifest.jsonl") if s["id"] in man and truth(man[s["id"]])]}
    for name, rows in sets.items():
        wrong = np.array([fix(s["text"]) != t for s, t, _ in rows], float)
        wrong2 = np.array([fix(second[name, s["id"]]) != t for s, t, _ in rows], float)
        ask = np.array([ask_again(s["text"], second[name, s["id"]], k) for s, _, k in rows])
        length = np.array([ask_again(s["text"], s["text"], k) for s, _, k in rows])
        conf = let_through(1 - np.array([s["confidence"] for s, _, _ in rows]), wrong, ask.mean())
        print(f"{name}: {len(rows)} clips | right: Sirocco {int((1 - wrong).sum())}, fihrIA {int((1 - wrong2).sum())}")
        print(f"  asks again on {ask.sum()} ({ask.mean():.0%}), {int((ask & (wrong == 0)).sum())} of them needlessly")
        print(f"  wrong numbers let through, of {int(wrong.sum())}: no alarm {int(wrong.sum())} | digit count {int(wrong[~length].sum())}"
              f" | second model {int(wrong[~ask].sum())} | Sirocco confidence at the same rate {conf:.1f}")
    none = [t for (s, _), t in second.items() if s == "nonumber"]
    print(f"no-number clips: fihrIA finds a number in {sum(bool(fix(t)) for t in none)} of {len(none)}")


if __name__ == "__main__":
    assert ask_again("خمسة وربعين", "ستة وربعين") and not ask_again("خمسة وربعين", "45")
    assert ask_again("خمسة وربعين", "45", "card")  # they agree, but a card has 16 digits
    main()
