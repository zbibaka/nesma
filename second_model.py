"""Second-model alarm: Sirocco and fihrIA hear the same clip; if their numbers differ, ask the caller again.

    python second_model.py

Rule, fixed on 2026-12-22 before fihrIA was run on any clip:
- Ask again when fix(Sirocco) != fix(fihrIA), or when Sirocco's number has the wrong digit count.
- Nothing is trained or tuned. The Number Fixer is not changed to suit fihrIA's spelling on JEDDA.
- Compared with Sirocco's own confidence at the SAME ask-again rate, and with the digit count alone.
- It counts as working only if it lets through fewer wrong numbers than confidence on BOTH JEDDA and real dev.
JEDDA was already used to build Nesma, so this is a pilot result either way.

Rule 2 (ignore_front), added AFTER seeing rule 1's result on these same clips, so its score here is optimistic:
fihrIA often adds "06" or "00:00" in front of long numbers; with 8+ digits, compare only the end of what it heard.
"""
import numpy as np

from error_score import OUT, let_through, load
from labels import truth
from nesma import LENGTH, nesma
from number_fixer import fix


def same_number(digits, second):
    """fihrIA often adds "06" or "00:00" in front of long numbers, so with 8+ digits compare only the end."""
    return digits == (second[-len(digits):] if len(digits) >= 8 else second)


def ask_again(sirocco_text, second_text, kind=None, ignore_front=False):
    got, second = fix(sirocco_text), fix(second_text)
    lo, hi = LENGTH.get(kind, (0, 99))
    return not (same_number(got, second) if ignore_front else got == second) or not lo <= len(got) <= hi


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
        length = np.array([ask_again(s["text"], s["text"], k) for s, _, k in rows])
        risk = 1 - np.array([s["confidence"] for s, _, _ in rows])
        print(f"{name}: {len(rows)} clips | right: Sirocco {int((1 - wrong).sum())}, fihrIA {int((1 - wrong2).sum())}")
        print(f"  wrong numbers: {int(wrong.sum())} | let through by the digit count alone: {int(wrong[~length].sum())}")
        kinds = np.array([k or "all" for _, _, k in rows])
        for rule, front in (("rule 1, exact match", False), ("rule 2, ignore front digits", True)):
            ask = np.array([ask_again(s["text"], second[name, s["id"]], k, front) for s, _, k in rows])
            print(f"  {rule}: asks again on {ask.sum()} ({ask.mean():.0%}), {int((ask & (wrong == 0)).sum())} needless"
                  f" | let through {int(wrong[~ask].sum())} | Sirocco confidence at the same rate {let_through(risk, wrong, ask.mean()):.1f}")
            for k in sorted(set(kinds) - {"all"}):
                m = kinds == k
                print(f"    {k:6s} {m.sum()} clips, {int(wrong[m].sum())} wrong: asks {ask[m].sum()}, needless"
                      f" {int((ask & m & (wrong == 0)).sum())}, let through {int(wrong[m & ~ask].sum())}")
    print("Nesma on jedda, all kinds:")
    for name, alarm, sure in (("without the card alarm", False, False), ("with the card alarm", True, False), ("card alarm + confidence", True, True)):
        res = [(*nesma(s["text"], k, [second["jedda", s["id"]]] * 2 if alarm and not same_number(fix(s["text"]), fix(second["jedda", s["id"]])) else None, s["confidence"] if sure else None), t) for s, t, k in sets["jedda"]]
        back = [d == t for d, action, t in res if action == "read back"]
        ask = {a: [d == t for d, action, t in res if action == a] for a in ("check", "ask again")}
        print(f"  {name}: reads back {len(back)}, {len(back) - sum(back)} wrong | checks a part on {len(ask['check'])}, needless"
              f" {sum(ask['check'])} | asks again on {len(ask['ask again'])}, needless {sum(ask['ask again'])}")
    none = [t for (s, _), t in second.items() if s == "nonumber"]
    print(f"no-number clips: fihrIA finds a number in {sum(bool(fix(t)) for t in none)} of {len(none)}")


if __name__ == "__main__":
    assert ask_again("خمسة وربعين", "ستة وربعين") and not ask_again("خمسة وربعين", "45")
    assert ask_again("خمسة وربعين", "45", "card")  # they agree, but a card has 16 digits
    card = "1234 5678 9012 3456"
    assert ask_again(card, "06 " + card, "card") and not ask_again(card, "06 " + card, "card", True)
    assert ask_again(card, "06 1234 5678 9012 3457", "card", True) and ask_again(card, "9012 3456", "card", True)
    assert ask_again("45", "645", "amount", True)  # short amounts still need an exact match
    main()
