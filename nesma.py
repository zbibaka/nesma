"""Nesma v1: Sirocco's transcript -> the digits, and whether to read them back or ask the caller again.

    from nesma import nesma
    nesma("خمسة وربعين، ستة وسبعين", "amount")  -> ("4576", "read back")

EXPERIMENTAL, cards only, last changed on 2026-12-23 after seeing 102 cards and not confirmed on new ones:
- `again`, what Sirocco heard in changed copies of the same clip (`listen_again.py`), a list of texts. If one gives a different
  number, the action is "check": read the number back and have the caller confirm the groups of 4 that `doubtful` returns,
  instead of repeating all 16 digits. (Until 2026-12-22 this was a second model, fihrIA: weaker, and twice the needless checks.)
- `confidence`, Sirocco's own. Under MIN_CONF means "ask again".

A right digit count does not prove the number is right, so nothing is ever accepted without the read-back.
"""
from number_fixer import fix

LENGTH = {"card": (16, 16), "ref": (8, 8), "phone": (10, 10), "amount": (1, 6)}  # digits expected, by what was asked
MIN_CONF = 0.6


def doubtful(digits, others):
    """Card groups of 4 (0 to 3) where another answer of the same length differs. An answer with extra or missing digits is
    usually garbled sound and cannot say where: one is ignored, two make every group doubtful if nothing else does."""
    same = [o for o in others if len(o) == len(digits)]
    spots = {i // 4 for o in same for i in range(len(digits)) if digits[i] != o[i]}
    if not spots and len(others) - len(same) >= 2:
        return list(range((len(digits) + 3) // 4))
    return sorted(spots)


def nesma(text, kind, again=None, confidence=None):
    digits = fix(text)
    lo, hi = LENGTH[kind]
    if not lo <= len(digits) <= hi or (kind == "card" and confidence is not None and confidence < MIN_CONF):
        return digits, "ask again"
    if kind == "card" and doubtful(digits, [fix(t) for t in again or []]):
        return digits, "check"
    return digits, "read back"


if __name__ == "__main__":
    assert nesma("خمسة وربعين، ستة وسبعين", "amount") == ("4576", "read back")
    assert nesma("خمسة وربعين، ستة وسبعين", "card") == ("4576", "ask again")
    assert nesma("السلام عليكم", "amount") == ("", "ask again")
    card = "1234 5678 9012 3456"
    other = "1234 5678 9012 3457"
    assert nesma(card, "card", [card, card])[1] == "read back"
    assert nesma(card, "card", [card, other])[1] == nesma(card, "card", ["", ""])[1] == "check"
    d = fix(card)
    assert doubtful(d, []) == doubtful(d, [d]) == []
    assert doubtful(d, [d, "1234567890123457", "9234567890123456"]) == [0, 3]
    assert doubtful(d, ["", "06" + d]) == doubtful(d, ["2345678901234561"]) == [0, 1, 2, 3]
    assert doubtful(d, [d, "06" + d]) == [] and doubtful(d, ["", "", "1234567890123457"]) == [3]
    assert nesma("45", "amount", ["46"], 0.1)[1] == "read back"  # both checks are for cards only
    assert nesma(card, "card", [card], 0.59)[1] == "ask again" and nesma(card, "card", [card], 0.6)[1] == "read back"
    assert nesma(card, "card", [other], 0.99)[1] == "check"
    assert nesma("1234", "card", ["1234"])[1] == "ask again"  # wrong count: repeat everything
    print("nesma: all checks pass")
