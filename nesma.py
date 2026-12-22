"""Nesma v1: Sirocco's transcript -> the digits, and whether to read them back or ask the caller again.

    from nesma import nesma
    nesma("خمسة وربعين، ستة وسبعين", "amount")  -> ("4576", "read back")

EXPERIMENTAL, cards only, chosen on 2026-12-22 after seeing 73 cards and not confirmed on new ones:
- `second_text`, what a second speech model (fihrIA-ASR-1.7B) heard. A different number means "check": read the number back and
  have the caller confirm the groups of 4 that `doubtful` returns, instead of repeating all 16 digits.
- `confidence`, Sirocco's own. Under MIN_CONF means "ask again".

A right digit count does not prove the number is right, so nothing is ever accepted without the read-back.
"""
from difflib import SequenceMatcher

from number_fixer import fix

LENGTH = {"card": (16, 16), "ref": (8, 8), "phone": (10, 10), "amount": (1, 6)}  # digits expected, by what was asked
MIN_CONF = 0.6


def same_number(digits, second):
    """fihrIA often adds "06" or "00:00" in front of long numbers, so with 8+ digits compare only the end."""
    return digits == (second[-len(digits):] if len(digits) >= 8 else second)


def doubtful(digits, second):
    """Card groups of 4 (0 to 3) where the second model heard something else."""
    if same_number(digits, second):
        return []
    spots = set()
    for op, i, j, _, _ in SequenceMatcher(None, digits, second, autojunk=False).get_opcodes():
        if op != "equal" and j > 0:  # j == 0: only extra digits in front, ignored
            spots |= set(range(i, j)) or {max(i - 1, 0)}  # extra digits: doubt the one before them
    return sorted({i // 4 for i in spots})


def nesma(text, kind, second_text=None, confidence=None):
    digits = fix(text)
    lo, hi = LENGTH[kind]
    if not lo <= len(digits) <= hi or (kind == "card" and confidence is not None and confidence < MIN_CONF):
        return digits, "ask again"
    if kind == "card" and second_text is not None and not same_number(digits, fix(second_text)):
        return digits, "check"
    return digits, "read back"


if __name__ == "__main__":
    assert nesma("خمسة وربعين، ستة وسبعين", "amount") == ("4576", "read back")
    assert nesma("خمسة وربعين، ستة وسبعين", "card") == ("4576", "ask again")
    assert nesma("السلام عليكم", "amount") == ("", "ask again")
    card = "1234 5678 9012 3456"
    assert nesma(card, "card", "06 " + card)[1] == "read back"  # extra digits in front are ignored
    assert nesma(card, "card", "1234 5678 9012 3457")[1] == nesma(card, "card", "")[1] == "check"
    d = fix(card)
    assert doubtful(d, "06" + d) == [] and doubtful(d, "1234567890123457") == [3] and doubtful(d, "") == [0, 1, 2, 3]
    assert doubtful(d, "00001234578890123456") == [1] and doubtful(d, "12345678890123456") == [1]
    assert nesma("45", "amount", "46", 0.1)[1] == "read back"  # both checks are for cards only
    assert nesma(card, "card", card, 0.59)[1] == "ask again" and nesma(card, "card", card, 0.6)[1] == "read back"
    assert nesma(card, "card", "1234 5678 9012 3457", 0.99)[1] == "check"
    assert nesma("1234", "card", "1234")[1] == "ask again"  # wrong count: repeat everything
    print("nesma: all checks pass")
