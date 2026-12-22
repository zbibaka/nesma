"""Nesma v1: Sirocco's transcript -> the digits, and whether to read them back or ask the caller again.

    from nesma import nesma
    nesma("خمسة وربعين، ستة وسبعين", "amount")  -> ("4576", "read back")

EXPERIMENTAL card alarm: pass what a second speech model (fihrIA-ASR-1.7B) heard as `second_text`. For cards, a different
number means "ask again". Other kinds ignore it.
Also EXPERIMENTAL: pass Sirocco's `confidence`. For cards, under MIN_CONF means "ask again": both models can mishear the same
way, and then only a low confidence shows it. Chosen on 2026-12-22 after seeing 42 cards, not confirmed on new ones.

A right digit count does not prove the number is right, so nothing is ever accepted without the read-back.
"""
from number_fixer import fix

LENGTH = {"card": (16, 16), "ref": (8, 8), "phone": (10, 10), "amount": (1, 6)}  # digits expected, by what was asked
MIN_CONF = 0.6


def same_number(digits, second):
    """fihrIA often adds "06" or "00:00" in front of long numbers, so with 8+ digits compare only the end."""
    return digits == (second[-len(digits):] if len(digits) >= 8 else second)


def nesma(text, kind, second_text=None, confidence=None):
    digits = fix(text)
    lo, hi = LENGTH[kind]
    ok = lo <= len(digits) <= hi
    if kind == "card" and second_text is not None:
        ok = ok and same_number(digits, fix(second_text))
    if kind == "card" and confidence is not None:
        ok = ok and confidence >= MIN_CONF
    return digits, "read back" if ok else "ask again"


if __name__ == "__main__":
    assert nesma("خمسة وربعين، ستة وسبعين", "amount") == ("4576", "read back")
    assert nesma("خمسة وربعين، ستة وسبعين", "card") == ("4576", "ask again")
    assert nesma("السلام عليكم", "amount") == ("", "ask again")
    card = "1234 5678 9012 3456"
    assert nesma(card, "card", "06 " + card)[1] == "read back"  # extra digits in front are ignored
    assert nesma(card, "card", "1234 5678 9012 3457")[1] == nesma(card, "card", "")[1] == "ask again"
    assert nesma("45", "amount", "46", 0.1)[1] == "read back"  # both checks are for cards only
    assert nesma(card, "card", card, 0.59)[1] == "ask again" and nesma(card, "card", card, 0.6)[1] == "read back"
    assert nesma(card, "card", "1234 5678 9012 3457", 0.99)[1] == "ask again"
    print("nesma: all checks pass")
