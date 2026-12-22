"""Nesma v1: Sirocco's transcript -> the digits, and whether to read them back or ask the caller again.

    from nesma import nesma
    nesma("خمسة وربعين، ستة وسبعين", "amount")  -> ("4576", "read back")

A right digit count does not prove the number is right, so nothing is ever accepted without the read-back.
"""
from number_fixer import fix

LENGTH = {"card": (16, 16), "ref": (8, 8), "phone": (10, 10), "amount": (1, 6)}  # digits expected, by what was asked


def nesma(text, kind):
    digits = fix(text)
    lo, hi = LENGTH[kind]
    return digits, "read back" if lo <= len(digits) <= hi else "ask again"


if __name__ == "__main__":
    assert nesma("خمسة وربعين، ستة وسبعين", "amount") == ("4576", "read back")
    assert nesma("خمسة وربعين، ستة وسبعين", "card") == ("4576", "ask again")
    assert nesma("السلام عليكم", "amount") == ("", "ask again")
    print("nesma: all checks pass")
