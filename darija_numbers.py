"""Digits -> how a Moroccan says them in Darija (Arabic script).

Word forms follow DODa semantic categories/numbers.csv (raw/doda_numbers.csv).
Run this file to self-check.
"""
import random

UNITS = ["صفر", "واحد", "جوج", "تلاتة", "ربعة", "خمسة", "ستة", "سبعة", "تمنية", "تسعود"]
UNITS_ALT = {0: ["زيرو"], 9: ["تسعة"]}  # spoken variants, picked at random
TEENS = ["عشرة", "حضاش", "طناش", "طلطاش", "ربعطاش", "خمسطاش", "سطاش", "سبعطاش", "تمنطاش", "تسعطاش"]
TENS = {2: "عشرين", 3: "تلاتين", 4: "ربعين", 5: "خمسين", 6: "ستين", 7: "سبعين", 8: "تمانين", 9: "تسعين"}
HUNDREDS = {1: "مية", 2: "ميتين", 3: "تلتمية", 4: "ربعمية", 5: "خمسمية",
            6: "ستمية", 7: "سبعمية", 8: "تمنمية", 9: "تسعمية"}
THOUSANDS = {1: "ألف", 2: "ألفين", 3: "تلت آلاف", 4: "ربع آلاف", 5: "خمس آلاف",
             6: "ست آلاف", 7: "سبع آلاف", 8: "تمن آلاف", 9: "تسع آلاف"}
AND = "و"


def digit(d, rng=None):
    if rng and d in UNITS_ALT and rng.random() < 0.5:
        return rng.choice(UNITS_ALT[d])
    return UNITS[d]


def below_100(n, rng=None):
    if n < 10:
        return digit(n, rng)
    if n < 20:
        return TEENS[n - 10]
    t, u = divmod(n, 10)
    if u == 0:
        return TENS[t]
    unit = "تنين" if u == 2 else UNITS[u]  # 22 = tnayn w 3chrin, not jouj
    return f"{unit} {AND} {TENS[t]}"


def number(n, rng=None):
    """0..999999 as one Darija number: 2350 -> ألفين و تلتمية و خمسين."""
    assert 0 <= n < 1_000_000
    if n < 100:
        return below_100(n, rng)
    parts = []
    th, rest = divmod(n, 1000)
    if th:
        parts.append(THOUSANDS[th] if th < 10 else f"{number(th)} ألف")
    h, r = divmod(rest, 100)
    if h:
        parts.append(HUNDREDS[h])
    if r:
        parts.append(below_100(r))
    return f" {AND} ".join(parts)


def group(s, rng=None):
    """A digit chunk said as a number, leading zeros said one by one: '06' -> صفر ستة."""
    zeros = len(s) - len(s.lstrip("0"))
    if zeros == len(s):
        return " ".join(digit(0, rng) for _ in s)
    words = [digit(0, rng) for _ in range(zeros)] + [number(int(s[zeros:]), rng)]
    return " ".join(words)


def say(digits, chunk, rng=None):
    """chunk=1: digit by digit, 2: pairs, 4: groups of four."""
    return "، ".join(group(digits[i:i + chunk], rng) for i in range(0, len(digits), chunk))


# ---- made-up numbers ----

def fake_phone(rng):
    return rng.choice(["06", "07", "05"]) + "".join(rng.choice("0123456789") for _ in range(8))


def luhn_ok(s):
    total = 0
    for i, ch in enumerate(reversed(s)):
        d = int(ch)
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def fake_card(rng):
    """16 digits that fail the Luhn check, so they can never be a real card."""
    while True:
        s = rng.choice("3456") + "".join(rng.choice("0123456789") for _ in range(15))
        if not luhn_ok(s):
            return s


def fake_amount(rng):
    return rng.choice([rng.randint(10, 99) * 10, rng.randint(1, 50) * 100, rng.randint(100, 20000)])


if __name__ == "__main__":
    assert number(0) == "صفر"
    assert number(11) == "حضاش"
    assert number(22) == "تنين و عشرين"
    assert number(34) == "ربعة و تلاتين"
    assert number(70) == "سبعين"
    assert number(100) == "مية"
    assert number(250) == "ميتين و خمسين"
    assert number(2350) == "ألفين و تلتمية و خمسين"
    assert number(15000) == "خمسطاش ألف"
    assert number(1005) == "ألف و خمسة"
    assert group("06") == "صفر ستة"
    assert group("00") == "صفر صفر"
    assert group("0034") == "صفر صفر ربعة و تلاتين"
    assert say("0612345678", 2) == "صفر ستة، طناش، ربعة و تلاتين، ستة و خمسين، تمنية و سبعين"
    assert say("123", 1) == "واحد، جوج، تلاتة"
    assert say("4539", 4) == "ربع آلاف و خمسمية و تسعود و تلاتين"
    assert luhn_ok("4539578763621486") and not luhn_ok("4539578763621487")
    rng = random.Random(0)
    assert all(not luhn_ok(fake_card(rng)) for _ in range(200))
    assert all(len(fake_phone(rng)) == 10 for _ in range(50))
    print("darija_numbers: all checks pass")
