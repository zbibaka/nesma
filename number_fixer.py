"""Number Fixer: a Sirocco transcript -> the digits the caller said, or "" when no number was said.

Never invents: words that are only sometimes numbers (واحد "someone", ربع "a quarter", ست "a lady", ...) count
only next to a sure number word. Run this file to self-check.
"""
import re

AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def norm(w):
    w = re.sub(r"[\u064B-\u0652\u0640]", "", w)  # harakat, shadda, tatweel
    w = w.translate(str.maketrans("أإآةىثئ", "اااهيتي")).translate(AR_DIGITS)
    return w.replace("مايه", "ميه")  # مئة and مائة are ميه too


UNITS = {"صفر": 0, "زيرو": 0, "جوج": 2, "زوج": 2, "تنين": 2, "تناين": 2, "اتنين": 2, "تلاته": 3, "ربعه": 4, "اربعه": 4,
         "خمسه": 5, "سته": 6, "سبعه": 7, "تمنيه": 8, "تمانيه": 8, "تمني": 8, "تسعه": 9, "تسعود": 9, "تسود": 9, "عشره": 10}
TENS = {"عشرين": 20, "تلاتين": 30, "ربعين": 40, "اربعين": 40, "خمسين": 50, "ستين": 60, "سبعين": 70,
        "تمانين": 80, "تسعين": 90}
TENS |= {w[:-2] + "ون": v for w, v in TENS.items()}  # ثلاثون, the standard Arabic spelling
HUNDREDS = {"ميه": 100, "ميا": 100, "مايه": 100, "ميتين": 200, "ميتان": 200, "متين": 200, "تلتميه": 300, "تلاتميه": 300, "ربعميه": 400, "اربعميه": 400, "خمسميه": 500,
            "ستميه": 600, "سبعميه": 700, "تمنميه": 800, "تمانميه": 800, "تسعميه": 900}
TEEN_STEMS = {"رب": 14, "حد": 11, "حض": 11, "احد": 11, "طن": 12, "اطن": 12, "اتن": 12, "تن": 12, "تلط": 13, "طلط": 13,
              "ربع": 14, "اربع": 14, "خمس": 15, "سط": 16, "ست": 16, "سبع": 17, "تمن": 18, "تمان": 18, "تسع": 19}
TEEN_ENDS = ["طاعش", "تاعش", "طاشر", "تاشر", "طاش", "تاش", "اعش", "اش", "عش"]
SHORT = {"تلت": 3, "تلات": 3, "ربع": 4, "اربع": 4, "خمس": 5, "ست": 6, "سبع": 7, "تمن": 8, "تمان": 8, "تسع": 9}
STEMS = {**SHORT, "تمني": 8, "تماني": 8}  # before الاف or ميه: تمانيالاف, تمنيميه
WEAK = {"واحد": 1, "عشر": 10, **SHORT}  # numbers only beside a sure number word
# not numbers here on purpose (two readings, so no guessing): تسالاف (6000 or 9000), تسميه (600 or 900)
X1000 = {"الف", "الاف", "لاف"}


def value(w):
    """(value, strong) for one normalized token, or (multiplier, None) for الف/ميات, or None."""
    if w.isdigit():
        return int(w), True
    for table in (UNITS, TENS, HUNDREDS):
        if w in table:
            return table[w], True
        if w.endswith("ا") and w[:-1] + "ه" in table:  # ستا, تلاتا, تمانيا: the same number before the next word
            return table[w[:-1] + "ه"], True
    if w in ("الفين", "الفان"):
        return 2000, True
    for end in TEEN_ENDS:
        if w.endswith(end) and w[: -len(end)] in TEEN_STEMS:
            return TEEN_STEMS[w[: -len(end)]], True
    m = re.fullmatch(r"(.+?)(ا?ل?اف|الف|ميه)", w)  # خمسالاف, تلتلاف, ستالاف, خمسالف
    if m and m.group(1) in STEMS:
        return STEMS[m.group(1)] * (100 if m.group(2) == "ميه" else 1000), True
    if w in X1000:
        return 1000, None
    if w == "ميات":
        return 100, None
    if w in WEAK:
        return WEAK[w], False
    once = w[:1] + re.sub(r"(.)\1+", r"\1", w[1:])  # خمسالافف, ستمميه; the first letter may be "and" (وواحد)
    return value(once) if once != w and not w.isdigit() else None


def place(n):
    """Smallest non-zero place of n (500 -> 100, 0 -> infinity)."""
    if n == 0:
        return float("inf")
    p = 1
    while n % (p * 10) == 0:
        p *= 10
    return p


def fix(text):
    text = re.sub(r"(?<!\S)(و?(?:تلت|[أا]?ربع|خمس|ست|سبع|تمن|تسع))\s+(?=مي[اةه](?!\w))", r"\1", text)  # تلت ميا = تلتمية
    toks = []  # (value, strong, joined_by_wa, separated_before)
    sep, wa = False, False
    for raw in re.split(r"(\s+|[،,.؛;:؟?!\-])", text):
        if not raw or raw.isspace():
            continue
        if re.fullmatch(r"[،,.؛;:؟?!\-]", raw):
            sep = True
            continue
        if re.search(r"[A-Za-z]", raw) and re.search(r"\d", raw):  # Arabizi (3ndha, t9ila): digits are letters
            toks.append(None)
            sep, wa = False, False
            continue
        for piece in re.findall(r"\d+|\D+", norm(raw)):
            if piece in ("و", "او"):  # Sirocco writes the Darija "w" as أو too
                wa = True
                continue
            v = value(piece)
            if v is None and piece.startswith("و") and len(piece) > 1:
                v = value(piece[1:])
                if v is not None:
                    wa, piece = True, piece[1:]
            if v is None:
                toks.append(None)  # a word: ends the number
                sep, wa = False, False
                continue
            toks.append((v[0], v[1], wa, sep, piece))
            sep, wa = False, False
    # a weak word counts only inside a run (no other words between) that has a sure number word
    runs, cur = [], []
    for t in toks + [None]:
        if t is None:
            if cur:
                runs.append(cur)
            cur = []
        else:
            cur.append(t)
    out = []
    for run in runs:
        if not any(t[1] is not False for t in run):  # الف alone is a sure number
            continue
        nums = []  # [total, last component, digit text if written as digits]
        for v, strong, wa, sep, piece in run:
            if strong is None:  # الف / ميات multiplies the number just said
                if nums and not wa and not sep and nums[-1][0] < 1000:
                    nums[-1] = [nums[-1][0] * v, nums[-1][0] * v, None]
                else:
                    nums.append([v, v, None])
                continue
            # shortcut: "700 33" said with no pause is read as 733, revisit if real callers say hundreds that way
            no_wa = nums and v and not piece.isdigit() and nums[-1][2] is None and nums[-1][1] >= 100 and v < place(nums[-1][0])
            if nums and (wa or no_wa) and not sep and nums[-1][0]:  # zero never adds up: صفر وتسعود = 0 9
                total, last, _ = nums[-1]
                if v < place(total) or (20 <= v <= 90 and v % 10 == 0 and 1 <= last <= 9 and v < place(total - last)):
                    nums[-1] = [total + v, v, None]
                    continue
            nums.append([v, v, piece if piece.isdigit() else None])
        out += [d if d is not None else str(t) for t, _, d in nums]
    return "".join(out)


if __name__ == "__main__":
    # from JEDDA (Sirocco's own spellings)
    assert fix("الرقم ديال الشكاية عشرة تسعود وعشرين تمنية وسبعين خمسة وسبعين.") == "10297875"
    assert fix("تمنية وخمسين، سبعة وتمانين، ستة وستين، ربعة وتلاتين") == "58876634"
    assert fix("الرقم ديال الشكاية 10 29 28 78 75") == "1029287875"
    assert fix("58، 87، 86، 34") == "58878634"
    assert fix("خلصت بلاكارت، خمسالاف وخمسمية وسبعة وسبعين") == "5577"
    assert fix("ألفين و تلتمية و خمسين درهم") == "2350"
    assert fix("خمسطاش ألف") == "15000"
    assert fix("تلت آلاف و خمسة") == "3005"
    assert fix("أربع آلاف وتسعمية درهم.") == "4900" and fix("أربع ميا") == "400" and fix("ربع ألف") == "4000"  # was 1900
    assert fix("واحد وثمانين، ستتاعش، خمسة وعشرين") == "811625" and fix("خمستاعش") == "15" and fix("تسعة آلاف وثلاثون") == "9030"
    assert fix("ألف وتسعمئة وسبعة وثمانين") == "1987" and fix("ثلاثمائة") == "300" and fix("مئتان وتسعون") == "290" and fix("تناين وتسعين، ثلاثة وتسعين") == "9293"
    assert fix("تسعالف ومية وثنين وستين، ثمانالاف وثمانميه وثمانتاش") == "91628818"
    assert fix("تمانيالاف وتمنميه، تمنيالاف ومتين") == "88008200" and fix("خمسالافف وستمميه وربطاش") == "5614"
    assert fix("سبعميه ثلاثة وثلاثين") == "733" and fix("سبعميه، ثلاثة وثلاثين") == "70033" and fix("تسعالاف سبعمية وتنين وستين") == "9762"
    assert fix("خمسالاف صفر تلاتة") == "500003" and fix("عشرين وواحد") == "21" == fix("واحد وعشرين")  # zero is said on its own
    assert fix("صفر ستة، طناش") == "0612"
    assert fix("ستا تلطاعش ثمانية") == "6138"
    assert fix("ستة تسعود جوج ستة") == "6926"
    assert fix("واحد، جوج، تلاتة") == "123"
    assert fix("٤٥ ٣٩") == "4539"
    assert fix("خمسمية و7") == "507"
    assert fix("صفر وتسعود، حداش") == "0911"
    assert fix("خلصت ألف أو مية درهم") == "1100"
    assert fix("تقطعو لي ألف درهم") == "1000"
    assert fix("حولت تلت آ تلت آلاف درهم") == "3000"
    assert fix("تمني وتمانين") == "88"
    assert fix("khti 3ndha puce زيرو خمسة، تلاتة و ربعين") == "0543"
    assert fix("تلت ميا") == "300" and fix("ربع ميا") == "400" and fix("ألف أو خمس ميا") == "1500"
    assert fix("ألف وخمس ميه.") == "1500" and fix("ثلاثميه.") == "300"
    assert fix("هادي 8 و 35") == "835" and fix("تمنية وخمسة وتلاتين") == "835" and fix("8 و 30") == "38"
    # no number said -> "" (no bluffing)
    for s in ["كيداير لاباس", "السلام عليكم، بغيت نبلوكي الكارط ديالي", "لا ماشي هداك", "واحد كبير",
              "غير واحد ما قلت لك", "ربع ساعة و نجي", "ست الحسن", "تسمية ديال الولد", "سبع ديال الغابة", ""]:
        assert fix(s) == "", (s, fix(s))
    print("number_fixer: all checks pass")
