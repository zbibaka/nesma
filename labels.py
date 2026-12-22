"""Training label for the error score: is the number Sirocco delivered wrong? Decided 2026-12-21 (with Astra).

wrong = fix(Sirocco text) != the true digits. The true digits, by row (None = row not used):
- synthetic card / amount / phone: the stored digits, only where fix(reference text) gives exactly them.
  Drops 412 phone sentences that also say other numbers ("400 درهم") and 7 with a glued word ("النمرةزيرو").
- real dev (DODa, DVOICE): fix(reference text), hand-checked 2026-12-21. EXCLUDE_REAL = no number,
  fractions and times (ربع ساعة, تسعود وربع), idioms (مية فالمية, شفت سبع = a lion), and phrases where
  واحد is not a digit (عشرين واحد = twenty people, واحد ولا جوج = one or two).
- French words: none until the Number Fixer reads French.
JEDDA is not labelled here: it is scored strictly against its human-checked digits.
"""
from number_fixer import fix

EXCLUDE_REAL = {
    "dvoice_be4c7136", "dvoice_2e2d63d9", "dvoice_91ab3c8e",
    "doda_00000_00083", "doda_00000_00097", "doda_00000_01291", "doda_00001_00699", "doda_00001_00862",
    "doda_00001_01035", "doda_00001_02073", "doda_00002_00774", "doda_00002_00777", "doda_00002_01660",
    "doda_00002_02140", "doda_00003_00249", "doda_00003_00319", "doda_00003_01060", "doda_00003_02296",
    "doda_00004_00540", "doda_00004_00542", "doda_00004_00546", "doda_00004_00547", "doda_00004_00548",
    "doda_00004_00549", "doda_00004_00550", "doda_00004_00551", "doda_00004_00580", "doda_00004_00581",
    "doda_00004_00582", "doda_00004_00583", "doda_00004_00585", "doda_00004_00586", "doda_00004_00945",
    "doda_00004_01029", "doda_00004_01401",
}


def truth(row):
    """The digits the clip really says, or None when the row is not used for the error score."""
    if row["kind"] == "fr_word":
        return None
    if row["origin"] == "real":
        return None if row["id"] in EXCLUDE_REAL else fix(row["text"]) or None
    return row["digits"] if fix(row["text"]) == row["digits"] else None


def wrong(row, hyp_text):
    """True if the number taken from Sirocco's text is wrong, None if the row is not used."""
    t = truth(row)
    return None if t is None else fix(hyp_text) != t


if __name__ == "__main__":
    import json
    from collections import Counter
    from pathlib import Path
    rows = [json.loads(l) for l in open(Path(__file__).parent / "out" / "manifest.jsonl", encoding="utf-8")]
    assert len(EXCLUDE_REAL) == 35 and EXCLUDE_REAL <= {r["id"] for r in rows}
    used = Counter((r["split"], r["origin"], r["kind"]) for r in rows if truth(r) is not None)
    all_ = Counter((r["split"], r["origin"], r["kind"]) for r in rows)
    for k in sorted(all_):
        print(f"{'/'.join(k):28s} {used[k]:5d} of {all_[k]:5d} used")
    assert used[("dev", "real", "real")] == 139
    r = {"kind": "card", "origin": "synthetic", "digits": "12", "text": "واحد، جوج"}
    assert wrong(r, "واحد جوج") is False and wrong(r, "واحد تلاتة") is True
    print("labels: all checks pass")
