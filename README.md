# Nesma

**Sirocco hears. Nesma turns what it heard into a number you can check.**

Nesma sits on top of [Sirocco-ASR-v1](https://huggingface.co/AI71ai/Sirocco-ASR-v1), a speech model, for card numbers,
reference numbers and amounts spoken in Moroccan Darija. It does not retrain Sirocco.

## Version 1
1. **Number Fixer** (`number_fixer.py`): Darija number words to digits ("خمسة وربعين" → 45).
2. **Digit count** (`nesma.py`): wrong length for what was asked → ask the caller again.
3. **Read-back**: everything else is repeated to the caller before any action. This is the calling app's job; Nesma returns the instruction.

```python
from nesma import nesma
nesma("خمسة وربعين، ستة وسبعين", "amount")   # ("4576", "read back")
nesma("خمسة وربعين، ستة وسبعين", "card")     # ("4576", "ask again")
```

## Results (pilot: 58 clips, 6 speakers)
Whole number right, every digit, on real speakers. Phone audio is simulated (8 kHz).

| | Phone | Clean |
|---|---|---|
| Sirocco alone (`digits=True`, digits as written) | 5 of 58 (9%) | 11 of 58 (19%) |
| Sirocco `digits=True` + Number Fixer | 33 of 58 (57%) | 37 of 58 (64%) |
| **Nesma v1** (`digits=False` + Number Fixer) | **52 of 58 (90%)** | **55 of 58 (95%)** |
| Nesma v1, numbers that pass the digit count | 52 of 56 (93%) | 55 of 57 (96%) |

On 40 clips with no number in them, neither one invented a number.

**How to read this**
- Nesma does not make Sirocco hear better. Sirocco often hears the number but writes some or all of it as words.
- Some Number Fixer bugs were found on these same clips and fixed, so 90% is probably a little high.
- On phone audio, 4 wrong numbers still have the right length. The read-back is there to catch them; it has not been tested with real callers.

## What did not work: the error score
`error_score.py` is a logistic regression that predicts whether a number is wrong. Trained on synthetic voices, it did
not transfer to real ones, so it is **not part of v1**. AUROC, higher is better, 0.5 is guessing:

| | Sirocco's confidence | Error score |
|---|---|---|
| Synthetic clips | 0.70 | 0.94 |
| Real public clips (8 wrong of 139) | 0.97 | 0.83 |
| Pilot clips (6 wrong of 58) | 0.64 | 0.43 |

The pilot clips were looked at several times while building it, so this is not a clean held-out test.

## Run
```
python number_fixer.py     # self-check, no dependencies
python nesma.py            # self-check
python score_baseline.py   # needs the recordings' outputs
python error_score.py      # needs numpy and the same outputs
```
The recordings and transcripts are not in this repo, apart from a few test sentences with made-up numbers. `sirocco_modal.py` runs Sirocco on a Modal GPU.
Check Sirocco's own licence before using it.
