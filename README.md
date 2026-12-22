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

**Experimental, off by default: card alarm.** Give Nesma what a second speech model
([fihrIA-ASR-1.7B](https://huggingface.co/fihriaLab/fihrIA-ASR-1.7B)) heard on the same clip. For cards, if the two numbers
differ, it asks again. Other numbers ignore it.

```python
nesma(sirocco_text, "card", second_text=fihria_text)
```

| Pilot, phone audio, 58 clips | Read back | of those, wrong | Asks again | of those, needless |
|---|---|---|---|---|
| Nesma v1 | 56 | 4 | 2 | 0 |
| Nesma v1 + card alarm | 49 | **0** | 9 | 3 |

The alarm's rule was tuned on these same clips, so this is optimistic.

**Fresh test (code of ebb6d6d, one speaker, 21 new card recordings made with the demo):**

| | Read back | of those, wrong | Asks again | of those, needless |
|---|---|---|---|---|
| Nesma v1 | 18 | 6 | 3 | 0 |
| Nesma v1 + card alarm | 9 | **1** | 12 | 4 |

The alarm caught 8 of 9 wrong numbers. Sirocco's confidence at the same ask-again rate lets 2 through instead of 1, too close
to call on 21 cards. The cost is high: it asks again on more than half the cards. In 5 of the 9, both models heard the same
number at the point of the mistake, so some may have been misread aloud; those labels are being checked.

The test also exposed missing spellings in the Number Fixer (أربع آلاف was read as 1000; ستتاعش, ثلاثون and تسعمئة were
unknown). After fixing them: Sirocco is right on 13 of 21, and the alarm catches 6 of 8, with 5 needless. It misses one more
because one of its catches was only that Fixer bug on fihrIA's side. The pilot results do not change.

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
| Real public clips (6 wrong of 139) | 0.96 | 0.81 |
| Pilot clips (6 wrong of 58) | 0.64 | 0.45 |

The pilot clips were looked at several times while building it, so this is not a clean held-out test.

## What did not work: a second model as the alarm
`second_model.py`: [fihrIA-ASR-1.7B](https://huggingface.co/fihriaLab/fihrIA-ASR-1.7B) hears the same clip, and a different
number means "ask again". The rule was committed before the run (f8b9a7b) and had to beat Sirocco's confidence at the same
ask-again rate on both sets. **It failed that test:**

| | Asks again | Needlessly | Wrong let through | Sirocco's confidence, same rate |
|---|---|---|---|---|
| Pilot clips (6 wrong of 58) | 27 (47%) | 21 | **0** | 3 |
| Real public clips (8 wrong of 139) | 37 (27%) | 33 | 4 | **0** |

After three Number Fixer bugs found on the public clips were fixed, that second row is 34 asks (24%), 32 needless, 4 of 6 let
through, against 0 for confidence. The conclusion is the same.

It catches every wrong number in the pilot but asks again on nearly half the calls. On clips of about a second it often
invents a whole greeting, and on cards it often adds "06" or "00:00" in front.

**Rule 2: ignore extra digits fihrIA adds in front of long numbers (8+ digits).** Same pilot clips:

| | Asks again | Needlessly | Wrong let through | Sirocco's confidence, same rate |
|---|---|---|---|---|
| All 58 clips (6 wrong) | 19 (33%) | 13 | 0 | 3 |
| Cards only, 22 clips (5 wrong) | 8 (36%) | 3 | 0 | 3 |

This rule was written after seeing these clips, so the scores are optimistic. It is in `nesma.py` for cards only, as an experimental option. It changes nothing
on the public clips, which have no long numbers. It needs new card recordings to confirm it.

## Run
```
python number_fixer.py     # self-check, no dependencies
python nesma.py            # self-check
python score_baseline.py   # needs the recordings' outputs
python error_score.py      # needs numpy and the same outputs
python demo.py             # live demo at http://localhost:8710, needs ffmpeg and a Modal login
```
The recordings and transcripts are not in this repo, apart from a few test sentences with made-up numbers. `sirocco_modal.py` runs Sirocco on a Modal GPU.
Check Sirocco's own licence before using it.

**Live demo:** read out the random number on the page and watch what Sirocco hears, what fihrIA hears and what Nesma decides.
It runs on your machine only and turns the voice into phone-quality sound like the test clips. A recording is kept only if you
press Save (`out/demo/`, never in this repo); the page then scores the card alarm on the saved ones. It uses two
Modal GPUs while open; stop it with Ctrl+C. They also switch off after 5 idle minutes.
