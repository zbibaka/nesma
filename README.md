# Nesma

**Sirocco hears. Nesma turns what it heard into a number you can check.**

[**Yaqin: try it and see how it works**](https://zbibaka.github.io/nesma/) · [Video, benchmark and live converter](https://huggingface.co/spaces/zbibaka/nesma) · [JEDDA, the recordings](https://huggingface.co/datasets/zbibaka/jedda) · [Yaqin, the model](https://huggingface.co/zbibaka/yaqin) · [Yaqin in your browser, typed](https://huggingface.co/spaces/zbibaka/yaqin) · [Yaqin, the training sentences](https://huggingface.co/datasets/zbibaka/yaqin)

| 58 real recordings, 6 speakers, simulated phone sound | Whole number right |
|---|---|
| Sirocco's own digits mode | 5 of 58 |
| **Sirocco + Nesma** | **52 of 58** |

Sirocco hears 52 of them right but writes them as words. Nesma writes the digits. It is a pilot, and some rules were fixed on these same
clips, so 52 is probably a little high. Everything that failed is listed below too.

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

**Experimental, off by default: card check.** Sirocco hears three changed copies of the same clip (0.8x, 0.9x and 1.1x speed;
`listen_again.py`). If an answer changes, it was guessing, and the action is `"check"`: read the number back and have
the caller confirm only the groups of 4 in `doubtful(digits, other_digits)`. An answer with extra or missing digits is usually
garbled sound: one is ignored, two make all four groups doubtful if nothing else does. If Sirocco is under 60% sure, the action is
`"ask again"`. Other kinds of numbers ignore both.

```python
nesma(sirocco_text, "card", again=[text_1, text_2, text_3], confidence=sirocco_confidence)
```

| 102 cards, explored on these same cards | Read back normally | Check a part | Repeat all 16 digits |
|---|---|---|---|
| Sirocco right (81) | 73 | 7 | 1 |
| Sirocco wrong (21) | **6** | 8 | 7 |

- All 8 checks on wrong cards include the mistake. A mistake Sirocco makes every time cannot be caught this way; only the caller can.
- **Fresh test 3 (30 new cards, one speaker): the previous rule failed.** It counted any different answer, whatever its length. The
  limits were fixed before recording: at most 1 in 4 right cards checked or repeated, at most 1 wrong card with no warning or a check
  that misses the mistake. As recorded: Sirocco right on 20 of 29 (one card was misread aloud with 17 digits and is left out),
  **8 of 20 needless**, 1 missed. Four of the "wrong" cards were Number Fixer gaps (خمسالف, ثمانالاف, ثمانميه, ثمانتاش), fixed since.
- Rules compared on the same 102 cards, needless / right and missed / wrong: any of four answers differs 20/81 and 3/21; one garbled
  answer ignored 11/81 and 4/21; **the same without the muffled copy (current) 8/81 and 6/21**. These differences are a few cards.
- Each copy alone, right on 102 cards: 0.8x 83, 0.9x 81, muffled 75, 1.1x 72 (first answer: 81). Muffled was dropped: it raised more
  false alarms and caught almost nothing the others did not.
- **A weighted vote, in the next test beside the simple rule.** Each copy's answer (same, another 16 digits, garbled) gets a weight, the
  log of how much more often it happens on wrong cards than on right ones: `WEIGHTS` in `listen_again.py`. On these cards it has the
  same 8 needless and 5 missed instead of 6. That is one card, from weights learned on 14 wrong cards; resampling the cards changes even
  the order of the copies. So the weights are frozen and only scored, not used.
- It replaced a second model, fihrIA (below), which had twice the needless checks of the first version and needed its own GPU.
- Delay in the demo, one L4 GPU: about 1.7 s for the first answer, then 2.1 s when there were four copies (medians of 6 cards). The copies are
  made next to the GPU and heard in one batch; sent and heard one by one they took 6.6 s. Batching changed 8 of 308 answers on
  77 cards, but no decision and no doubtful group.
- **Fresh test 4 (27 new cards, short of the planned 30; labels not checked by ear): failed.** Limits fixed before recording, as in
  test 3. Sirocco right on 14 of 27; **7 of 14 needless** (limit 1 in 4), 1 missed (limit 1). The weighted vote gave the same result,
  so by the rule set beforehand it does not replace the simple one. The card check stays experimental and off. A re-check of the labels
  could not turn this into a pass.
- **Thousands ("6604") and pairs ("66 04"), 129 cards:** thousands right on 17 of 27, pairs 71 of 90. At least 3 of the 10 wrong
  thousands were heard correctly and lost by the Number Fixer (تمانيالاف, تمنيالاف, "سبعميه ثلاثة" without "و").
  Fixed since: thousands 20 of 27, all 122 demo clips 93 → 96 right, 2,561 Sirocco training transcripts 1,677 → 1,688, nothing became
  wrong. The card tables above were made with the converter of that day.
- No more card tests are planned. Every test here is small: showing that fewer than 1% of wrong cards slip through needs about 300 wrong cards with no miss.

### History: fihrIA as the card alarm (dropped 2026-12-23)
[fihrIA-ASR-1.7B](https://huggingface.co/fihriaLab/fihrIA-ASR-1.7B) heard the same clip; for cards, a different number raised the alarm.

| Pilot, phone audio, 58 clips | Read back | of those, wrong | Stopped (check or ask again) | of those, needless |
|---|---|---|---|---|
| Nesma v1 | 56 | 4 | 2 | 0 |
| Nesma v1 + card alarm | 49 | **0** | 9 | 3 |

The alarm's rule was tuned on these same clips, so this is optimistic.

**Fresh test 1 (one speaker, new card recordings made with the demo).** 21 cards, scored as actually spoken: where both models
heard the same other number, the speaker listened again and had misread 4 of 5. One of those had 17 digits, so it is left out
(Nesma asked again, as it should). The other 20:

| | Read back | of those, wrong | Asks again | of those, needless |
|---|---|---|---|---|
| Code as tested (ebb6d6d), no alarm | 18 | 5 | 2 | 0 |
| Code as tested (ebb6d6d), card alarm | 9 | **0** | 11 | 4 |
| After Number Fixer spelling fixes, no alarm | 18 | 4 | 2 | 0 |
| After Number Fixer spelling fixes, card alarm | 10 | **1** | 10 | 5 |

- The alarm catches most wrong cards but asks again on half of them.
- It is **not clearly better than Sirocco's own confidence** here: at the same ask-again rate, confidence also lets 1 through.
- The one miss is a real shared mistake: both models heard 30 instead of 32. The first run caught it only by luck, through a
  Number Fixer gap.
- Only the clips where both models agreed against the label were re-checked, which favours the models a little.

**Second card check, also experimental: Sirocco under 60% sure → ask again.** It covers the case above, where both models make
the same mistake. On the 20 fresh cards it catches that one (9 read back, 0 wrong) with no extra needless ask, and changes
nothing on the pilot clips. It was chosen after seeing those cards.

**Fresh test 2: the rule above, unchanged (a37c0f0), on 31 newer cards, same speaker.** Labels corrected by ear: the speaker
listened again, without knowing which number was on the page, to every card Sirocco got "wrong", and had misread 3 of 8.
Sirocco was right on 25, fihrIA on 13.

| | Read back | of those, wrong | Asks again | of those, needless |
|---|---|---|---|---|
| No second model, no confidence | 30 | 5 | 1 | 0 |
| Alarm + 60% check, as tested | 12 | **0** | 19 | **13** |

- No wrong number got through, but asking for all 16 digits again on 19 of 31 cards is too much for a caller.
- Listening to fihrIA only when Sirocco is under 85% sure cuts needless asks to 6 but lets 2 of 6 wrong cards through (4 of 11 on
  the 42 older cards): Sirocco is just as sure of its mistakes.

**So the alarm no longer asks for the whole number.** `"check"` confirms only the groups where the two models differ. Replayed
on all 73 cards (after one Number Fixer fix, "تناين" = 2), so not a fresh test:

| 73 cards, 16 wrong | Read back normally | Check a part | Repeat all 16 digits |
|---|---|---|---|
| Sirocco right (57) | 35 | 22 | **0** |
| Sirocco wrong (16) | **0** | 10 | 6 |

- In all 10 wrong cards sent to "check", the doubtful groups contained the mistake. Of the 32 checks, 19 ask about one group,
  8 about two, 1 about three and 4 about all four.
- Not tested: whether real callers correct a wrong group when asked.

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

## Nesma against fihrIA
[fihrIA-ASR-1.7B](https://huggingface.co/fihriaLab/fihrIA-ASR-1.7B) is another Darija speech model. Same recordings, whole number
right (`compare_fihria.py`):

| | Clips | **Nesma** (Sirocco + Number Fixer) | fihrIA alone, digits as written | fihrIA with every help |
|---|---|---|---|---|
| Pilot, phone | 58 | **52 (90%)** | 28 (48%) | 42 (72%) |
| Pilot, clean | 58 | **55 (95%)** | 30 (52%) | 47 (81%) |
| Demo recordings, phone, almost all cards, mostly one speaker | 122 | **96 (79%)** | 21 (17%) | 65 (53%) |
| Real public speech, short numbers | 139 | **133 (96%)** | 21 (15%) | 103 (74%) |

"Every help" is Nesma's Number Fixer, "zero" read as 0, and the "06" or "00:00" it adds in front of long numbers removed. That
last help was chosen after seeing its mistakes, and uses the length of the true number.

- **Alone, fihrIA beats Sirocco alone** on the pilot (28 against 5 of 58 on phone): it writes digits, Sirocco mostly words.
- **On the pilot's 22 cards the helped fihrIA ties:** 17 and 17 on phone, 20 and 21 on clean. On the 109 demo cards it does not: 55 and 83.
- Neither invents a number on the 40 clips without one.
- **This favours Nesma:** the Number Fixer was built on Sirocco's spelling and improved on the pilot and demo clips. It does not know the
  French, English or Spanish number words fihrIA sometimes writes. Some demo labels were never checked by ear.
- Not compared: speed, the smaller fihrIA-ASR-0.6B, general Darija. fihrIA is Apache 2.0 (commercial use allowed); Sirocco is CC BY-NC.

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
python compare_fihria.py   # Nesma against fihrIA, needs second_model_modal.py run first
python listen_again.py     # card check: needs the recordings, ffmpeg and a Modal login
python error_score.py      # needs numpy and the same outputs
python demo.py             # live demo at http://localhost:8710, needs ffmpeg and a Modal login
```
The recordings are in [JEDDA](https://huggingface.co/datasets/zbibaka/jedda), not in this repo. Part of the demo recordings is held back, so the
demo-card tables cannot be fully reproduced from it. The scripts expect the author's local `out/` folder; only `number_fixer.py` and `nesma.py` run as they are. `sirocco_modal.py` runs Sirocco on a Modal GPU.

## Yaqin (in progress)
Yaqin is the next step: a small model that understands what a customer means when a bank's phone assistant calls about a strange payment, or when
they correct a number they just read. It picks one meaning from a fixed list. It never writes a reply, saves a number or releases a payment: fixed rules decide.

It is [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) with LoRAs, trained on 31,348 rows of Darija written or translated by AI models. Four versions
were trained from the same data, blended into one, then calibrated on public Darija phone-company messages
([jev-darija-telecom](https://huggingface.co/datasets/mballouch/jev-darija-telecom), CC BY 4.0).

| 289 test sentences, none in the training data (2026-12-29) | Untrained | First training | Now |
|---|---|---|---|
| Replies to the scam call | 37 of 192 | 133 of 192 | **167 of 192** |
| Number sentences | 7 of 97 | 77 of 97 | **88 of 97** |
| "It wasn't me" heard as "it was me" (lower is better) | 57 of 66 | 4 of 66 | 2 of 66 |
| "Somebody told me to pay" heard as "nobody" (lower is better) | 0 of 50 | 0 of 50 | 0 of 50 |
| Wrong pair of digits changed (lower is better) | 0 of 97 | 7 of 97 | 2 of 97 |

**With a real voice (2026-12-29): 33 of 40.** One Darija speaker, the author, answered 40 situations freely, in phone-quality sound heard by Sirocco: 26 of 33 call replies
and 7 of 7 number sentences (one of them thanks to a rule in code, not the model). "It was me" was never understood when the speaker meant something else (0 of 12), nor "nobody" when somebody
had told them to pay (0 of 10). But a plain "nobody told me" was understood only 1 time in 4: safe, but an honest customer's payment would wait. Above 90% sure, it was right 18 times of 19.
It is a small test with one speaker. None of these sentences are used for training or for choosing.

**When it can't trust what it heard, it asks again** (`yaqin_listen.py`). Sirocco also listens to 3 copies of the sentence at other speeds: all 4 must mean the same thing, the model must be at
least 70% sure, and for an answer that could release money there must be no sound without a word written for it, and no word that says the opposite (a "no" or a question in "it was me").

| | Understood | Asks again | Wrong | Wrong, and could release money |
|---|---|---|---|---|
| Real voice, 40 answers, without the check | 35 | 0 | 5 | 0 |
| Real voice, with it | 28 | 12 | **0** | 0 |
| Robot voices, 289 sentences at 4 noise levels, without | 933 | 93 | 130 | 25 |
| Robot voices, with it | 831 | 279 | **46** | **4** |
| Real voice, with the question step too (below) | 27 | 12 | 1 | 0 |
| Robot voices, with the question step too | 808 | 272 | 76 | 4 |

Here, mixing up *who* told the customer to pay counts as understood: the payment is held either way (that is why 33 of 40 becomes 35). The limits were set on the robot voices and on real DODa clips,
so only the real-voice rows are a test. It can't catch a sentence that Sirocco hears wrong the same way every time.

**The website**, https://zbibaka.github.io/nesma/ : the explanation with graphs (`index.html`) and both games. The pages are on GitHub Pages (same pages, second address: https://zbibaka--yaqin-web.modal.run/). `yaqin_web.py` is the server behind them on Modal: the same programs as below,
Sirocco and the small models on one L4 that sleeps after 5 minutes. Only these two addresses may call it, it saves only the result of a round or a call, and it stops waking after 3 hours a day or 28 a month.

**The call** (`yaqin_call.py`, on the website or on your computer with the models on Modal). Yaqin calls about an invented payment, you answer out loud, and the page shows its head live: the words it hears, what it
thinks you mean with a % for each meaning (already while you speak), the 4 checks, and the rule that decides. The payment is on hold from the start. One path lets it through: "it was me", then "nobody
told me to". The model only understands: it can't write a sentence or touch the payment, and Yaqin only plays clips made and checked beforehand (AI voice, ElevenLabs, `yaqin_voice.py`; not in this repo).
It thinks for about 2.5 seconds. Only the result of a call is kept, never the voice or the sentences.

**Questions during the call.** The customer can ask 33 kinds of questions ("which card?", "is my money gone?", "I got a code, shall I read it to you?"). A second, separate LoRA picks the topic from 3 short lists,
Yaqin plays the answer made for it, then asks its own question again. It is used when the first reading isn't a clear answer, and also
before any answer that could release money, where it can only object. So no question can release a payment. Yaqin gives the last digits of the card, and says
that a scammer can know them too.

| 90 questions, 30 topics, written by an AI and never used in training or to choose | Right answer | Asks again | Wrong |
|---|---|---|---|
| Read as text, before this training | 54 | 21 | 15 |
| Read as text, now | **72** | 9 | 9 |
| Said by robot voices, heard by Sirocco through phone sound, before | 49 | 28 | 13 |
| Said by robot voices, now | **64** | 15 | 11 |

A wrong one gets the wrong answer, most often one close to it. Four of the 90 written ones were read as an answer instead (3 "it wasn't me", 1 "it's for a job"): that is a mistake of the first model,
not of this one, and it can't release a payment.
There is no real voice in this test yet. The step also has a price on ordinary answers: more of them get an answer to a question nobody asked ("with the question step too" in the table before). The objection was added after seeing the scores: it makes Yaqin repeat itself to 2 or 3 more honest answers out of 66, and it stops sentences such as
"the branch manager asked me to do it" from counting as "it was me".

**The number challenge** (`yaqin_number.py`, same server as the call). The page shows an invented 16-digit number and you read it out loud, as messily as you like. The goal: make Yaqin save a wrong one.
Next to it an ordinary bot, with the same Sirocco and the same Number Fixer, saves whatever has 16 digits.
- **The key.** The last 2 digits are chosen so that the whole number divides by 97. One wrong digit always breaks that, so Yaqin saves only a number whose key fits. About 1 random wrong number in 97 still fits.
- **The doubt.** When the key doesn't fit, it compares 3 copies of the sound at other speeds and Sirocco's 5 guesses. If one repair fits, it asks: "79 or 76?", or reads the whole number back. It never saves its own repair without asking.
- **The limits.** 3 questions, then it gives up. The small model only reads sentences with words the rules don't know, all 4 listens must agree, and the key still has the last word.

Replay on 129 real recordings of numbers, first answer only. They had no key, so each was given the one its true digits would have:

| | Saved right | Saved **wrong** | Asks about a repair | Asks to repeat |
|---|---|---|---|---|
| Ordinary bot | 98 | **22** | - | 9 |
| Yaqin | 98 | **0** | 17 (15 offer the right number) | 14 |

It is a replay of recordings the rules had already seen, not a new test, and nobody has tried to trick it on purpose yet.
72 full rounds with robot voices and the real models (2026-12-30; normal, noisy, fast, corrected half-way, started again, or with a question first):

| | Saved right | Saved wrong | Saved nothing |
|---|---|---|---|
| Ordinary bot | 30 | **3** | 39 |
| Yaqin | 58 | **0** | 14 |

The robots answer honestly, and small fixes were made after the first 36 rounds. Many of the 14 had a robot pronunciation of 14, 18 or 19 that Sirocco writes in a way the Number Fixer doesn't know, repeated the same way each time.
No real person has played yet.

- **The 289 test sentences in the table were written by AI.** 118 of them chose the version, and mistakes on the others showed which
  situations to add to the training data and led to one extra rule, so these scores are a little flattering.
- Its % means something now: with one temperature fitted on the 118, on the other call replies it says 89% on average and is right 88% of the time.
- A word-counting program (naive Bayes) trained on the same rows gets 134 of 192 call replies.
- GRPO was tried and dropped: better on its practice sentences, worse on new ones.

```
python yaqin_model.py      # what the model reads and may answer; self-check, no dependencies
python yaqin_number.py     # self-check of the number challenge; "replay" needs the author's recordings
python yaqin_call.py check # self-check of the call's rules; without "check" it opens the call (needs a Modal login, and the model copied there)
python yaqin_train.py      # self-check, needs the modal package; the steps are listed at the top of the file
python yaqin_questions_train.py # self-check of the question training; yaqin_questions_test.py measures it, yaqin_replay.py makes the word-by-word chart of the page
```
`get_data_modal.py`, `translate_modal.py` and `machi_modal.py` prepare the training data on Modal, `translate_check.py` lets a Darija speaker compare two
translators blind, `yaqin_page.py` makes the results page,
`yaqin_small.py` compresses the model and times it without a GPU, and `yaqin_voice_test.py` records and scores a test with a real voice.
`yaqin_listen_test.py` makes the sounds that set the limits of `yaqin_listen.py`. Most of the training data is public: [zbibaka/yaqin](https://huggingface.co/datasets/zbibaka/yaqin), 33,317 rows, CC BY-NC 4.0. The model is public too: [zbibaka/yaqin](https://huggingface.co/zbibaka/yaqin), CC BY-NC 4.0, and [a typed version of the call](https://huggingface.co/spaces/zbibaka/yaqin) runs it in your browser, without a server.

**Licences:** this code is MIT. [Sirocco](https://huggingface.co/AI71ai/Sirocco-ASR-v1) belongs to ai71 and is CC BY-NC 4.0, so Sirocco + Nesma is for
non-commercial use. This is an independent student project, not made or endorsed by ai71 or fihriaLab.

**Credit:** the Darija number words in `darija_numbers.py` are adapted from the [Darija Open Dataset (DODa)](https://github.com/darija-open-dataset/dataset)
by Aissam and Hamza, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). They don't endorse this project.

**Live demo:** read out the random number on the page and watch what Sirocco hears, what it hears in the changed copies and what Nesma decides.
It runs on your machine only and turns the voice into phone-quality sound like the test clips. A recording is kept only if you
press Save (`out/demo/`, never in this repo); the page then scores the card check on the ones saved since the rule last changed. It uses one
Modal GPU while open; stop it with Ctrl+C. It also switches off after 5 idle minutes.
