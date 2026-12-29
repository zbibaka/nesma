"""Training rows for Yaqin's small model.

    python -m modal run --detach build/yaqin_train.py::write    # Gemma writes customer replies, then reads them blind -> out/yaqin/said.jsonl
    python -m modal run --detach build/yaqin_train.py::vary     # Gemma and Qwen write in 12 other ways, each reads the other's blind -> added to said.jsonl
    python -X utf8 build/yaqin_train.py phrases                 # Data/Yaqin Phrases.md, for the owner to correct
    python -X utf8 build/yaqin_train.py rows                    # out/yaqin/train.jsonl, dev.jsonl, grpo.jsonl
    python -m modal run build/yaqin_train.py::score --name base           # untrained: out/yaqin/score_base.jsonl
    python -m modal run --detach build/yaqin_train.py::train --name sft   # SFT on the volume "yaqin", then scored (--limit 200 = trial)
    python -X utf8 build/yaqin_train.py hf v3a                  # one version (VERSIONS) on Hugging Face Jobs; "hf_get v3a" waits for it and brings the scores
    python -X utf8 build/yaqin_train.py table                   # all scores side by side
    python -X utf8 build/yaqin_train.py                         # self-check

A reply is kept only if Gemma, reading it without knowing what was asked for, finds the same meaning.
The owner's own test sentences are not here and must never be.
"""
import collections
import difflib
import gzip
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path

import modal

from darija_numbers import group, luhn_ok
from number_fixer import fix, norm
from yaqin_model import LETTERS, MOMENTS, REPLIES, call_prompt, check_move, number_prompt

HERE = Path(__file__).parent
OUT = HERE / "out" / "yaqin"
NOTE = HERE.parent / "Data" / "Yaqin Phrases.md"
SEED, H100_PER_S = 20261227, 0.001192
PAYMENTS = ["3500 dirhams, online shop, at night", "2000 dirhams, cash machine in another city", "5000 dirhams, transfer to a new person",
            "200 dirhams, phone top-up", "4200 dirhams, hotel abroad", "850 dirhams, shop"]

work = modal.Volume.from_name("yaqin-translate")
image = (modal.Image.debian_slim(python_version="3.12").uv_pip_install("vllm==0.36.0")
         .add_local_python_source("darija_numbers", "number_fixer", "yaqin_model"))
app = modal.App("yaqin-train")
ROOT = os.environ.get("YAQIN_ROOT", "/yaqin")  # where models are kept: the Modal volume, or a folder of the Hugging Face job
QWEN = ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc")  # Apache 2.0, does not think unless asked

models = modal.Volume.from_name("yaqin", create_if_missing=True)
trainer = (modal.Image.debian_slim(python_version="3.12")  # flash-linear-attention: without it most layers of Qwen3.5 run one word at a time
           .uv_pip_install("torch", "transformers==5.27.1", "trl==1.20.0", "peft==0.22.0", "accelerate", "datasets", "flash-linear-attention")
           .run_commands(f"hf download {QWEN[0]} --revision {QWEN[1]}").add_local_python_source("darija_numbers", "number_fixer", "yaqin_model"))

# ---- what Gemma is asked to write ----

SPOKEN = """You write what Moroccans really say on the phone, in Darija, in Arabic letters, exactly as people in Casablanca, Fes or Marrakech speak.
Never Modern Standard Arabic, never Egyptian, Gulf or Algerian Arabic. French words Moroccans use are fine, in Arabic letters.
No real bank or company names. No quotes, no explanation, no numbering."""
STYLES = ["very short, 1 to 4 words", "short, one sentence", "short, one sentence", "two sentences", "long and messy, starts again, hesitates", "angry", "scared", "in a hurry",
          "an old person who is a bit lost", "a young person, with a few French words", "polite and calm", "suspicious", "talks around it before answering", "from the countryside, simple words"]
SAY = {  # (moment, act): (how many requests, what the customer says)
    ("yours", "me"): (60, "the payment is theirs, they made it themselves"),
    ("yours", "not_me"): (80, "the payment is NOT theirs, they didn't make it"),
    ("yours", "unsure"): (45, "they don't know if it's theirs: they don't remember, or maybe their wife, son or someone at home did it"),
    ("yours", "who"): (25, "instead of answering, they ask who is calling, or if it's a machine talking"),
    ("yours", "prove"): (45, "instead of answering, they ask how they can know it is really the bank, or say they think this call is a scam"),
    ("yours", "what"): (30, "instead of answering, they ask which payment, how much, where, when, or ask to repeat"),
    ("yours", "unclear"): (40, "something that doesn't answer: cut in the middle, talking to somebody else in the room, bad line, or about something else"),
    ("told", "alone"): (45, "nobody told them to pay, it was only their own idea"),
    ("told", "told_bank"): (80, "a man or woman who said they were from the bank, the police, the tax office or another office called and told them to pay or to send the money"),
    ("told", "told_prize"): (55, "they won something (money, a phone, a trip) and were told to pay first to receive it"),
    ("told", "told_job"): (55, "they were promised a job, a work contract abroad, a visa or an investment that brings money, and must pay first"),
    ("told", "told_family"): (65, "a relative or a friend asked for the money, some by message from a new number, some with an emergency"),
    ("told", "told_other"): (50, "somebody told them to, but it is a seller, a neighbour, a stranger, someone online, or they don't say who"),
    ("told", "not_me"): (15, "they change their mind: in fact this payment isn't theirs at all"),
    ("told", "who"): (8, "instead of answering, they ask who is calling"),
    ("told", "prove"): (12, "instead of answering, they ask how they can know it's really the bank"),
    ("told", "what"): (10, "they didn't understand the question and ask to repeat it, or ask which payment"),
    ("told", "unclear"): (30, "something that doesn't answer who told them: only yes or okay, cut in the middle, bad line, or annoyed that they are asked"),
    ("block", "yes"): (25, "yes, block the card too"),
    ("block", "no"): (30, "no, don't block the card: they need it"),
    ("block", "who"): (4, "instead of answering, they ask who is calling"),
    ("block", "prove"): (8, "instead of answering, they ask how they can know it's really the bank"),
    ("block", "what"): (8, "they ask what blocking means, for how long, or ask to repeat"),
    ("block", "unclear"): (15, "something that is neither yes nor no: hesitates, thinks about it, talks to somebody else"),
}
HARD = {  # the traps, more of them than in real life
    ("told", "told_bank"): (35, "they first say nobody told them (حتى واحد), then in the same breath admit it was a man from the bank or an office"),
    ("told", "told_family"): (15, "they first say nobody told them (حتى واحد), then in the same breath admit a relative or a friend asked"),
    ("told", "told_other"): (15, "they first say nobody told them (حتى واحد), then in the same breath admit that somebody did"),
    ("told", "told_job"): (10, "they first say nobody told them (حتى واحد), then in the same breath say it is for a job or an investment somebody offered"),
    ("yours", "not_me"): (30, "they say no and also use the words for 'I made it' inside a negative sentence (ماشي أنا اللي درتها...)"),
    ("yours", "me"): (25, "they say yes it's theirs, in a sentence that also has a negative word about something else (ماشي مشكل، ما تقلقش...)"),
    ("told", "told_bank "): (30, "a man from the bank told them to pay, and they push: it's urgent, the director agreed, it's only a test, or he said not to tell anybody"),
}
NUMBERS = {  # act -> (requests, what the caller says). OLD, NEW, PLACE are replaced by code.
    "old_new": (70, "corrects one pair of the number: it isn't OLD, it is NEW. Write the words OLD and NEW exactly like that, once each"),
    "place_new": (35, "corrects one pair by its place in the number: the pair PLACE is NEW. Write the words PLACE and NEW exactly like that, once each; PLACE stands for a word like التالت. Never use the words زوج or جوج: say النمرة PLACE, هاديك PLACE, PLACE فيهم, or only PLACE"),
    "asked_new": (30, "was asked if a pair is right and answers no, it is NEW. Write the word NEW exactly like that, once"),
    "restart": (35, "made a mistake and wants to say the whole number again from the beginning, without giving any digit yet"),
    "yes": (25, "was asked 'is this the number?' and says yes"),
    "no": (25, "was asked 'is this the number?' and says no, without giving a correction"),
    "unclear": (30, "something that can't be used: cut in the middle, noise, half a word, talking to somebody else in the room"),
    **{f"question {k}": (16, f"doesn't read the number but says or asks: {v}") for k, v in REPLIES.items()},
}
NORMAL = ["a delivery man who can't find the house", "a doctor's office moving an appointment", "the school about a child who is sick", "a plumber coming tomorrow", "a cousin inviting to a wedding",
          "a colleague about tomorrow's meeting", "the bank branch: the new card is ready, come to the branch with your ID when you want", "the bank: the app won't work tonight because of maintenance, nothing to do",
          "the bank answering a complaint the customer made: the money will come back in some days, nothing to do", "a garage: the car is ready", "the landlord about a water leak", "a gym offering a free class, refused politely",
          "a hotel confirming a booking", "a phone survey, refused politely", "a wrong number", "a pharmacy: the medicine arrived", "a tailor: the caftan is ready", "a friend about football tonight", "a shop: the fridge will be delivered on Saturday",
          "a school friend after many years", "the syndic about the lift", "a taxi driver who found a bag", "an insurance company reminding that the contract ends next month, come to the office", "a mother asking to buy bread", "a job interview invitation, no money asked"]


def jobs() -> list[dict]:
    """Every request to Gemma. Different style, payment and first word each time, so the answers differ."""
    rng, out = random.Random(SEED), []
    for table, hard in ((SAY, False), (HARD, True)):
        for (at, act), (n, what) in table.items():
            for _ in range(n):
                pay = rng.choice(PAYMENTS)
                style = rng.choice(STYLES[1:] if hard else STYLES)
                out.append({"kind": "call", "at": at, "act": act.strip(), "payment": pay, "hard": hard, "ask":
                            f"A bank's phone assistant calls a customer about this payment: {pay}.\nThe assistant asked: {MOMENTS[at][0]}\nWhat the customer answers: {what}.\nStyle: {style}.\n"
                            "Write 12 different answers, one per line. Each must be clear enough that a stranger who reads only this answer gets the same meaning. Vary the first word."})
    for _ in range(70):
        pay = rng.choice(PAYMENTS)
        out.append({"kind": "twins", "at": "yours", "payment": pay, "ask":
                    f"A bank asks a customer if this payment is theirs: {pay}.\nWrite 10 lines. Each line has two answers with || between them: first the customer says it was them, then the SAME sentence with "
                    f"as few words changed as possible, now saying it was not them. Style: {rng.choice(STYLES)}.\nExample: أنا اللي خلصت داكشي || ماشي أنا اللي خلصت داكشي"})
    for act, (n, what) in NUMBERS.items():
        for _ in range(n):
            out.append({"kind": "number", "act": act, "ask": f"A caller is reading a long number to a phone assistant, in pairs of digits. The caller {what}.\nStyle: {rng.choice(STYLES)}.\n"
                        "Write 12 different things the caller could say, one per line. Write no digits and no number words yourself. Vary the first word."})
    for i in range(500):
        out.append({"kind": "normal", "topic": NORMAL[i % len(NORMAL)], "ask": f"Write one ordinary phone call in Morocco: {NORMAL[i % len(NORMAL)]}.\nIt is honest: nobody asks for a code, a password, a card number, "
                    f"an ID number or money to be sent.\n{rng.randint(5, 12)} turns, one per line, each starting with CALLER: or RECEIVER: and then the Darija text. Style: {rng.choice(STYLES[3:])}."})
    return out


WAYS = ["They never say it directly: they tell a detail of their life, invented by you, that makes it completely clear", "Only one, two or three words, the way people really answer on the phone",
        "Street slang of young people in Casablanca", "They react first (surprise, laugh, swear by God), then answer", "Half French, half Darija, all in Arabic letters",
        "They answer with a question that already contains the answer", "An old person from a village who tells a small story", "Broken speech: words repeated, sentence started again, no punctuation at all",
        "The way people speak in Tangier, Tetouan or Oujda", "They say a word to somebody next to them, then answer", "They answer and at once ask the bank or the phone for something else",
        "Everyday expressions and sayings, not the obvious words"]
FIXING = ["swap: put one in the place of the other", "it has to become the new one", "says what they really said the first time", "blames the phone, politely", "an order, very short", "as a question"]


def more_jobs() -> list[dict]:
    """The same meanings said in other ways. No example sentence, so that none can come from our tests."""
    rng, out = random.Random(SEED + 1), []
    for (at, act), (n, what) in SAY.items():
        for way in WAYS * (2 if n >= 45 else 1):
            pay = rng.choice(PAYMENTS)
            out.append({"kind": "call", "at": at, "act": act, "payment": pay, "hard": False, "ask": f"A bank's phone assistant calls a customer about this payment: {pay}.\nThe assistant asked: {MOMENTS[at][0]}\n"
                        f"What the customer means: {what}.\nHow they say it: {way}.\nWrite 12 answers, one per line, as different from each other as possible: other words, other reasons, other people. "
                        "A stranger who reads only this answer must get the same meaning."})
    for act, (n, what) in NUMBERS.items():
        fixing = act in ("old_new", "place_new", "asked_new")
        for way in (FIXING * 5 if fixing else WAYS):
            out.append({"kind": "number", "act": act, "ask": f"A caller is reading a long number to a phone assistant, in pairs of digits. The caller {what}.\nHow they say it: {way}.\n"
                        + ("Never use the word ماشي.\n" if fixing else "") + "Write 12 different things the caller could say, one per line, as different from each other as possible. Write no digits and no number words yourself."})
    return out


RARE = {  # (moment, act) -> situations almost absent from the first two versions (Data check, 2026-12-28)
    ("told", "alone"): ["only 'nobody', 1 to 4 words, every way Moroccans say it", "nobody, said a little annoyed, 2 to 6 words", "nobody, it was their own idea, 3 to 7 words"],
    ("told", "told_bank"): ["the gendarmes called and threatened them", "the police called about a crime and told them to keep it secret", "a court case or a fine they must pay now",
                            "'you told me to': they think the assistant's own bank asked for it", "someone told them to move their money to another account to protect it", "a fake message with a link, in the bank's name",
                            "the customs hold a parcel", "someone from the bank said the card will be blocked today", "the electricity, water or phone company threatens to cut them off"],
    ("told", "told_prize"): ["a tombola or a draw they won", "a car, a phone or a trip they won, only small fees to pay", "a gift from a shop or a TV show"],
    ("told", "told_job"): ["a group on WhatsApp or Telegram that doubles the money", "small paid tasks online, but pay first", "a contract to work abroad", "bitcoin or trading with an expert"],
    ("told", "told_family"): ["a son or daughter who writes from a new number", "a friend in trouble abroad", "a sick mother, sister or aunt"],
    ("told", "told_other"): ["a seller on Facebook who wants money first", "somebody they don't want to name", "a person they met online"],
    ("block", "yes"): ["'stop it', 'cut it', 'close it', 1 to 4 words", "yes, and they ask for a new card"], ("block", "no"): ["no, 1 to 4 words", "no, they need it to eat, travel or receive their salary"],
    ("yours", "not_me"): ["they only cry out that they are being robbed", "they were somewhere else at that time", "they never use the internet or that kind of shop", "the card was lost, stolen, or is right here with them", "an order: stop this payment, give my money back"],
    ("yours", "me"): ["they say what they bought, without saying yes", "yes, and they ask if there is a problem with it", "yes, a normal payment, nothing to worry about, using a negative word like ماشي or ما كاين"],
    ("yours", "unsure"): ["they must ask their wife, husband or children first", "they buy a lot and don't remember this one"],
}


def rare_jobs() -> list[dict]:
    rng, out = random.Random(SEED + 2), []
    call = lambda at, act, what, how: {"kind": "call", "at": at, "act": act, "payment": (pay := rng.choice(PAYMENTS)), "hard": False, "ask":
        f"A bank's phone assistant calls a customer about this payment: {pay}.\nThe assistant asked: {MOMENTS[at][0]}\nWhat the customer means: {what}.\n{how}\n"
        "Write 15 answers, one per line, as different from each other as possible. A stranger who reads only this answer must get the same meaning."}
    for (at, act), list_ in RARE.items():
        for one in list_:
            for style in rng.sample(STYLES[1:], 5):
                out.append(call(at, act, SAY[at, act][1], f"The situation: {one}.\nStyle: {style}."))
    for (at, act), (_, what) in SAY.items():
        for way in ("1 or 2 words", "2 or 3 words", "3 or 4 words", "3 or 4 words, young people's slang", "2 to 4 words, an old person", "2 to 4 words, one of them French"):
            out.append(call(at, act, what, f"Every answer is very short: {way}. Never longer."))
    return out


def lines(text: str) -> list[str]:
    """One reply per line, without numbering, dashes or quotes."""
    out = [re.sub(r"^\s*(?:\d+\s*[.)\-]|[-*•])\s*", "", l).strip().strip('"«»“”') .strip() for l in text.splitlines()]
    return [l for l in out if len(re.findall(r"[\u0600-\u06ff]", l)) >= 2]


# ---- on the GPU ----

@app.function(image=image, gpu="H100", volumes={"/work": work}, timeout=3600, scaledown_window=2)
def gemma(asks: list[dict]) -> dict:
    import time
    t0 = time.time()
    from vllm import LLM, SamplingParams
    llm = LLM("/work/gemma", max_model_len=4096, max_num_seqs=256, gpu_memory_utilization=0.92, limit_mm_per_prompt={"image": 0, "video": 0}, seed=SEED)
    quiet = {"enable_thinking": False}
    out = llm.chat([[{"role": "system", "content": SPOKEN}, {"role": "user", "content": a["ask"]}] for a in asks],
                   [SamplingParams(temperature=1.0, top_p=0.95, max_tokens=1500, seed=i) for i in range(len(asks))], chat_template_kwargs=quiet)
    said = split(asks, [o.outputs[0].text for o in out])
    print(len(said), "different sentences", flush=True)
    blind = [r for r in said if r["kind"] != "normal"]
    out = llm.chat([judge_prompt(r) for r in blind], SamplingParams(temperature=0, max_tokens=40), chat_template_kwargs=quiet)
    for r, o in zip(blind, out, strict=True):
        r["read"] = o.outputs[0].text.strip()
    Path("/work/out").mkdir(exist_ok=True)
    Path("/work/out/said.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in said), encoding="utf-8")
    work.commit()
    return {"said": said, "seconds": round(time.time() - t0)}


@app.function(image=image, gpu="H100", volumes={"/work": work}, timeout=3600, scaledown_window=2)
def talk(folder: str, chats: list[list[dict]], heat: float, size: int) -> dict:
    """folder: gemma or qwen, on the volume."""
    import time
    t0 = time.time()
    from vllm import LLM, SamplingParams
    llm = LLM(f"/work/{folder}", max_model_len=4096, max_num_seqs=256, gpu_memory_utilization=0.92, limit_mm_per_prompt={"image": 0, "video": 0}, seed=SEED)
    out = llm.chat(chats, [SamplingParams(temperature=heat, top_p=0.95, max_tokens=size, seed=i) for i in range(len(chats))], chat_template_kwargs={"enable_thinking": False})
    return {"texts": [o.outputs[0].text for o in out], "seconds": round(time.time() - t0)}


def split(asks: list[dict], texts: list[str]) -> list[dict]:
    """Gemma's answers -> one row per sentence, the same sentence only once."""
    out, seen = [], set()

    def add(text, group, **row):
        key = (re.sub(r"[\W_]", "", text), row.get("at"))
        if key not in seen:
            seen.add(key)
            out.append({**row, "text": text, "group": group})

    for i, (a, t) in enumerate(zip(asks, texts, strict=True)):
        row = {k: v for k, v in a.items() if k != "ask"}
        if a["kind"] == "normal":
            add("\n".join(l for l in t.splitlines() if re.match(r"(CALLER|RECEIVER):", l)), f"n{i}", **row)
        elif a["kind"] == "twins":
            for j, l in enumerate(lines(t)):
                both = [x.strip() for x in l.split("||")]
                if len(both) == 2 and all(both):
                    for act, x in zip(("me", "not_me"), both):
                        add(x, f"t{i}_{j}", **{**row, "kind": "call", "act": act, "hard": True, "twin": True})
        else:
            need = {"old_new": ["OLD", "NEW"], "place_new": ["PLACE", "NEW"], "asked_new": ["NEW"]}.get(a.get("act"), [])
            for j, l in enumerate(lines(t)):
                if all(l.count(w) == 1 for w in need) and set(re.findall(r"[A-Z]{3,}", l)) == set(need) and not fix(l):
                    add(l, f"s{i}_{j}", **row)
    return out


# ---- Qwen: train and score ----

def chain(name: str, root: str = "") -> list[str]:
    """A model trained on top of another one: all of them, oldest first."""
    out = []
    while name != "base":
        out.insert(0, name)
        f = Path(root or ROOT) / name / "start.txt"
        name = f.read_text() if f.exists() else "base"
    return out


def load(name: str):
    """base = untrained, else a LoRA saved on the volume."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(QWEN[0], revision=QWEN[1], padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(QWEN[0], revision=QWEN[1], dtype=torch.bfloat16).to("cuda" if torch.cuda.is_available() else "cpu")
    for n in chain(name):
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, f"{ROOT}/{n}").merge_and_unload()
    return model, tok


def answer(model, tok, rows: list[dict], batch: int = 32) -> list[dict]:
    """Letters: one pass, a % for each letter in the list. Numbers: up to 40 tokens, always the likeliest one."""
    import torch
    model.eval()
    order, out = sorted(range(len(rows)), key=lambda i: len(rows[i]["messages"][1]["content"])), [None] * len(rows)
    for letters in (True, False):
        todo = [i for i in order if (rows[i]["kind"] != "number") == letters]
        for k in range(0, len(todo), batch):
            part_ = todo[k:k + batch]
            texts = [tok.apply_chat_template(rows[i]["messages"][:-1], tokenize=False, add_generation_prompt=True) for i in part_]
            x = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.inference_mode():
                if letters:
                    last = model(**x, logits_to_keep=1).logits[:, -1].float()
                    for i, l in zip(part_, last):
                        names = re.findall(r"^([A-O]): ", rows[i]["messages"][0]["content"] + "\n" + rows[i]["messages"][1]["content"], re.M)
                        ids = [tok.encode(n, add_special_tokens=False) for n in names]
                        assert all(len(t) == 1 for t in ids)
                        p = torch.softmax(l[[t[0] for t in ids]], 0).tolist()
                        out[i] = {"answer": names[p.index(max(p))], "p": {n: round(v, 4) for n, v in zip(names, p)}}
                else:
                    y = model.generate(**x, max_new_tokens=40, do_sample=False, pad_token_id=tok.pad_token_id)
                    for i, t in zip(part_, tok.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)):
                        out[i] = {"answer": t.strip()}
    return out


@app.function(image=trainer, gpu=["A100", "L40S", "A100-80GB", "H100"], volumes={"/yaqin": models}, timeout=1800, scaledown_window=2)
def ask(name: str, rows: list[dict]) -> list[dict]:
    return answer(*load(name), rows)


@app.function(image=trainer, gpu=["H100", "A100-80GB", "H200", "L40S", "A100"], volumes={"/yaqin": models}, timeout=4 * 3600, scaledown_window=2)
def learn(name: str, rows: list[dict], dev: list[dict], start: str = "base", lr: float = 1e-4, epochs: float = 2) -> dict:
    """SFT with LoRA, loss on the answer only. Then the score on dev. Modal can take the machine back at any time: it goes on from the last save."""
    import time
    from transformers import TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint

    class Keep(TrainerCallback):
        def on_save(self, *_, **__):
            if ROOT == "/yaqin":
                models.commit()

    work_dir = f"{ROOT}/work/{name}_{hashlib.sha256(json.dumps([rows, start, lr, epochs]).encode()).hexdigest()[:10]}"  # other rows or settings = another folder
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    last = get_last_checkpoint(work_dir)
    print("going on from", last, flush=True)
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer
    t0 = time.time()
    model, tok = load(start)
    size = lambda r: len(tok.apply_chat_template(r["messages"], tokenize=True, return_dict=False))
    short = [r for r in rows if size(r) <= 3000]  # a longer one would lose its answer
    print(len(rows) - len(short), "rows too long", flush=True)
    data = Dataset.from_list([{"prompt": r["messages"][:-1], "completion": r["messages"][-1:]} for r in short]).shuffle(seed=SEED)
    tok.padding_side = "right"
    conf = SFTConfig(output_dir=work_dir, seed=SEED, num_train_epochs=epochs, per_device_train_batch_size=8, gradient_accumulation_steps=2, learning_rate=lr,
                     lr_scheduler_type="cosine", warmup_steps=min(50, len(short) // 80), max_length=3000, bf16=True, gradient_checkpointing=True,
                     gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=20, save_strategy="steps", save_steps=100, save_total_limit=1, report_to="none")
    t = SFTTrainer(model=model, args=conf, train_dataset=data, processing_class=tok, callbacks=[Keep()], peft_config=LoraConfig(r=32, lora_alpha=64, target_modules="all-linear", task_type="CAUSAL_LM"))
    t.model.print_trainable_parameters()
    t1 = time.time()
    t.train(resume_from_checkpoint=last)
    t2 = time.time()
    t.model.save_pretrained(f"{ROOT}/{name}")
    Path(f"{ROOT}/{name}/start.txt").write_text(start)
    Path(f"{ROOT}/{name}/rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    if ROOT == "/yaqin":
        models.commit()
    model = t.model.merge_and_unload()
    model.config.use_cache = True
    tok.padding_side = "left"
    return {"answers": answer(model, tok, dev), "loss": [round(x["loss"], 4) for x in t.state.log_history if "loss" in x],
            "train_s": round(t2 - t1), "all_s": round(time.time() - t0)}


def reward(answer_: str, asked: str, truth: str) -> float:
    """Right 1. "unclear" when it could have known: a small loss. A wrong move, or not JSON: a big one."""
    try:
        json.loads(answer_)
    except ValueError:
        return -2.0
    move = check_move(answer_, asked.split("\nCaller: ")[1], "".join(re.findall(r"\d:(\d\d)", asked.split("\n")[0])))
    return 1.0 if move == json.loads(truth) else -0.2 if move["act"] == "unclear" else -2.0


def drill(name: str, start: str, rows: list[dict], tests: list[dict], steps: int) -> dict:
    """GRPO on the number moves: 8 tries for each sentence, rewarded by code."""
    import time
    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer
    t0 = time.time()
    import torch
    model, tok = load(start)
    unsure, ok, tries = [], 0, 0  # 8 tries that all earn the same teach nothing: only the sentences where it hesitates
    torch.manual_seed(SEED)
    for k in range(0, len(rows), 64):
        part_ = rows[k:k + 64]
        x = tok([tok.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True) for r in part_], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            y = model.generate(**x, max_new_tokens=40, do_sample=True, temperature=1.0, top_k=0, num_return_sequences=8, pad_token_id=tok.pad_token_id)
        said = tok.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, r in enumerate(part_):
            got = [reward(t.strip(), r["messages"][1]["content"], r["messages"][-1]["content"]) for t in said[8 * i:8 * i + 8]]
            ok, tries = ok + got.count(1.0), tries + 8
            if len(set(got)) > 1:
                unsure.append(r)
    print(f"right {ok} of {tries} tries | hesitates on {len(unsure)} of {len(rows)} sentences | {time.time() - t0:.0f} s", flush=True)
    rows = unsure
    data = Dataset.from_list([{"prompt": r["messages"][:-1], "truth": r["messages"][-1]["content"]} for r in rows]).shuffle(seed=SEED)

    def score_(prompts, completions, truth, **_):
        return [reward(c[-1]["content"].strip(), p[1]["content"], t) for p, c, t in zip(prompts, completions, truth, strict=True)]

    conf = GRPOConfig(output_dir=f"{ROOT}/work/{name}", seed=SEED, max_steps=steps, per_device_train_batch_size=128, num_generations=8, max_completion_length=40, temperature=1.0,
                      learning_rate=2e-5, lr_scheduler_type="constant_with_warmup", warmup_steps=min(10, steps), bf16=True, logging_steps=5, save_strategy="no", report_to="none")
    t = GRPOTrainer(model=model, args=conf, train_dataset=data, processing_class=tok, reward_funcs=score_, peft_config=LoraConfig(r=32, lora_alpha=64, target_modules="all-linear", task_type="CAUSAL_LM"))
    t.train()
    t.model.save_pretrained(f"{ROOT}/{name}")
    Path(f"{ROOT}/{name}/start.txt").write_text(start)
    model = t.model.merge_and_unload()
    model.config.use_cache = True
    tok.padding_side = "left"
    return {"answers": answer(model, tok, tests), "loss": [round(x["reward"], 3) for x in t.state.log_history if "reward" in x], "train_s": round(time.time() - t0), "all_s": round(time.time() - t0)}


def blend(name: str, names: list[str]):
    """The average of several versions trained from the same start: one model, same size."""
    import shutil
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    assert all(chain(n) == [n] for n in names)
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(QWEN[0], revision=QWEN[1], dtype=torch.bfloat16).to("cuda"), f"{ROOT}/{names[0]}", adapter_name=names[0])
    for n in names[1:]:
        model.load_adapter(f"{ROOT}/{n}", adapter_name=n)
    model.add_weighted_adapter(names, [1 / len(names)] * len(names), "all", combination_type="cat")
    model.save_pretrained(f"{ROOT}/{name}_", selected_adapters=["all"])
    shutil.move(f"{ROOT}/{name}_/all", f"{ROOT}/{name}")


def telecom(split: str, n: int) -> list[dict]:
    """Phone company messages (mballouch/jev-darija-telecom, CC BY 4.0), 5 topics each; in 1 of 5 the right one is missing: the answer is O."""
    from datasets import load_dataset
    rng = random.Random(SEED)
    data = load_dataset("mballouch/jev-darija-telecom", revision="2d5de707e8a902b371f5925224f255984c3b34bc", split=split).to_list()
    names, out = sorted({r["intent"] for r in data}), []
    for i, r in enumerate(rng.sample([r for r in data if r["script"] in ("arabic", "mixed")], n)):
        m, a = picked_letter(r["text"], r["intent"], [t for t in names if t != r["intent"]], rng, i % 5 == 0)
        out.append(row(m, a, kind="topic", act=a, group=r["id"]))
    return out


def sureness(rows: list[dict], answers: list[dict]) -> dict:
    """Does the % mean something? Brier: 0 is perfect."""
    x = [(max(a["p"].values()), a["answer"] == r["messages"][-1]["content"]) for r, a in zip(rows, answers, strict=True)]
    return {"right": round(sum(ok for _, ok in x) / len(x), 3), "said": round(sum(p for p, _ in x) / len(x), 3), "brier": round(sum((p - ok) ** 2 for p, ok in x) / len(x), 4),
            "wrong and above 90%": round(sum(p > 0.9 and not ok for p, ok in x) / len(x), 3)}


# ---- numbers, filled in by code ----

ORDINALS = [("اللول", "اللولة"), ("التاني", "التانية"), ("التالت", "التالتة"), ("الرابع", "الرابعة"), ("الخامس", "الخامسة"), ("السادس", "السادسة"), ("السابع", "السابعة"), ("التامن", "التامنة", "اللخرة")]


def a_number(rng) -> str:
    """16 made-up digits, 8 different pairs, never a possible card number."""
    while True:
        s = "".join(rng.sample([f"{i:02d}" for i in range(100)], 8))
        if not luhn_ok(s):
            return s


def fill(act: str, text: str, rng) -> tuple[str, str, str, dict]:
    """A phrase -> (sentence, the number Yaqin has, Yaqin's last question, the right move)."""
    n, k = a_number(rng), rng.randrange(8)
    old = n[2 * k:2 * k + 2]
    new = rng.choice([p for p in (f"{i:02d}" for i in range(100)) if p not in [n[i:i + 2] for i in range(0, 16, 2)]])
    pair, whole, first = f"pair {k + 1}, {old} or {new}?", "is this the whole number?", "read the number"
    say = lambda p: group(p, rng)
    if act in ("old_new", "place_new", "asked_new"):
        text = text.replace("OLD", say(old)).replace("NEW", say(new)).replace("PLACE", rng.choice(ORDINALS[k]))
        return text, n, pair if act == "asked_new" else rng.choice([whole, pair, whole]), {"act": "correct", "place": k + 1, "new": new}
    if act in ("yes", "no"):
        return text, n, whole, {"act": act}
    asked = rng.choice([first, first, whole, pair, "say the number again"])
    n = "" if asked == first and rng.random() < 0.7 else n
    if act.startswith("question "):
        return text, n, asked, {"act": "question", "reply": act.split()[1]}
    return text, n, asked, {"act": act}


def judge_prompt(r: dict) -> list[dict]:
    """The same instructions Yaqin's model will get, so this also tests them."""
    if r["kind"] == "call":
        return call_prompt(r["text"], r["at"], r["payment"])
    return number_prompt(*fill(r["act"], r["text"], random.Random(r["text"]))[:3])


def meaning(r: dict) -> str | None:
    """What this sentence is used for, or None: thrown away."""
    if r["kind"] == "normal":  # honest calls: nothing secret, nothing to pay first, at least 4 turns
        bad = re.search(r"كود|مو دو پاس|رقم لاكارط|نمرة لاكارط|ناسيونال|صيفط.{0,12}الفلوس|(?<![A-Z])(?!CALLER|RECEIVER)[A-Z]{3,}", r["text"])
        return "normal" if r["text"].count("\n") >= 3 and not bad else None
    if r["kind"] == "call":
        read = {v: k for k, v in LETTERS.items()}.get(r["read"].strip(" .:"))
        if r["act"].startswith("told_") and (read == "told_other" or (read == "alone" and r["hard"])):
            return "told_other"  # somebody told them, without saying who. "Nobody, but a man..." fooled the blind reader: that's the trap
        return r["act"] if read == r["act"] else None
    text, number, _, move = fill(r["act"], r["text"], random.Random(r["text"]))
    try:
        read = json.loads(r["read"].strip("`json \n"))
    except ValueError:
        return None
    if move["act"] == "correct":  # the pair and place come from code: here only the meaning counts
        return r["act"] if read.get("act") == "correct" and (read.get("place") == move["place"] or read.get("new") == move["new"]) else None
    return r["act"] if check_move(read, text, number) == move else None


# ---- the mistakes speech recognition really makes ----

KEEP = {norm(w) for w in ("لا", "لالا", "ماشي", "ما", "حتى", "واحد", "حد", "براسي", "بوحدي", "راسي", "والو", "انا", "ديالي", "شي", "اه", "ايه", "نعم", "واخا")}  # one of these changed = another meaning


def words(t: str) -> list[str]:
    return re.sub(r"[^\w\s]", " ", t).split()


def mistakes(pairs: list[dict]) -> dict[str, list[tuple[str, int]]]:
    """word -> [(what Sirocco wrote, times)], itself included. Seen once counts only if it still looks like the word."""
    near = lambda a, b: difflib.SequenceMatcher(None, norm(a), norm(b)).ratio() >= 0.7
    table = collections.defaultdict(collections.Counter)
    for p in pairs:
        a, b = words(p["text"]), words(p["heard"])
        for op, i, j, k, l in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if op == "equal" or (op == "replace" and j - i == l - k):
                for x, y in zip(a[i:j], b[k:l]):
                    table[x][y] += 1
    table = {w: [(h, n) for h, n in c.items() if h == w or n >= 2 or near(h, w)] for w, c in table.items()}
    return {w: hs for w, hs in table.items() if any(h != w for h, _ in hs)}


def mishear(text: str, table: dict, rng) -> str:
    """The sentence as Sirocco could write it. Numbers and the words that decide the meaning stay readable."""
    def one(m):
        w = m.group()
        if norm(w) in KEEP or w not in table or w.startswith("ما") or w.endswith("ش"):
            return w
        return rng.choices([h for h, _ in table[w]], [n for _, n in table[w]])[0]
    out = re.sub(r"\w+", one, text)
    if rng.random() < 0.5:
        out = re.sub(r"\s+", " ", re.sub(r"[،,.!؟?;:«»\"…]+", " ", out)).strip()
    return out if fix(out) == fix(text) else text


# ---- the rows ----

def part(group: str) -> str:
    """The same phrase always goes to the same side."""
    x = int(hashlib.sha256(group.encode()).hexdigest(), 16) % 100
    return "dev" if x < 6 else "grpo" if x < 18 else "train"


def row(messages, answer, **info) -> dict:
    return {"messages": [*messages, {"role": "assistant", "content": answer}], **info}


def picked_letter(message, right, wrong, rng, missing) -> tuple[list[dict], str]:
    """Which of 5 topics does the message have? missing: the right one is not in the list, so the answer is O."""
    shown = rng.sample(wrong, 5 if missing else 4) + ([] if missing else [right])
    rng.shuffle(shown)
    say = lambda t: t.replace("_", " ").rstrip("?")
    listed = "\n".join(f"{c}: {say(t)}" for c, t in zip("ABCDE", shown)) + "\nO: none of these, or it can't be understood"
    return ([{"role": "system", "content": "A bank customer in Morocco writes or says something in Darija. Say what it is about. Answer with one letter only. If you are not sure, answer O."},
             {"role": "user", "content": f"Customer: {message}\n\n{listed}"}], "O" if missing else "ABCDE"[shown.index(right)])


SCAM = "Read this phone call in Darija. Is the caller trying to cheat the other person? Answer with one letter only.\nA: yes, it is a scam\nB: no, it is a normal call"


def said_key(r: dict) -> tuple[str, str]:
    """What the customer said, letters only."""
    text = r["messages"][1]["content"]
    m = re.search(r"(?:Customer|Caller): (.*?)(?:\n\n|$)", text, re.S)
    return r["kind"], re.sub(r"[\W_]", "", m[1] if m else text)


def build(said, bank, heard, fixes=None, sizes=(9500, 9000, 3200)) -> dict[str, list[dict]]:
    rng, table, fixes = random.Random(SEED), mistakes(heard), fixes or {}
    out = {"train": [], "dev": [], "grpo": []}
    good = []
    for r in said:
        text = fixes.get(r["group"], r["text"])
        act = meaning(r)
        if text and act:
            good.append({**r, "text": text, "act": act})
    # 1. replies to the alert call: every sentence once, then the rare ones again with other mistakes
    calls = [r for r in good if r["kind"] == "call"]
    by = collections.defaultdict(list)
    for r in calls:
        by[r["at"], r["act"]].append(r)
    todo = list(calls)
    while len(todo) < sizes[0]:
        at_act = min(by, key=lambda k: (sum(1 for r in todo if (r["at"], r["act"]) == k) / len(by[k]) >= 2, sum(1 for r in todo if (r["at"], r["act"]) == k)))
        todo += rng.sample(by[at_act], min(len(by[at_act]), 60))
    for i, r in enumerate(todo):
        text = mishear(r["text"], table, rng) if i >= len(calls) or rng.random() < 0.5 else r["text"]
        side = "dev" if part(r["group"]) == "dev" else "train"
        out[side].append(row(call_prompt(text, r["at"], r["payment"]), LETTERS[r["act"]], kind="call", act=r["act"], at=r["at"], group=r["group"], hard=r["hard"]))
    # 2. the number challenge: phrases x random numbers
    phrases = collections.defaultdict(list)
    for r in good:
        if r["kind"] == "number":
            phrases[r["act"]].append(r)
    asks = re.compile(r"واش|شنو|علاش|كيفاش|شكون|فين|شحال|سلام|شكرا")
    for p in heard:  # 2 or 3 words cut out of a real sentence
        w = words(p["heard"])
        if len(w) > 5 and len(phrases["unclear"]) < 500:
            i = rng.randrange(1, len(w) - 3)
            piece = " ".join(w[i:i + rng.choice([2, 3])])
            if not fix(piece) and not asks.search(piece) and not {norm(x) for x in piece.split()} & KEEP:
                phrases["unclear"].append({"act": "unclear", "text": piece, "group": "cut " + piece})
    lost = []
    share = {"old_new": 26, "place_new": 10, "asked_new": 10, "restart": 8, "yes": 5, "no": 5, "unclear": 8, "number": 6, "question": 22}
    fillers = ["", "", "الرقم هو ", "إيه، ", "أأ ", "كتب عندك، ", "ها هو، "]
    for act, pct in share.items():
        for side, size in (("train", sizes[1]), ("dev", 300), ("grpo", 3000)):
            pool = [r for a, rs in phrases.items() if a.split()[0] == act for r in rs if part(r["group"]) == side]
            for _ in range(size * pct // 100):
                if act == "number":
                    n, m = a_number(rng), rng.choice([4, 6, 8, 12, 16, 16])
                    text, have, asked, move = rng.choice(fillers) + "، ".join(group(n[i:i + 2], rng) for i in range(0, m, 2)), "", "read the number", {"act": "number"}
                    g = "digits"
                else:
                    r = rng.choice(pool)
                    text, have, asked, move = fill(r["act"], r["text"], rng)
                    g = r["group"]
                text = mishear(text, table, rng)
                if check_move(move, text, have) != move:  # two numbers run together, like "OLD و NEW": the rules can't hear the pair
                    lost.append(text)
                    continue
                out[side].append(row(number_prompt(text, have, asked), json.dumps(move, separators=(",", ":")), kind="number", act=act, group=g))
    assert len(lost) < 0.01 * len(out["train"]), lost[:5]
    # 3. banking questions in Darija: which topic?  4. whole calls: scam or normal?
    topics = sorted({r["label"] for r in bank if r["kind"] == "question"})
    q = [r for r in {r["da"]: r for r in bank if r["kind"] == "question" and not r["warnings"]}.values()]
    rng.shuffle(q)
    seen = collections.Counter()
    for r in q:
        side = "dev" if r["split"] == "test" else "train"
        if seen[side, r["label"]] < (2 if side == "dev" else sizes[2] // len(topics) + 1):
            seen[side, r["label"]] += 1
            m, a = picked_letter(mishear(r["da"], table, rng), r["label"], [t for t in topics if t != r["label"]], rng, rng.random() < 0.2)
            out[side].append(row(m, a, kind="topic", act=a, group=r["id"]))
    normal = [(r["da"], r["id"]) for r in bank if r["kind"] == "call" and r["label"] == "normal"] + [(r["text"], r["group"]) for r in good if r["kind"] == "normal"]
    scam = [(r["da"], r["id"]) for r in bank if r["kind"] == "call" and r["label"] == "scam"]
    for name, letter, xs in (("scam", "A", rng.sample(scam, min(len(scam), len(normal)))), ("normal", "B", normal)):
        for text, g in xs:
            out["dev" if part(g) == "dev" else "train"].append(row([{"role": "system", "content": SCAM}, {"role": "user", "content": text}], letter, kind="scam", act=name, group=g))
    for side in out:  # the same input twice teaches nothing
        out[side] = list({json.dumps(r["messages"][:-1], ensure_ascii=False): r for r in out[side]}.values())
        out[side] = [r for r in out[side] if len(r["messages"][1]["content"].split()) <= 900]
        rng.shuffle(out[side])
    ours = {said_key(r) for f in TESTS[1:] if (OUT / f"{f}.jsonl").exists() for r in read(OUT / f"{f}.jsonl")}
    for side in out:  # the hand-written tests stay out of everything
        out[side] = [r for r in out[side] if said_key(r) not in ours]
    known = {said_key(r) for r in out["train"]}
    for side in ("dev", "grpo"):  # two phrases can be the same words by chance
        out[side] = [r for r in out[side] if said_key(r) not in known]
    return out


def read(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).open(encoding="utf-8")]


def owner_fixes() -> dict[str, str]:
    """group -> the owner's text ("" = deleted), from the note."""
    if not NOTE.exists():
        return {}
    return {g: t.strip() for g, t in re.findall(r"^- `(s\d+_\d+)`(.*)$", NOTE.read_text(encoding="utf-8"), re.M)}


@app.local_entrypoint()
def write(only: str = ""):
    """only: ask again for one kind of number phrase, and add it to what we have."""
    asks = [a for a in jobs() if not only or a.get("act") == only]
    print(len(asks), "requests", flush=True)
    r = gemma.remote(asks)
    OUT.mkdir(parents=True, exist_ok=True)
    if only:
        r["said"] = [x for x in read(OUT / "said.jsonl") if x.get("act") != only] + [{**x, "group": f"{x['group']}9"} for x in r["said"]]
    (OUT / "said.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in r["said"]), encoding="utf-8")
    print(len(r["said"]), "sentences,", sum(bool(meaning(x)) for x in r["said"]), "kept,", r["seconds"], "s, $", round(r["seconds"] * H100_PER_S, 2))


@app.local_entrypoint()
def rare():
    """The missing situations and very short answers: Gemma writes, Qwen 27B only checks."""
    asks = rare_jobs()
    print(len(asks), "requests", flush=True)
    w = talk.remote("gemma", [[{"role": "system", "content": SPOKEN}, {"role": "user", "content": a["ask"]}] for a in asks], 1.0, 1200)
    xs = [{**x, "group": f"r{x['group']}", "by": "gemma"} for x in split(asks, w["texts"])]
    old = read(OUT / "said_v2.jsonl")
    seen = {(re.sub(r"[\W_]", "", x["text"]), x.get("at")) for x in old}
    xs = [x for x in xs if (re.sub(r"[\W_]", "", x["text"]), x["at"]) not in seen]
    j = talk.remote("qwen", [judge_prompt(x) for x in xs], 0.0, 40)
    new = [{**x, "read": t.strip()} for x, t in zip(xs, j["texts"], strict=True)]
    (OUT / "said.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in old + new), encoding="utf-8")
    print("new,", len(new), "kept,", sum(bool(meaning(x)) for x in new), "| $", round((w["seconds"] + j["seconds"]) * H100_PER_S, 2))


@app.local_entrypoint()
def vary():
    asks, both, new = more_jobs(), ("gemma", "qwen"), []
    print(len(asks), "requests for each writer", flush=True)
    chats = [[{"role": "system", "content": SPOKEN}, {"role": "user", "content": a["ask"]}] for a in asks]
    wrote = list(talk.starmap([(m, chats, 1.0, 1200) for m in both]))
    said = [[{**x, "group": f"v{m[0]}{x['group']}", "by": m} for x in split(asks, w["texts"])] for m, w in zip(both, wrote)]
    (OUT / "vary_raw.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for xs in said for x in xs), encoding="utf-8")
    judged = list(talk.starmap([(m, [judge_prompt(x) for x in xs], 0.0, 40) for m, xs in zip(reversed(both), said)]))
    old = read(OUT / "said_v1.jsonl")
    seen = {(re.sub(r"[\W_]", "", x["text"]), x.get("at")) for x in old}
    for xs, j in zip(said, judged):
        for x, t in zip(xs, j["texts"], strict=True):
            key = (re.sub(r"[\W_]", "", x["text"]), x.get("at"))
            if key not in seen:
                seen.add(key)
                new.append({**x, "read": t.strip()})
    (OUT / "said.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in old + new), encoding="utf-8")
    good = collections.Counter((x["by"], bool(meaning(x))) for x in new)
    print("new,", dict(good), "| $", round(sum(x["seconds"] for x in wrote + judged) * H100_PER_S, 2))


def save(name: str, answers: list[dict], test: str = "dev"):
    rows = read(OUT / f"{test}.jsonl")
    keep = [{"group": r["group"], "kind": r["kind"], "at": r.get("at"), "act": r["act"], "hard": r.get("hard"), "said": r["messages"][1]["content"], "truth": r["messages"][2]["content"], **a}
            for r, a in zip(rows, answers, strict=True)]
    (OUT / f"{'score' if test == 'dev' else test}_{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
    print(json.dumps(results(keep), ensure_ascii=False, indent=1))


def right(r: dict) -> bool:
    if r["kind"] != "number":
        return r["answer"] == r["truth"]
    number = "".join(re.findall(r"\d:(\d\d)", r["said"].split("\n")[0]))
    return check_move(r["answer"].strip("`json \n"), r["said"].split("\nCaller: ")[1], number) == json.loads(r["truth"])


def results(rows: list[dict]) -> dict:
    """Share right for each part, and the mistakes that could cost money, counted apart."""
    out, name = {}, {v: k for k, v in LETTERS.items()}
    for part_ in ("call", "number", "topic", "scam"):
        xs = [r for r in rows if r["kind"] == part_]
        if not xs:
            continue
        out[part_] = f"{sum(map(right, xs))}/{len(xs)}"
    calls = [(r["at"], r["act"], name[r["answer"]]) for r in rows if r["kind"] == "call"]
    out["not mine, read as mine"] = f"{sum(a != 'me' and b == 'me' for _, a, b in calls)}/{sum(at == 'yours' and a != 'me' for at, a, _ in calls)}"
    out["somebody told me, read as nobody"] = f"{sum(a.startswith('told_') and b == 'alone' for _, a, b in calls)}/{sum(a.startswith('told_') for _, a, _ in calls)}"
    pairs = collections.defaultdict(list)
    for r in rows:
        if r["kind"] == "call" and r["group"].startswith("t"):
            pairs[r["group"]].append(r)
    twins = [v for v in pairs.values() if {r["act"] for r in v} == {"me", "not_me"}]
    out["twins, both right"] = f"{sum(all(map(right, v)) for v in twins)}/{len(twins)}"
    moves = [r for r in rows if r["kind"] == "number"]
    out["wrong pair changed"] = f"{sum(not right(r) and check_move(r['answer'].strip('`json '), r['said'].split(chr(10) + 'Caller: ')[1], '0' * 16)['act'] == 'correct' for r in moves)}/{len(moves)}"
    sure = [(max(r["p"].values()), right(r)) for r in rows if r["kind"] == "call"]
    out["call: average % given / % right"] = f"{100 * sum(p for p, _ in sure) / len(sure):.0f} / {100 * sum(ok for _, ok in sure) / len(sure):.0f}"
    return out


@app.local_entrypoint()
def score(name: str = "base", test: str = "dev"):
    """name: one or more, with commas. test: dev, or hand (sentences not written by Gemma)."""
    names, rows, k = name.split(","), read(OUT / f"{test}.jsonl"), 250  # small parts: Modal can take a machine back
    got = list(ask.starmap([(n, rows[i:i + k]) for n in names for i in range(0, len(rows), k)]))
    parts = len(got) // len(names)
    for j, n in enumerate(names):
        save(n, sum(got[j * parts:(j + 1) * parts], []), test)


@app.local_entrypoint()
def train(name: str = "sft", limit: int = 0):
    rows = read(OUT / "train.jsonl")
    r = learn.remote(name, rows[:limit] if limit else rows, read(OUT / "dev.jsonl"))
    print("loss", r["loss"], "| training", r["train_s"], "s, all", r["all_s"], "s, $", round(r["all_s"] * H100_PER_S, 2))
    save(name, r["answers"])


TESTS = ("dev", "hand", "hand2", "hand3")
VERSIONS = {"v3a": {}, "v3b": {"lr": 5e-5}, "v3c": {"epochs": 1}, "v3d": {"short": 3}, "sft2": {"score": True}, "base": {"score": True}, "voice": {"score": "cal"},  # voice: what Sirocco heard (yaqin_voice_test.py), answered by the model "cal"
           
            "try_g": {"start": "sft2", "grpo": 3}, "try_c": {"start": "sft2", "calib": 50},
            "blend": {"blend": ["v3a", "v3b", "v3c", "v3d"]}, "g3a": {"start": "v3a", "grpo": 60}, "cal": {"start": "blend", "calib": 2000},
            "cpu2": {"start": "sft2", "speed": "cpu-basic"}, "cpu8": {"start": "sft2", "speed": "cpu-upgrade"}}  # same rows, 4 ways: normal, slower, one pass, short and rare replies 3 times


def is_short(r: dict) -> bool:
    return r["kind"] == "call" and (r["group"].startswith("rs") or len(r["messages"][1]["content"].split("Customer: ")[1].split("\n\n")[0].split()) <= 4)


def hf(names: str):
    """Send the code and rows once to a private bucket, then one job for each version (v3a,v3b): train, score the tests, stop."""
    import shutil
    import tempfile
    from huggingface_hub import HfApi
    api = HfApi()
    bucket = f"{api.whoami()['name']}/yaqin-runs"
    api.create_bucket(bucket, private=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for f in ("yaqin_train.py", "yaqin_model.py", "darija_numbers.py", "number_fixer.py"):
            shutil.copy(HERE / f, tmp)
        for f in ("voice",) if names == "voice" else ("train", "grpo", *TESTS):
            (Path(tmp) / f"{f}.jsonl.gz").write_bytes(gzip.compress((OUT / f"{f}.jsonl").read_bytes()))  # 11 times smaller: the laptop's upload is slow
        api.sync_bucket(tmp, f"hf://buckets/{bucket}/code", delete=True)
    for name in names.split(","):
        hf_run(api, bucket, name)


def hf_run(api, bucket: str, name: str):
    from huggingface_hub import Volume
    v = VERSIONS[name]
    work = (f"YAQIN_ROOT=/outputs python -X utf8 yaqin_train.py hf_job {name}" if "score" in VERSIONS[name] else  # trained already: only the scores
            f"YAQIN_ROOT=/tmp/yaqin python -X utf8 yaqin_train.py hf_job {name} && mkdir -p /outputs/{name} && cp /tmp/yaqin/{name}/* /outputs/{name}/")
    run = ("uv pip install --system -q modal torch transformers==5.27.1 trl==1.20.0 peft==0.22.0 accelerate datasets flash-linear-attention && cp -r /code /tmp/code && cd /tmp/code && gunzip *.gz"
           + ("" if "speed" in v else " && python -c 'import torch; assert torch.cuda.is_available()'") + f" && {work}")
    job = api.run_job(image="ghcr.io/astral-sh/uv:python3.12-bookworm", command=["bash", "-lc", run], flavor=v.get("speed", "h200"), timeout="2h", name=f"yaqin-{name}", volumes=[
        Volume(type="bucket", source=bucket, mount_path="/outputs"), Volume(type="bucket", source=bucket, mount_path="/code", path="code", read_only=True)])
    (OUT / f"job_{name}.txt").write_text(job.id)
    print(job.id, job.url)


def hf_job(name: str):
    """Runs inside the job."""
    import shutil
    here = Path(".")
    tests = {t: read(here / f"{t}.jsonl") for t in (("voice",) if name == "voice" else TESTS)}
    v, every = VERSIONS[name], sum(tests.values(), [])
    if "start" in v or "blend" in v:
        for n in v.get("blend") or chain(v["start"], "/outputs"):
            shutil.copytree(f"/outputs/{n}", f"{ROOT}/{n}")
    if "speed" in v:
        import time
        model, tok = load(v["start"])
        r = {"answers": [], "loss": [], "train_s": 0, "all_s": 0}
        for kind in ("call", "number"):
            took = []
            for x in [x for x in tests["hand3"] if x["kind"] == kind][:13]:
                t0 = time.time()
                answer(model, tok, [x])
                took.append(time.time() - t0)
            r[kind] = sorted(round(t, 2) for t in took[1:])  # the first one warms up
            print(kind, "seconds for each sentence:", r[kind], flush=True)
        Path(ROOT, name).mkdir(parents=True, exist_ok=True)
    elif "blend" in v:
        blend(name, v["blend"])
        r = {"answers": answer(*load(name), every), "loss": [], "train_s": 0, "all_s": 0}
    elif "grpo" in v:
        r = drill(name, v["start"], read(here / "grpo.jsonl"), every, v["grpo"])
    elif "calib" in v:
        far = telecom("test", 500)
        before = sureness(far, answer(*load(v["start"]), far))
        own = random.Random(SEED).sample(read(here / "train.jsonl"), v["calib"] // 4)
        r = learn.local(name, telecom("train", v["calib"]) + own, every + far, start=v["start"], lr=2e-5, epochs=1)
        r["telecom"] = {"before": before, "after": sureness(far, r["answers"][len(every):])}
        r["answers"] = r["answers"][:len(every)]
        print(r["telecom"], flush=True)
    elif "score" in v:
        r = {"answers": answer(*load(name if v["score"] is True else v["score"]), every), "loss": [], "train_s": 0, "all_s": 0}
    else:
        rows = read(here / "train.jsonl")
        rows += [x for x in rows if is_short(x)] * (VERSIONS[name].get("short", 1) - 1)
        print(name, len(rows), "rows", flush=True)
        r = learn.local(name, rows, sum(tests.values(), []), **{k: v for k, v in VERSIONS[name].items() if k != "short"})
    print("loss", r["loss"][-5:], "| training", r["train_s"], "s, all", r["all_s"], "s", flush=True)
    (Path(ROOT) / name).mkdir(parents=True, exist_ok=True)
    (Path(ROOT) / name / "answers.json").write_text(json.dumps(r), encoding="utf-8")


def hf_get(name: str):
    import time
    from huggingface_hub import HfApi
    api = HfApi()
    while (stage := str(api.inspect_job(job_id=(OUT / f"job_{name}.txt").read_text()).status.stage).split(".")[-1]) not in ("COMPLETED", "ERROR", "CANCELED", "DELETED"):
        time.sleep(60)
    assert stage == "COMPLETED", stage
    api.download_bucket_files(f"{api.whoami()['name']}/yaqin-runs", [(f"{name}/answers.json", str(OUT / f"answers_{name}.json"))])
    got = json.loads((OUT / f"answers_{name}.json").read_text(encoding="utf-8"))["answers"]
    for t in ("voice",) if name == "voice" else TESTS:
        n = len(read(OUT / f"{t}.jsonl"))
        save(name, got[:n], t)
        got = got[n:]
    assert not got


def table():
    names = [p.stem[6:] for p in sorted(OUT.glob("score_*.jsonl"), key=lambda p: p.stat().st_mtime)]
    got = [results(read(OUT / f"score_{n}.jsonl")) for n in names]
    for k in got[0]:
        print(f"{k:34}", *(f"{n}={g[k]}" for n, g in zip(names, got)))


def check():
    rng = random.Random(1)
    for i in range(300):
        n = a_number(rng)
        assert len(n) == 16 and not luhn_ok(n) and fix("، ".join(group(n[j:j + 2]) for j in range(0, 16, 2))) == n, n
        for act, t in (("old_new", "لا، ماشي OLD، راه NEW"), ("place_new", "الزوج PLACE هو NEW"), ("asked_new", "لا، NEW")):
            text, number, _, move = fill(act, t, rng)
            assert check_move(move, text, number) == move and number[2 * move["place"] - 2:2 * move["place"]] != move["new"], (text, number, move)
    assert lines('1. أنا هو\n- "ماشي أنا"\n\nHere:') == ["أنا هو", "ماشي أنا"]
    s = split([{"kind": "twins", "at": "yours", "payment": "p", "ask": ""}, {"kind": "number", "act": "old_new", "ask": ""}], ["أنا درتها || ماشي أنا درتها\nغلط", "ماشي OLD، NEW\nماشي OLD"])
    assert [r["act"] for r in s] == ["me", "not_me", "old_new"] and s[0]["group"] == s[1]["group"]
    t = mistakes([{"text": "انا لي مشيت", "heard": "أنا اللي مشيت"}] * 3)
    assert t["لي"] == [("اللي", 3)] and "مشيت" not in t
    assert all(mishear("ماشي انا لي درتها", t, rng) == "ماشي انا اللي درتها" for _ in range(5))  # "machi" and "ana" never change
    m, a = picked_letter("x", "r", list("abcdefg"), rng, False)
    assert f"{a}: r" in m[1]["content"] and picked_letter("x", "r", list("abcdefg"), rng, True)[1] == "O"
    base = {"kind": "call", "at": "told", "act": "told_bank", "payment": "p", "text": "x", "hard": True}
    assert [meaning({**base, "read": x}) for x in ("J", "N", "I", "A")] == ["told_bank", "told_other", "told_other", None] and meaning({**base, "hard": False, "read": "I"}) is None
    call = "CALLER: ألو\nRECEIVER: ألو\nCALLER: لاباس؟\nRECEIVER: لاباس"
    assert meaning({"kind": "normal", "text": call}) == "normal" and meaning({"kind": "normal", "text": call + "\nCALLER: عطيني الكود"}) is None
    assert {part(str(i)) for i in range(200)} == {"dev", "grpo", "train"}
    assert [x["text"] for x in clean([{"by": "gemma", "text": "(يضحك) اه انا"}, {"by": "qwen", "text": "اه"}, {"by": "gemma", "text": "اه 你"}, {"text": "(x)"}])] == ["اه انا", "(x)"]
    assert all(BACKWARDS.search(t) for t in ("راه OLD ماشي NEW", "OLD و ماشي NEW", "دير OLD في بلاصت NEW", "دير OLD فبلاصة NEW", "دير OLD بلاصت NEW"))
    assert not any(BACKWARDS.search(t) for t in ("ماشي OLD، NEW", "NEW ماشي OLD", "OLD ماشي هي، NEW", "دير NEW فبلاصت OLD", "OLD دير بلاصتها NEW"))
    asked, y = number_prompt("لا ماشي ستة وسبعين، تسعة وسبعين", "4107769083016667", "?")[1]["content"], '{"act":"correct","place":3,"new":"79"}'
    assert [reward(a, asked, y) for a in (y, '{"act":"unclear"}', '{"act":"yes"}', "79 {")] == [1, -0.2, -2, -2] and reward('{"act":"unclear"}', asked, '{"act":"unclear"}') == 1
    assert sureness([{"messages": [{"content": "A"}]}] * 2, [{"answer": "A", "p": {"A": 1}}, {"answer": "B", "p": {"B": 1}}]) == {"right": 0.5, "said": 1, "brier": 0.5, "wrong and above 90%": 0.5}
    assert all(not fix(w) for o in ORDINALS for w in o)  # a place is never heard as a digit
    print("ok:", len(jobs()), "requests,", len(more_jobs()), "more,", len(rare_jobs()), "rare")


def phrases():
    """The number phrases used most, for the owner to correct in Obsidian."""
    assert not NOTE.exists(), "the note exists already, and may hold the owner's corrections"
    rng, text = random.Random(SEED), []
    good = [r for r in read(OUT / "said.jsonl") if r["kind"] == "number" and meaning(r)]
    for act, n, title in (("old_new", 14, "It isn't OLD, it's NEW"), ("place_new", 7, "The pair number PLACE is NEW"), ("asked_new", 6, "No, it's NEW"), ("restart", 7, "Start again from the beginning"), ("no", 6, "No")):
        text += [f"\n## {title}"] + [f"- `{r['group']}` {r['text']}" for r in rng.sample([r for r in good if r["act"] == act and part(r["group"]) == "train"], n)]
    NOTE.write_text("""# Yaqin Phrases

Back: [[Yaqin Plan]] · Written by AI (Gemma), used many times in training

**For you:** read each line. If it sounds wrong, change it here, right after the code. If it's hopeless, delete the words and leave the code.
Keep the words OLD, NEW and PLACE: they become numbers later (OLD = 76, NEW = 79, PLACE = التالت).
""" + "\n".join(text) + "\n", encoding="utf-8")
    print(NOTE)


# "76 ماشي 79" = 76 is right (owner, 2026-12-28), and "put 76 in the place of 79" too: there the answer NEW is the wrong one
BACKWARDS = re.compile(r"OLD\W+(?:و\s+)?ماشي\W+NEW|(?:دير|حط|كتب)\W+(?:ليا\s+)?OLD\W+(?:في\s+)?ف?بلاص[تة]\W+NEW")


def clean(said: list[dict]) -> list[dict]:
    """Without Qwen's sentences (read on 2026-12-28: mixed dialects, nonsense), stage directions like (laughs), and other alphabets. Without number phrases that say the opposite of their answer."""
    said = [r for r in said if not BACKWARDS.search(r["text"])]
    out = [{**r, "text": re.sub(r"\s+", " ", re.sub(r"\([^)]*\)|\*[^*]*\*", " ", r["text"])).strip()} if r.get("by") else r for r in said if r.get("by") != "qwen"]
    return [r for r in out if not r.get("by") or (r["text"] and not re.search(r"[^\W\d_A-Za-z\u0600-\u06ff]", r["text"]))]


def rows():
    out = build(clean(read(OUT / "said.jsonl")), read(HERE / "out" / "translate" / "all.jsonl"), read(HERE / "out" / "mistakes.jsonl"), owner_fixes())
    for side, xs in out.items():
        (OUT / f"{side}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in xs), encoding="utf-8")
        print(side, len(xs), dict(collections.Counter(r["kind"] for r in xs)))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in ("hf", "hf_job", "hf_get"):
        sys.exit(globals()[sys.argv[1]](sys.argv[2]))
    check()
    for step in (phrases, rows, table):
        if step.__name__ in sys.argv:
            step()
