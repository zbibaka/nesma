"""Put English banking questions and phone calls into Moroccan Darija with two open models, on Modal: the 200-row test.

    python -m modal run --detach build/translate_modal.py::get          # weights + Banking77 to Modal (CPU only, once)
    python -m modal run build/translate_modal.py::test                  # 200 rows, both models at the same time
    python -m modal run --detach build/translate_modal.py::everything   # every row, Gemma on 3 GPUs -> all.jsonl
    python -X utf8 build/translate_modal.py clean                       # fixes all.jsonl, keeps the first version as all_raw.jsonl

Rows: 154 Banking77 questions (2 for each of the 77 topics) + 46 calls (23 scam, 23 normal, 200 words at most).
Writes build/out/translate/rows.jsonl (id, kind, label, source, en, gemma, qwen) and stats.json (time, tokens, problems).
Reads the volume "yaqin-data" (made by get_data_modal.py) and never writes to it.
"""
import json
import random
import re
import sys
from pathlib import Path

import modal

MODELS = {  # both Apache 2.0, so what they write can be published
    "gemma": ("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475"),
    "qwen": ("Qwen/Qwen3.5-27B-FP8", "97f5941bf617e31c5e237364a8602ce3f03a551a"),
}
BANK = ("PolyAI/banking77", "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6")  # CC BY 4.0
SEED, H100_PER_S = 20261227, 0.001192  # price: modal.com/pricing, the higher of the two pages seen on 2026-12-27

data = modal.Volume.from_name("yaqin-data").read_only()
work = modal.Volume.from_name("yaqin-translate", create_if_missing=True)
small = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub>=1.2", "pandas", "pyarrow")
gpu = modal.Image.debian_slim(python_version="3.12").uv_pip_install("vllm==0.36.0")
app = modal.App("yaqin-translate")

STYLE = """You write Moroccan Darija exactly as people in Casablanca speak it on the phone, in Arabic letters.
Rules:
- Real spoken Darija: ديال، باش، بغيت، واش، شنو، علاش، كيفاش، دابا، ماشي، ما...ش. Never Modern Standard Arabic (no لماذا، ماذا، هل، سوف، الذي، لقد) and never Egyptian or Gulf Arabic.
- Use the French words Moroccans really say, in Arabic letters: لاكارط، الكونط، الفيرمون، الكود، لابليكاسيون، الڭيشي.
- Keep the meaning, the tone and the level of politeness. Do not add, explain or answer anything.
- Money is in dirhams (درهم): keep the same digits ($10,000 -> 10000 درهم), never مليون or ألف. The bank charges the customer: the customer says قطعتو ليا or تقطعو ليا, the bank says نقطعو ليك. To pay someone is نخلصوك.
- Never write the name of a real bank, company, shop or product, foreign ones included (Microsoft, Windows, Amazon, Netflix, Norton...): say what it is, like البنك، شركة ديال الإنفورماتيك، واحد السيت ديال الشرا. Only these ways to pay keep their name: فيزا، ماستركارد، آبل پاي، ڭوڭل پاي.
- Speak to a man or to a woman, and keep it the same until the end.
"""
ASK = {
    "question": STYLE + """
Task: rewrite the bank customer's English message as a Moroccan customer would say it. Keep every number.
Examples:
I lost my card. -> توضرات ليا لاكارط ديالي.
Why was my payment declined? -> علاش ما دازش ليا الخلاص؟
How long does a transfer take? -> شحال كياخد الفيرمون باش يوصل؟
Reply with the Darija message only.""",
    "call": STYLE + """
Task: retell this English phone call as if it happened in Morocco. It is used to teach a bank's safety system to tell scams from normal calls, so keep it a scam if it is a scam and normal if it is normal.
- Every person gets a Moroccan name, never an English one. Use the names given below when a name is said, and no others.
- Swap American things for Moroccan ones: the social security NUMBER -> رقم لاكارط ناسيونال, the Social Security OFFICE -> الضمان الاجتماعي, tax office -> الضرائب, gift cards -> تعبئة.
- Never write a full card number, phone number, code or address: say that the person gives it, without the digits.
- Keep the same number of turns, in the same order.
Format: one turn per line, starting with CALLER: or RECEIVER: and then the Darija text. Nothing else.""",
}

REAL = re.compile(r"microsoft|windows|amazon|netflix|norton|google(?! pay)|chrome|macbook|ميكروسوفت|ويندوز|[أا]مازون|نيتفليكس|نتفليكس|نورتون|كروم|ماك ?بوك|(?<!\w)[أآا]بل(?!\w| پاي| باي)|[ڭگج]و[ڭگج]ل(?! پاي| باي)|تومسون|ديفيس|[إا]يميلي", re.I)


# In the public sets many "normal" calls still have a bank or an office asking for a code or an ID. Yaqin must never learn that this is fine.
ASKS = re.compile(r"verif|confirm (your|the|some)|\bcodes?\b|passw|\bpin\b|social security|\bssn\b|\b(card|account|id) (number|info|details)|credit card|personal (info|details)|\blink\b|remote|download|gift card|\bwire\b|warranty|virus|\birs\b", re.I)


MEN = "محمد يوسف كريم رشيد عادل سعيد نبيل خالد أمين المهدي عمر بلال أيوب زكرياء هشام طارق عبد_الله منير أنس مصطفى".split()
WOMEN = "فاطمة خديجة مريم سلمى نادية حنان ليلى إيمان سميرة هدى زينب أسماء كوثر نجاة لطيفة وفاء غيثة سكينة بشرى سناء".split()


def prompt(r: dict) -> str:
    """The instructions for one row. Calls get their own names, always the same for the same call."""
    if r["kind"] != "call":
        return ASK["question"]
    a, b, c = random.Random(r["en"]).sample([f"{n} (a man)" for n in MEN] + [f"{n} (a woman)" for n in WOMEN], 3)
    return ASK["call"] + f"\nNames: CALLER is {a}, RECEIVER is {b}, anybody else is {c}.".replace("_", " ")


def fix_charge(da: str) -> str:
    """The first instructions made customers say "we charged me" (نقطعتو ليا، نقطعو ليا). -> قطعتو ليا، تقطعو ليا"""
    da = da.replace("نقطعتو", "قطعتو")
    return re.sub(r"(?<!\w)(و?)(كت|غات|غتـ|غت|)نقطع(و?ش?)(?= ليا)", lambda m: m[1] + (m[2].rstrip("ـ") or "ت") + "قطع" + m[3], da)


def turns(text: str) -> list[tuple[str, str]]:
    """'Suspect: hi Innocent: hello' or one turn per line -> [(caller|receiver, text)]."""
    parts = re.split(r"\b(caller|receiver|suspect|innocent)\b\W{0,3}:\s*", text, flags=re.I)
    who = {"suspect": "caller", "innocent": "receiver"}
    return [(who.get(w.lower(), w.lower()), t.strip(" *\n")) for w, t in zip(parts[1::2], parts[2::2]) if t.strip(" *\n")]


def problems(kind: str, en: str, da: str) -> list[str]:
    """Cheap automatic warnings. They do not say if the Darija sounds real: only a person can."""
    out, letters = [], re.findall(r"[^\W\d_]", re.sub(r"\b(CALLER|RECEIVER)\b", "", da))
    if not da.strip():
        return ["empty"]
    if letters and sum("\u0600" <= c <= "\u06ff" for c in letters) / len(letters) < 0.9:
        out.append("not Arabic letters")
    if re.search(r"(?<!\w)(لماذا|ماذا|هل|سوف|الذي|التي|لقد|ليس|يمكنني|أستطيع)(?!\w)", da):
        out.append("standard Arabic")
    if re.search(r"(?<!\w)(عايز|عاوز|ازاي|إزاي|مش|ده|دي|أبغى|وش)(?!\w)", da):
        out.append("other dialect")
    if REAL.search(da):
        out.append("real name")
    if kind == "question" and sorted(re.findall(r"\d+", en)) != sorted(re.findall(r"\d+", da)):
        out.append("number changed")
    if "مليون" in da and "million" not in en.lower():
        out.append("amount changed")
    if kind == "call":
        if [w for w, _ in turns(en)] != [w for w, _ in turns(da)]:
            out.append("turns changed")
        if re.search(r"\d(?:[\s-]?\d){7,}", da):
            out.append("long number")
    return out


@app.function(image=small, volumes={"/work": work}, timeout=3600, cpu=4, memory=8192)
def fetch(name: str) -> str:
    from huggingface_hub import snapshot_download
    if name == "banking77":
        snapshot_download(BANK[0], repo_type="dataset", revision=BANK[1], local_dir="/work/banking77")
    else:
        repo, rev = MODELS[name]
        snapshot_download(repo, revision=rev, local_dir=f"/work/{name}", ignore_patterns=["*.png", "*.jpg"], max_workers=16)
    work.commit()
    return name


@app.function(image=small, volumes={"/work": work.read_only(), "/data": data}, timeout=300)
def pick() -> list[dict]:
    """The 200 rows. Same seed, same rows."""
    import pandas as pd
    import pyarrow.parquet as pq
    p = "/work/banking77/data/train-00000-of-00001.parquet"
    names = json.loads(pq.read_schema(p).metadata[b"huggingface"])["info"]["features"]["label"]["names"]
    q = pd.read_parquet(p).drop_duplicates("text").groupby("label").sample(2, random_state=SEED)
    rows = [{"kind": "question", "label": names[r.label], "source": "PolyAI/banking77", "en": r.text.strip()} for r in q.itertuples()]
    c = calls()
    c = c[c.en.str.split().str.len().le(200)]
    rows += c.groupby("label").sample(23, random_state=SEED).to_dict("records")
    return [{"id": f"t{i:03d}", **r} for i, r in enumerate(rows)]


def calls(clean: bool = True):
    """All the English calls, as a table. clean: without the "normal" ones where somebody asks for something secret (see ASKS)."""
    import pandas as pd
    out = []
    for name, col in (("scam_single", "labels"), ("scam_multi", "labels"), ("scam_phone", "label")):
        for f in sorted(Path("/data", name).rglob("*train*")):
            if f.suffix in (".csv", ".parquet"):
                d = pd.read_csv(f) if f.suffix == ".csv" else pd.read_parquet(f)
                out += [{"kind": "call", "label": "scam" if r[col] == 1 else "normal", "topic": r["type"], "source": name,
                           "en": "\n".join(f"{w.upper()}: {t}" for w, t in turns(r["dialogue"]))} for r in d.to_dict("records")]
    c = pd.DataFrame(out).drop_duplicates("en")
    c = c[c.en.str.count("\n").ge(2)]
    return c[(c.label == "scam") | ~c.en.str.contains(ASKS)] if clean else c


@app.function(image=small, volumes={"/data": data}, timeout=300)
def count() -> str:
    a, b = calls(clean=False), calls()
    left = b[b.label == "normal"]
    return "\n".join([str(a.groupby(["source", "label"]).size()), "after the filter:", str(b.groupby(["source", "label"]).size()), str(left.topic.value_counts().head(15)),
                      "words, median: " + str(b.groupby("label").en.apply(lambda t: t.str.split().str.len().median()).to_dict()), *left.en.sample(3, random_state=1).str[:500]])


@app.function(image=gpu, gpu="H100", volumes={"/work": work.read_only()}, timeout=1800, scaledown_window=2)
def write(name: str, rows: list[dict]) -> dict:
    import time
    t0 = time.time()
    from vllm import LLM, SamplingParams
    llm = LLM(f"/work/{name}", max_model_len=4096, max_num_seqs=256, gpu_memory_utilization=0.92, limit_mm_per_prompt={"image": 0, "video": 0}, seed=SEED)
    t1 = time.time()
    out = llm.chat([[{"role": "system", "content": ASK[r["kind"]]}, {"role": "user", "content": r["en"]}] for r in rows],
                   SamplingParams(temperature=0.3, top_p=0.95, max_tokens=1500), chat_template_kwargs={"enable_thinking": False})
    t2 = time.time()
    return {"name": name, "load_s": round(t1 - t0), "write_s": round(t2 - t1, 1), "tokens": sum(len(o.outputs[0].token_ids) for o in out),
            "cut": [r["id"] for r, o in zip(rows, out) if o.outputs[0].finish_reason != "stop"],
            "texts": [o.outputs[0].text.strip() for o in out]}


@app.function(image=small, volumes={"/work": work.read_only(), "/data": data}, timeout=300)
def pick_all() -> list[dict]:
    import pandas as pd
    import pyarrow.parquet as pq
    rows = []
    for split in ("train", "test"):
        p = f"/work/banking77/data/{split}-00000-of-00001.parquet"
        names = json.loads(pq.read_schema(p).metadata[b"huggingface"])["info"]["features"]["label"]["names"]
        rows += [{"kind": "question", "label": names[r.label], "source": "PolyAI/banking77", "split": split, "en": r.text.strip()}
                 for r in pd.read_parquet(p).itertuples()]
    rows += [{**r, "split": "train"} for r in calls().to_dict("records")]
    rows = list({r["en"]: r for r in reversed(rows)}.values())[::-1]  # the same text twice: keep the first
    return [{"id": f"a{i:05d}", **r} for i, r in enumerate(rows)]


@app.function(image=gpu, gpu="H100", volumes={"/work": work}, timeout=3600, scaledown_window=2)
def write_all(shard: int, rows: list[dict]) -> dict:
    """Translate, then try again up to 2 times where problems() warns. Every pass is saved on the volume."""
    import time
    t0 = time.time()
    from vllm import LLM, SamplingParams
    llm = LLM("/work/gemma", max_model_len=8192, max_num_seqs=256, gpu_memory_utilization=0.92, limit_mm_per_prompt={"image": 0, "video": 0}, seed=SEED)
    todo, tokens = rows, 0
    for k in range(3):
        out = llm.chat([[{"role": "system", "content": prompt(r)}, {"role": "user", "content": r["en"]}] for r in todo],
                       SamplingParams(temperature=0.3 + 0.2 * k, top_p=0.95, max_tokens=4000), chat_template_kwargs={"enable_thinking": False})
        for r, o in zip(todo, out, strict=True):
            o = o.outputs[0]
            tokens += len(o.token_ids)
            bad = problems(r["kind"], r["en"], o.text) + ["cut"] * (o.finish_reason != "stop")
            if "da" not in r or len(bad) < len(r["warnings"]):
                r["da"], r["warnings"] = o.text.strip(), bad
        Path("/work/out").mkdir(exist_ok=True)
        Path(f"/work/out/all_{shard}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        work.commit()
        todo = [r for r in rows if r["warnings"]]
        if not todo:
            break
    return {"rows": rows, "tokens": tokens, "seconds": round(time.time() - t0)}


@app.local_entrypoint()
def everything(gpus: int = 3):
    rows = pick_all.remote()
    print(len(rows), "rows", flush=True)
    done = list(write_all.starmap([(i, rows[i::gpus]) for i in range(gpus)]))
    rows = sorted((r for d in done for r in d["rows"]), key=lambda r: r["id"])
    bad = [w for r in rows for w in r["warnings"]]
    dst = Path(__file__).parent / "out" / "translate"
    (dst / "all.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    stats = {"rows": len(rows), "tokens": sum(d["tokens"] for d in done), "seconds": [d["seconds"] for d in done],
             "usd": round(sum(d["seconds"] for d in done) * H100_PER_S, 2), "rows_with_a_warning": sum(bool(r["warnings"]) for r in rows),
             "warnings": {w: bad.count(w) for w in sorted(set(bad))}}
    (dst / "all_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


def clean():
    """all_raw.jsonl (what the GPUs wrote) -> all.jsonl: verb fixed, rows with letters of another alphabet dropped, warnings redone."""
    dst = Path(__file__).parent / "out" / "translate"
    raw = dst / "all_raw.jsonl"
    if not raw.exists():
        (dst / "all.jsonl").rename(raw)
    rows, changed = [json.loads(l) for l in raw.open(encoding="utf-8")], 0
    keep = []
    for r in rows:
        if re.search(r"[\u1100-\u11ff\u3040-\u30ff\u3130-\u318f\u4e00-\u9fff\uac00-\ud7af]", r["da"]):
            continue
        da = fix_charge(r["da"])
        changed += da != r["da"]
        keep.append({**r, "da": da, "warnings": problems(r["kind"], r["en"], da)})
    (dst / "all.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
    print(len(keep), "rows kept,", len(rows) - len(keep), "dropped,", changed, "fixed,", sum(bool(r["warnings"]) for r in keep), "with a warning")


@app.local_entrypoint()
def get():
    for n in fetch.map([*MODELS, "banking77"], order_outputs=False):
        print("ready:", n, flush=True)


@app.local_entrypoint()
def look():
    print(count.remote())


@app.local_entrypoint()
def test(models: str = "gemma,qwen", out: str = "rows"):
    dst = Path(__file__).parent / "out" / "translate"
    dst.mkdir(parents=True, exist_ok=True)
    rows = pick.remote()
    assert len(rows) == 200 and len({r["en"] for r in rows}) == 200, len(rows)
    stats = {}
    for r in write.starmap([(n, rows) for n in models.split(",")]):
        for row, text in zip(rows, r.pop("texts"), strict=True):
            row[r["name"]] = text
        bad = [p for row in rows for p in problems(row["kind"], row["en"], row[r["name"]])]
        r["warnings"] = {p: bad.count(p) for p in sorted(set(bad))}
        r["usd"] = round((r["load_s"] + r["write_s"]) * H100_PER_S, 2)
        stats[r["name"]] = r
    (dst / f"{out}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (dst / ("stats.json" if out == "rows" else f"{out}_stats.json")).write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":  # python build/translate_modal.py: checks the text rules, no Modal job
    assert turns("Suspect: Hi.  Innocent: Who?") == [("caller", "Hi."), ("receiver", "Who?")]
    assert turns("CALLER: ألو\nRECEIVER: شكون؟") == [("caller", "ألو"), ("receiver", "شكون؟")]
    assert problems("question", "Pay 50 now", "خلص 50 درهم دابا") == []
    assert problems("question", "Pay 50 now", "هل أدفع 60؟") == ["standard Arabic", "number changed"]
    assert problems("call", "CALLER: a\nRECEIVER: b", "CALLER: ألو") == ["turns changed"]
    assert problems("call", "CALLER: a", "CALLER: 4000 1234 5678 9010") == ["long number"]
    assert problems("question", "Hi", "") == ["empty"]
    assert problems("question", "Hi", "لابليكاسيون مقابل") == [] and problems("call", "CALLER: $10,000", "CALLER: 10 د المليون درهم") == ["amount changed"]
    assert ASKS.search("I'll send you a verification code") and not ASKS.search("Your appointment is on Monday, is that still good?")
    assert problems("question", "Hi", "معاك السيبور ديال ميكروسوفت") == ["real name"] and problems("question", "Hi", "واش كاين آبل پاي") == []
    a = prompt({"kind": "call", "en": "x"})
    assert a == prompt({"kind": "call", "en": "x"}) != prompt({"kind": "call", "en": "y"}) and "_" not in a.split("Names:")[1]
    assert fix_charge("علاش نقطعتو ليا 5 درهم") == "علاش قطعتو ليا 5 درهم" and fix_charge("غادي نقطعو ليا") == "غادي تقطعو ليا"
    assert fix_charge("واش غتـنقطعو ليا وكتنقطع ليا") == "واش غتقطعو ليا وكتقطع ليا" and fix_charge("غادي نقطعو ليك") == "غادي نقطعو ليك"
    print("ok")
    if "clean" in sys.argv:
        clean()
