"""Run Sirocco-ASR-v1 on Modal (GPU) over a manifest and save everything the error score needs.

Why Modal: on this laptop, Windows Smart App Control blocks numba's DLL, and Sirocco's audio front-end needs librosa,
which imports numba. Linux on Modal has no such block.

    python -m modal run build/sirocco_modal.py --manifest build/out/jedda.jsonl --name jedda
    python -m modal run build/sirocco_modal.py --manifest build/out/manifest.jsonl --name train --limit 100

Writes build/out/sirocco/<name>.jsonl, one row per (clip, audio version, digits on/off):
  id, audio_key ("audio" = 8 kHz phone, "audio_clean" = 16 kHz), digits, text, confidence, words [{word,start,end}],
  cands [{text, att, n_att, ctc, n_ctc}] (every candidate Sirocco rescored: its attention and CTC log-probs),
  chosen (index into cands), duration_s, seconds (GPU time).
Resumable: rows already in the output file are skipped. Audio is sent from this machine; nothing is stored on Modal.
"""
import json
from pathlib import Path

import modal

REPO, REV = "AI71ai/Sirocco-ASR-v1", "c3abe7b714b0ae525bee8271d4f779ea961924e6"  # the revision whose code we read


def _download():
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, revision=REV, ignore_patterns=["assets/*"])


image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", "transformers==5.14.1", "librosa", "soundfile", "julius", "numpy", "huggingface_hub")
         .run_function(_download)
         .apt_install("ffmpeg"))  # for listen_again; last, so the model is not downloaded again
app = modal.App("jedda-sirocco", image=image)


@app.cls(gpu="L4", timeout=3600, scaledown_window=120, max_containers=8)  # cap cold starts on big runs
class Sirocco:
    @modal.enter()
    def load(self):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(REPO, revision=REV, trust_remote_code=True).to("cuda").eval()
        self.tok = self.model._processor().tokenizer
        self.rec = {}
        m = self.model
        att0, ctc0 = m._attention_logprob, m._ctc_logprob

        def att(enc, P, cand, chunk=32):  # record what the rescoring pass sees, then return it unchanged
            r = att0(enc, P, cand, chunk)
            self.rec["att"] = [(list(t), s) for (_, t), s in zip(cand, r)]
            return r

        def ctc(logits, fmask, cand):
            r = ctc0(logits, fmask, cand)
            self.rec["ctc"] = [(list(t), s) for (_, t), s in zip(cand, r)]
            return r

        m._attention_logprob, m._ctc_logprob = att, ctc
        self.torch = torch

    @modal.method()
    def run(self, items: list[dict]) -> list[dict]:
        """items: {id, audio_key, digits, wav (bytes)}. One clip at a time, so the recorded candidates map to it."""
        import io, time
        import soundfile as sf
        out = []
        for it in items:
            a, sr = sf.read(io.BytesIO(it["wav"]), dtype="float32", always_2d=True)
            self.rec.clear()
            t = time.time()
            with self.torch.inference_mode():
                r = self.model.transcribe({"array": a.mean(1), "sampling_rate": sr}, digits=it["digits"],
                                          word_timestamps=True, confidence=True)
            sec = time.time() - t
            assert len(self.rec.get("att", [])) == len(self.rec.get("ctc", [])), "att/ctc candidate lists differ"
            cands = [{"text": self.tok.decode(at_ids, skip_special_tokens=True).strip(), "att": a_s, "n_att": len(at_ids),
                      "ctc": c_s, "n_ctc": len(c_ids)}
                     for (at_ids, a_s), (c_ids, c_s) in zip(self.rec.get("att", []), self.rec.get("ctc", []))]
            chosen = next((k for k, c in enumerate(cands) if c["text"] == r["text"]), None)
            out.append({"id": it["id"], "audio_key": it["audio_key"], "digits": it["digits"], "text": r["text"],
                        "confidence": r["confidence"], "words": r["words"], "cands": cands, "chosen": chosen,
                        "duration_s": round(len(a) / sr, 3), "seconds": round(sec, 3)})
        return out

    @modal.method()
    def listen_again(self, wav: bytes, copies: dict[str, str]) -> dict:
        """copies: {name: ffmpeg filter}. The copies are made here (one upload) and heard in one batch: much faster than run()."""
        import io, subprocess, time
        import soundfile as sf
        from concurrent.futures import ThreadPoolExecutor

        def change(filt):
            out = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-af", filt, "-ar", "8000", "-c:a", "pcm_mulaw", "-f", "wav", "pipe:1"],
                                 input=wav, capture_output=True, check=True, timeout=20).stdout
            a, sr = sf.read(io.BytesIO(out), dtype="float32", always_2d=True)
            return {"array": a.mean(1), "sampling_rate": sr}

        t = time.time()
        with ThreadPoolExecutor(len(copies)) as pool:
            sounds = list(pool.map(change, copies.values()))
        made = time.time() - t
        with self.torch.inference_mode():
            texts = self.model.transcribe(sounds, digits=False, batch_size=len(sounds))
        return {"texts": dict(zip(copies, texts, strict=True)), "copy_s": round(made, 3), "seconds": round(time.time() - t, 3)}


@app.local_entrypoint()
def main(manifest: str, name: str, keys: str = "audio,audio_clean", digits: str = "0,1", limit: int = 0,
         batch: int = 40, every: int = 1):
    man = Path(manifest)
    rows = [json.loads(l) for l in man.open(encoding="utf-8")]
    rows = rows[:limit] if limit else rows
    # shortcut: --every N keeps 1 in N train rows (all dev rows) when upload is slow; rerun with --every 1 to complete
    rows = [r for i, r in enumerate(rows) if r.get("split") != "train" or i % every == 0]
    dst = man.parent / "sirocco" / f"{name}.jsonl"
    dst.parent.mkdir(exist_ok=True)
    done = {(r["id"], r["audio_key"], r["digits"]) for r in map(json.loads, dst.open(encoding="utf-8"))} if dst.exists() else set()
    todo = [{"id": r["id"], "audio_key": k, "digits": bool(int(d)), "path": man.parent / r[k], "dev": r.get("split") != "train"}
            for r in rows for k in keys.split(",") for d in digits.split(",")
            if (r["id"], k, bool(int(d))) not in done]
    __import__("random").Random(0).shuffle(todo)  # any partial run is a random mix of kinds, not all phone first
    todo.sort(key=lambda it: not it.pop("dev"))  # dev clips first: they pick the training set and fit Platt
    print(f"{len(todo)} to run, {len(done)} already in {dst}")
    # keep each call under ~1.5 MB: bigger inputs go through Modal's blob upload, which fails here ("SSL connection is closed")
    chunks, cur, size = [], [], 0
    for it in todo:
        n = it["path"].stat().st_size
        if cur and (size + n > 1_500_000 or len(cur) >= batch):
            chunks.append(cur)
            cur, size = [], 0
        cur.append(it)
        size += n
    chunks += [cur] if cur else []
    # map() over many inputs spammed "SSL connection is closed" on this network and crawled; a few plain .remote() calls
    # in threads run fine. Failed batches are skipped and picked up by the next (resumable) run.
    from concurrent.futures import ThreadPoolExecutor, as_completed
    model = Sirocco()

    def call(c):
        return model.run.remote([{**{k: v for k, v in it.items() if k != "path"}, "wav": it["path"].read_bytes()} for it in c])

    ok = bad = 0
    with dst.open("a", encoding="utf-8") as f, ThreadPoolExecutor(8) as pool:  # one call per container (max_containers=8)
        futs = [pool.submit(call, c) for c in chunks]
        for n, fu in enumerate(as_completed(futs), 1):
            try:
                res = fu.result()
            except Exception as e:  # noqa: BLE001 - keep going; the next run retries what is missing
                bad += 1
                print(f"batch failed ({type(e).__name__}: {e})")
                continue
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in res)
            f.flush()
            ok += len(res)
            if n % 10 == 0 or n == len(futs):
                print(f"{n}/{len(futs)} batches, {ok} clips done, {bad} batches failed")
