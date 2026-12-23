"""Run a second speech model, fihrIA-ASR-1.7B, on the real recordings (phone audio) for the second-model alarm.

    python -m modal run second_model_modal.py

Different base from Sirocco (Qwen3-ASR, not Cohere), so it should make different mistakes. Apache 2.0.
Clips: JEDDA (phone, and clean as "jedda clean"), the labelled real dev clips, the no-number clips and the demo's saved
recordings (phone, "demo"). `compare_fihria.py` scores them against Nesma. Writes out/fihria.jsonl: set, id, raw, text.
Resumable: clips already in the file are skipped.
"""
import json
from pathlib import Path

import modal

REPO, REV = "fihriaLab/fihrIA-ASR-1.7B", "7ff3a2d06dbb94dd399380d5b1dfa86b81cc865c"


def _download():
    from huggingface_hub import snapshot_download
    snapshot_download(REPO, revision=REV, ignore_patterns=["*.png"], local_dir="/model")


image = (modal.Image.debian_slim(python_version="3.12").apt_install("sox", "ffmpeg")
         .pip_install("qwen-asr==0.0.6", "huggingface_hub").run_function(_download))
app = modal.App("nesma-second-model", image=image)


@app.cls(gpu="L4", timeout=1200, scaledown_window=60, max_containers=2)
class Fihria:
    @modal.enter()
    def load(self):
        from functools import partial
        import torch
        from qwen_asr import Qwen3ASRModel
        self.model = Qwen3ASRModel.from_pretrained("/model", dtype=torch.bfloat16, device_map="cuda:0",
                                                   max_inference_batch_size=16, max_new_tokens=256)
        # qwen-asr 0.0.6 waits for another model's end token, so every clip ran to 256 tokens (known issue on the model card)
        m = self.model.model
        m.generate = partial(m.generate, eos_token_id=self.model.processor.tokenizer.eos_token_id)

    @modal.method()
    def run(self, items: list[dict]) -> list[dict]:
        import io, re
        import soundfile as sf
        audio = []
        for it in items:
            a, sr = sf.read(io.BytesIO(it["wav"]), dtype="float32", always_2d=True)
            audio.append((a.mean(1), sr))
        out = []
        for it, r in zip(items, self.model.transcribe(audio=audio, language=None), strict=True):
            m = re.search(r"language\s+([A-Za-z]+)\s*(?:<asr_text>)?\s*(.*)", r.text.strip(), re.DOTALL)  # from its model card
            out.append({"set": it["set"], "id": it["id"], "raw": r.text, "text": m.group(2).strip() if m else r.text.strip()})
        return out


@app.local_entrypoint()
def main():
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from labels import truth
    out = Path(__file__).parent / "out"
    load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
    rows = ([("jedda", r) for r in load(out / "jedda.jsonl")] + [("nonumber", r) for r in load(out / "nonumber.jsonl")]
            + [("jedda clean", {**r, "audio": r["audio_clean"]}) for r in load(out / "jedda.jsonl")]
            + [("demo", r) for r in load(out / "demo" / "saved.jsonl")]
            + [("real dev", r) for r in load(out / "manifest.jsonl") if r["origin"] == "real" and truth(r) is not None])
    dst = out / "fihria.jsonl"
    done = {(r["set"], r["id"]) for r in load(dst)} if dst.exists() else set()
    todo = [(s, r) for s, r in rows if (s, r["id"]) not in done]
    chunks = [todo[i:i + 8] for i in range(0, len(todo), 8)]
    print(f"{len(todo)} to run, {len(done)} done")
    model = Fihria()
    call = lambda c: model.run.remote([{"set": s, "id": r["id"], "wav": (out / r["audio"]).read_bytes()} for s, r in c])
    with dst.open("a", encoding="utf-8") as f, ThreadPoolExecutor(4) as pool:
        for n, fu in enumerate(as_completed([pool.submit(call, c) for c in chunks]), 1):
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in fu.result())
            f.flush()
            print(f"{n}/{len(chunks)} batches")
