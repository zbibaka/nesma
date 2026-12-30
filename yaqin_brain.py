"""Yaqin's small model on a Modal GPU, for the call page (yaqin_call.py).

    python -X utf8 build/yaqin_brain.py      # once: copies the two final models from the private Hugging Face bucket to the private Modal volume "yaqin"

The copy uses links that expire, one for each file: no Hugging Face key is sent to Modal.
"""
import modal

from sirocco_modal import app
from yaqin_train import ROOT, chain, models, trainer

MODEL, ASK = "cal", "ask"  # what an answer means; which question it is (yaqin_questions_train.py)
image = trainer.add_local_python_source("sirocco_modal", "yaqin_train", "yaqin_brain")


@app.cls(image=image, gpu="L4", volumes={ROOT: models}, timeout=600, scaledown_window=600, max_containers=1)
class Brain:
    @modal.enter()
    def load(self):
        from yaqin_train import load
        self.models = {n: load(n) for n in (MODEL, ASK)}

    @modal.method()
    def think(self, prompts: list[list[dict]], name: str = MODEL) -> dict:
        """prompts: from yaqin_model.call_prompt, or question_prompts for the model ASK. The model's % for each letter, for each prompt."""
        import time
        from yaqin_train import answer
        t = time.time()
        got = answer(*self.models[name], [{"kind": "call", "messages": [*p, {"role": "assistant", "content": "O"}]} for p in prompts])
        return {"p": [g["p"] for g in got], "seconds": round(time.time() - t, 3)}

    @modal.method()
    def move(self, prompts: list[list[dict]]) -> dict:
        """prompts: from yaqin_model.number_prompt. The model's answer to each, as text: yaqin_model.check_move reads it."""
        import time
        from yaqin_train import answer
        t = time.time()
        got = answer(*self.models[MODEL], [{"kind": "number", "messages": [*p, {"role": "assistant", "content": ""}]} for p in prompts])
        return {"moves": [g["answer"] for g in got], "seconds": round(time.time() - t, 3)}


@app.function(image=image, volumes={ROOT: models}, timeout=600)
def fetch(files: dict[str, str]) -> list[str]:
    import urllib.request
    from pathlib import Path
    for name, link in files.items():
        Path(ROOT, name).parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(link, f"{ROOT}/{name}")
    models.commit()
    return [f"{n} {Path(ROOT, n).stat().st_size:,}" for n in files] + chain(MODEL)


if __name__ == "__main__":
    import httpx
    from huggingface_hub import HfApi, get_token
    bucket, links = f"{HfApi().whoami()['name']}/yaqin-runs", {}
    for name in ("blend/adapter_config.json", "blend/adapter_model.safetensors", "cal/adapter_config.json", "cal/adapter_model.safetensors", "cal/start.txt",
                 "ask/adapter_config.json", "ask/adapter_model.safetensors", "ask/start.txt"):
        r = httpx.head(f"https://huggingface.co/buckets/{bucket}/resolve/{name}", headers={"Authorization": f"Bearer {get_token()}"}, follow_redirects=False)
        assert r.status_code in (302, 307) and "huggingface.co/buckets" not in r.headers["location"], (name, r.status_code)
        links[name] = r.headers["location"]
    with app.run():
        print("\n".join(fetch.remote(links)))
