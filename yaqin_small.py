"""Yaqin's model made small (4 or 8 bits) and tried on a machine without a GPU: seconds for each sentence, and answers still right?

    python -X utf8 build/yaqin_small.py blend     # starts one Hugging Face job; its log ends with the results
Inside the job: python yaqin_small.py merge NAME, then: python yaqin_small.py ask FILE NAME
"""
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import yaqin_train as y

RUN = r"""set -e
apt-get update -qq && apt-get install -y -qq git cmake build-essential > /dev/null
uv pip install --system -q torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --system -q modal transformers==5.27.1 peft==0.22.0 accelerate sentencepiece numpy protobuf
cp -r /code /tmp/code && cd /tmp/code && gunzip *.gz
git clone -q --depth 1 https://github.com/ggml-org/llama.cpp /tmp/l && uv pip install --system -q /tmp/l/gguf-py
cmake -S /tmp/l -B /tmp/l/b -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF > /dev/null && cmake --build /tmp/l/b -j 8 --target llama-server llama-quantize > /tmp/build.log 2>&1 || (tail -20 /tmp/build.log; exit 1)
YAQIN_ROOT=/outputs python -X utf8 yaqin_small.py merge NAME
python /tmp/l/convert_hf_to_gguf.py /tmp/merged --outtype f16 --outfile /tmp/f16.gguf 2>&1 | tail -3
mkdir -p /outputs/NAME_small
for q in Q4_K_M Q8_0; do
  /tmp/l/b/bin/llama-quantize /tmp/f16.gguf /tmp/$q.gguf $q > /dev/null 2>&1; ls -la /tmp/$q.gguf
  for t in 2 8; do
    /tmp/l/b/bin/llama-server -m /tmp/$q.gguf -c 4096 -np 1 -t $t --port 8080 > /tmp/server.log 2>&1 & S=$!
    python -X utf8 yaqin_small.py ask $q-$t-threads || (tail -20 /tmp/server.log; exit 1)
    kill $S; wait $S || true
  done
  cp /tmp/$q.gguf /outputs/NAME_small/
done
"""


def merge(name: str):
    model, tok = y.load(name)
    model.save_pretrained("/tmp/merged")
    tok.save_pretrained("/tmp/merged")
    rows = [r for t in y.TESTS[1:] for r in y.read(f"{t}.jsonl")]
    texts = [tok.apply_chat_template(r["messages"][:-1], tokenize=False, add_generation_prompt=True) for r in rows]
    Path("/tmp/asks.json").write_text(json.dumps([{"text": t, "letter": r["kind"] != "number", "row": r} for t, r in zip(texts, rows)]), encoding="utf-8")


def ask(label: str):
    def post(path, data=None):
        q = urllib.request.Request(f"http://127.0.0.1:8080{path}", json.dumps(data).encode() if data else None, {"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(q, timeout=120).read())
    for _ in range(120):
        try:
            post("/health")
            break
        except OSError:
            time.sleep(1)
    asks = json.loads(Path("/tmp/asks.json").read_text(encoding="utf-8"))
    if "-2-" in label:  # speed only
        asks = [a for a in asks if a["letter"]][:20] + [a for a in asks if not a["letter"]][:20]
    ok, took = {True: [], False: []}, {True: [], False: []}
    for a in asks:
        m = a["row"]["messages"]
        names = re.findall(r"^([A-O]): ", m[0]["content"] + "\n" + m[1]["content"], re.M)
        more = {"n_predict": 1, "grammar": f"root ::= [{''.join(names)}]"} if a["letter"] else {"n_predict": 40}
        t0 = time.time()
        got = post("/completion", {"prompt": a["text"], "temperature": 0, "cache_prompt": True, **more})["content"].strip()
        took[a["letter"]].append(time.time() - t0)
        r = {**a["row"], "answer": got, "truth": m[2]["content"], "said": m[1]["content"]}
        ok[a["letter"]].append(y.right(r))
    for letter, what in ((True, "call"), (False, "number")):
        t = sorted(took[letter])
        print(f"RESULT {label} {what}: right {sum(ok[letter])}/{len(ok[letter])}, middle {t[len(t) // 2]:.2f} s, slowest {t[-1]:.2f} s", flush=True)


def start(name: str):
    import shutil
    import tempfile
    import gzip
    from huggingface_hub import HfApi, Volume
    api = HfApi()
    bucket = f"{api.whoami()['name']}/yaqin-runs"
    with tempfile.TemporaryDirectory() as tmp:
        for f in ("yaqin_small.py", "yaqin_train.py", "yaqin_model.py", "darija_numbers.py", "number_fixer.py"):
            shutil.copy(y.HERE / f, tmp)
        for f in y.TESTS[1:]:
            (Path(tmp) / f"{f}.jsonl.gz").write_bytes(gzip.compress((y.OUT / f"{f}.jsonl").read_bytes()))
        api.sync_bucket(tmp, f"hf://buckets/{bucket}/code-small", delete=True)
    job = api.run_job(image="ghcr.io/astral-sh/uv:python3.12-bookworm", command=["bash", "-lc", RUN.replace("NAME", name)], flavor="cpu-upgrade", timeout="90m", name=f"yaqin-small-{name}", volumes=[
        Volume(type="bucket", source=bucket, mount_path="/outputs"), Volume(type="bucket", source=bucket, mount_path="/code", path="code-small", read_only=True)])
    (y.OUT / "job_small.txt").write_text(job.id)
    print(job.id, job.url)


if __name__ == "__main__":
    {"merge": merge, "ask": ask}[sys.argv[1]](sys.argv[2]) if len(sys.argv) > 2 else start(sys.argv[1])
