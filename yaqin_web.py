"""Yaqin on the internet: the pages are on GitHub Pages, this is what they call. It shows the same pages itself, for when GitHub is down. One small web server and one GPU that sleeps when nobody talks.

    python -X utf8 build/yaqin_web.py                # self-check, no GPU
    python -X utf8 -m modal deploy build/yaqin_web.py   # puts it online at https://zbibaka--yaqin-web.modal.run
    python -X utf8 -m modal app stop yaqin           # takes it offline

It is the same program as on the computer (yaqin_call.py, yaqin_number.py). Differences: both models share one GPU, only the website may call it,
what a player read is never saved, and it stops by itself when the free hours are used: HOURS a day, MONTH a month (Modal gives $30 a month).
"""
import contextlib
import datetime
import json
import threading
import time
from pathlib import Path

import modal

from sirocco_modal import REPO, REV
from yaqin_train import QWEN, ROOT, models

SITE, OWN, PORT, IDLE = "https://zbibaka.github.io", "https://zbibaka--yaqin-web.modal.run", 8713, 300
HOURS, MONTH = 3, 28  # an hour costs about $0.83 on the GPU, and the small web server up to $7 a month
HERE, KEEP = Path(__file__).parent, Path("/keep")
CODE = ("darija_numbers", "number_fixer", "nesma", "listen_again", "sirocco_modal", "yaqin_model", "yaqin_listen", "yaqin_train", "yaqin_brain", "yaqin_voice", "yaqin_number", "yaqin_call")

app = modal.App("yaqin")
kept = modal.Volume.from_name("yaqin-web", create_if_missing=True)
base = modal.Image.debian_slim(python_version="3.12").apt_install("ffmpeg")
gpu = (base.uv_pip_install("torch", "transformers==5.14.1", "peft==0.22.0", "accelerate", "flash-linear-attention", "librosa", "soundfile", "julius", "numpy", "huggingface_hub")
       .run_commands(f"hf download {REPO} --revision {REV} --exclude 'assets/*'", f"hf download {QWEN[0]} --revision {QWEN[1]}").add_local_python_source(*CODE))
cpu = base.add_local_python_source(*CODE).add_local_dir(HERE / "out" / "yaqin" / "clips", "/root/out/yaqin/clips")
for page in ("index.html", "yaqin_call.html", "yaqin_number.html", "yaqin.css", "yaqin.js", "yaqin_data.json"):
    cpu = cpu.add_local_file(HERE / page, f"/root/{page}")


@app.cls(image=gpu, gpu="L4", volumes={ROOT: models}, timeout=300, startup_timeout=900, scaledown_window=IDLE, max_containers=1)
@modal.concurrent(max_inputs=16)
class Both:
    @modal.enter()
    def load(self):
        from sirocco_modal import Sirocco
        from yaqin_brain import Brain
        self.part, self.lock = {"ears": Sirocco(), "mind": Brain()}, {"ears": threading.Lock(), "mind": threading.Lock()}
        self.loading, self.ready = threading.Lock(), set()

    @modal.method()
    def do(self, name: str, method: str, args: list):
        with self.lock[name], contextlib.nullcontext() if name in self.ready else self.loading:  # each model does one thing at a time, and they load one after the other
            got = getattr(self.part[name], method).local(*args)
            self.ready.add(name)
            return got


class OutOfFreeHours(Exception):
    pass


class Meter:
    """Counts how long the GPU is awake. After each use it stays awake up to IDLE seconds more."""
    def __init__(self, file: Path, clock=time.time):
        self.file, self.clock, self.lock, self.last = file, clock, threading.Lock(), 0.0
        self.used = json.loads(file.read_text()) if file.exists() else {}

    def tick(self):
        with self.lock:
            now = self.clock()
            day = datetime.datetime.fromtimestamp(now, datetime.UTC).strftime("%Y-%m-%d")
            if self.used.get(day, 0) >= HOURS * 3600 or sum(s for d, s in self.used.items() if d[:7] == day[:7]) >= MONTH * 3600:
                raise OutOfFreeHours
            self.used[day] = self.used.get(day, 0) + min(now - self.last, IDLE)
            self.last = now
            self.file.write_text(json.dumps(self.used))


class Far:
    """Looks like the models of yaqin_call.py: models["ears"].run.remote(...)."""
    def __init__(self, name: str, meter: Meter, both):
        self.name, self.meter, self.both = name, meter, both

    def __getattr__(self, method):
        def remote(*args):
            self.meter.tick()
            return self.both.do.remote(self.name, method, list(args))
        return type("Method", (), {"remote": staticmethod(remote)})


@app.function(image=cpu, volumes={KEEP.as_posix(): kept}, max_containers=1, scaledown_window=IDLE, timeout=600)
@modal.concurrent(max_inputs=100)
@modal.web_server(PORT, startup_timeout=60)
def web():
    import yaqin_call as c
    import yaqin_number as n
    c.SITE, c.OWN, c.IDLE, c.LOG = SITE, OWN, IDLE, KEEP / "calls.jsonl"
    n.LOG, n.PUBLIC = KEEP / "rounds.jsonl", True
    meter, both = Meter(KEEP / "hours.json"), Both()
    c.models.update({name: Far(name, meter, both) for name in ("ears", "mind")})
    threading.Thread(target=c.ThreadingHTTPServer(("0.0.0.0", PORT), c.Page).serve_forever, daemon=True).start()


def check():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        now = [1_800_000_000.0]
        m = Meter(Path(tmp) / "hours.json", lambda: now[0])
        for _ in range(HOURS * 12):  # one use every 5 minutes
            m.tick()
            now[0] += 300
        again = Meter(m.file, lambda: now[0])  # a new server remembers
        try:
            again.tick()
            raise SystemExit("the daily limit didn't stop it")
        except OutOfFreeHours:
            pass
        now[0] += 86400
        again.tick()  # tomorrow it works
        again.used = {datetime.datetime.fromtimestamp(now[0], datetime.UTC).strftime("%Y-%m-") + "99": MONTH * 3600}
        try:
            again.tick()
            raise SystemExit("the monthly limit didn't stop it")
        except OutOfFreeHours:
            pass
    missing = [k for k in __import__("yaqin_voice").LINES if not (HERE / "out" / "yaqin" / "clips" / f"{k}.mp3").exists()]
    assert not missing, missing
    print("ok")


if __name__ == "__main__":
    check()
