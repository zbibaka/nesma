"""Live demo: speak a number and watch Sirocco, fihrIA and Nesma work on it.

    python demo.py        # then open http://localhost:8710   (Ctrl+C stops it and the GPUs)

Needs ffmpeg and a Modal login. The page runs on this laptop only. The voice goes to two temporary Modal GPUs. It is kept only when
"Save" is pressed, in out/demo/ on this laptop: new recordings with a known number, a fresh test for the card alarm
(its rule was on GitHub before the first one). Once used to tune the alarm, they no longer count as a fresh test.
Two GPUs, not one: the two models need different versions of the same library (transformers). They shut down after
5 idle minutes and wake up by themselves on the next recording.
"""
import hashlib
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import second_model_modal
import sirocco_modal
from nesma import LENGTH, MIN_CONF, doubtful, nesma, same_number
from number_fixer import fix

PORT, IDLE, MAX_BODY = 8710, 300, 2_000_000  # MAX_BODY: about 60 s of 16 kHz audio
HOSTS = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}
state = {"sirocco": "loading", "fihria": "loading"}
last = {"sirocco": 0.0, "fihria": 0.0}
models = {}
SAVED = Path(__file__).parent / "out" / "demo"
RULE_SINCE = "2026-12-22T22:05"  # update when the card rule changes: older recordings helped make it, so they are not a test
recent = {}  # (recording, model) -> full model output, so Save stores exactly what was shown
save_lock = threading.Lock()


def to_phone(wav):
    """Phone-quality sound, the same command as the test recordings (cut_jedda.py): the results we have are for this."""
    return subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ar", "8000", "-c:a", "pcm_mulaw", "-f", "wav", "pipe:1"],
                          input=wav, capture_output=True, check=True, timeout=20).stdout


def hear(name, wav):
    if name not in models:
        raise RuntimeError("the models are still starting, try again in a minute")
    key = (hashlib.sha256(wav).hexdigest()[:16], name)
    wav = to_phone(wav)
    item = {"set": "demo", "id": "demo", "audio_key": "demo", "digits": False, "wav": wav}
    t = time.time()
    try:
        r = models[name].run.remote([item])[0]
    except Exception as e:
        state[name] = f"error: {type(e).__name__}"
        raise
    state[name], last[name] = "ready", time.time()
    recent[key] = r
    for old in list(recent)[:-20]:
        recent.pop(old, None)
    out = {"text": r["text"], "digits": fix(r["text"]), "total_s": round(time.time() - t, 1)}
    if name == "sirocco":
        out |= {"confidence": r["confidence"], "seconds": r["seconds"],
                "guesses": [{"text": c["text"], "digits": fix(c["text"]), "chosen": i == r["chosen"]} for i, c in enumerate(r["cands"])]}
    return out


def decide(kind, text, second, confidence=None):
    digits, action = nesma(text, kind, second, confidence)
    lo, hi = LENGTH[kind]
    alarm = kind == "card" and second is not None
    return {"digits": digits, "action": action, "lo": lo, "hi": hi, "count_ok": lo <= len(digits) <= hi,
            "same": same_number(digits, fix(second)) if alarm else None, "doubtful": doubtful(digits, fix(second)) if alarm else [], "min_conf": MIN_CONF,
            "sure": confidence >= MIN_CONF if kind == "card" and confidence is not None else None}


def saved_rows():
    path = SAVED / "saved.jsonl"
    return [json.loads(l) for l in path.open(encoding="utf-8")] if path.exists() else []


def save(kind, digits, wav):
    """Keep one recording. `digits` is the number that was on the page, never what a model heard."""
    sha = hashlib.sha256(wav).hexdigest()[:16]
    if (sha, "sirocco") not in recent:
        raise ValueError("this recording was not analysed, record it again")
    row = {"id": f"demo_{sha}", "origin": "demo", "kind": kind, "digits": digits, "audio": f"demo/phone/{sha}.wav",
           "audio_clean": f"demo/clean/{sha}.wav", "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "sirocco": recent[sha, "sirocco"], "fihria": recent.get((sha, "fihria"))}
    with save_lock:
        if all(r["id"] != row["id"] for r in saved_rows()):
            for folder, data in (("clean", wav), ("phone", to_phone(wav))):
                (SAVED / folder).mkdir(parents=True, exist_ok=True)
                (SAVED / folder / f"{sha}.wav").write_bytes(data)
            with (SAVED / "saved.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return score()


def score():
    """How Nesma with both card checks does on the recordings saved since the rule was fixed."""
    rows = [r for r in saved_rows() if r["saved_at"] >= RULE_SINCE]
    cards = [(r["digits"], decide("card", r["sirocco"]["text"], r["fihria"]["text"], r["sirocco"]["confidence"])) for r in rows
             if r["kind"] == "card" and r["fihria"] and len(r["digits"]) == 16]  # a card misread aloud can have 17 digits
    count = lambda action, right=None: sum(d["action"] == action and right in (None, d["digits"] == t) for t, d in cards)
    return {"saved": len(rows), "cards": len(cards), "wrong": sum(d["digits"] != t for t, d in cards), "repeat": count("ask again"),
            "needless": count("ask again", True), "check": count("check"), "missed": count("read back", False)}


def silence():
    import io, wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000), w.writeframes(bytes(32000))
    return buf.getvalue()


def warm(name):
    try:
        hear(name, silence())
    except Exception as e:  # noqa: BLE001 - shown on the page; the next recording tries again
        print(f"{name} did not start: {type(e).__name__}: {e}")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json; charset=utf-8"):
        body = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def allowed(self):  # other websites open in the browser must not be able to use the GPUs
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in HOSTS and (origin is None or origin in {f"http://{h}" for h in HOSTS})

    def do_GET(self):
        if not self.allowed():
            return self.send(403, {"error": "local use only"})
        if self.path == "/":
            return self.send(200, Path(__file__).with_name("demo.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/status":
            return self.send(200, {n: "asleep" if s == "ready" and time.time() - last[n] > IDLE else s for n, s in state.items()})
        if self.path == "/api/saved":
            return self.send(200, score())
        self.send(404, {"error": "not found"})

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        if not self.allowed() or not 0 < size <= MAX_BODY:
            self.close_connection = True
            return self.send(403 if size <= MAX_BODY else 413, {"error": "refused"})
        body = self.rfile.read(size)
        try:
            if self.path in ("/api/sirocco", "/api/fihria"):
                if body[:4] != b"RIFF":
                    return self.send(400, {"error": "not a WAV file"})
                return self.send(200, hear(self.path.rsplit("/", 1)[1], body))
            url = urlsplit(self.path)
            if url.path == "/api/save":
                q = {k: v[0] for k, v in parse_qs(url.query).items()}
                lo, hi = LENGTH.get(q.get("kind"), (1, 0))
                digits = q.get("digits", "")
                if body[:4] != b"RIFF" or not (digits.isascii() and digits.isdigit() and lo <= len(digits) <= hi):
                    return self.send(400, {"error": "bad request"})
                return self.send(200, save(q["kind"], digits, body))
            if self.path == "/api/nesma":
                q = json.loads(body)
                if q.get("kind") not in LENGTH or not isinstance(q.get("sirocco"), str) or not isinstance(q.get("fihria"), str | None) \
                        or not isinstance(q.get("confidence"), int | float | None):
                    return self.send(400, {"error": "bad request"})
                return self.send(200, decide(q["kind"], q["sirocco"], q["fihria"], q.get("confidence")))
            self.send(404, {"error": "not found"})
        except Exception as e:  # noqa: BLE001 - the page shows it
            print(f"{self.path}: {type(e).__name__}: {e}")
            self.send(500, {"error": f"{type(e).__name__}: {str(e)[:200]}"})


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", line_buffering=True)
    ThreadingHTTPServer.allow_reuse_address = False  # else Windows lets a second copy start, with two more GPUs
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        sys.exit(f"The demo is already running: open http://localhost:{PORT}")
    print("Starting the two models on Modal...")
    with sirocco_modal.app.run(), second_model_modal.app.run():
        models["sirocco"] = sirocco_modal.Sirocco.with_options(scaledown_window=IDLE, max_containers=1)()
        models["fihria"] = second_model_modal.Fihria.with_options(scaledown_window=IDLE, max_containers=1)()
        for name in models:
            threading.Thread(target=warm, args=(name,), daemon=True).start()
        print(f"Open http://localhost:{PORT}   (Ctrl+C to stop)")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Stopping the models...")


if __name__ == "__main__":
    card = "1234 5678 9012 3456"
    d = decide("card", card, "06 " + card, 0.5)
    assert d["same"] and d["count_ok"] and d["sure"] is False and d["action"] == "ask again"
    d = decide("card", card, "1234 5678 9012 3457")
    assert d["same"] is False and d["action"] == "check" and d["doubtful"] == [3] and decide("card", card, None)["same"] is None
    main()
