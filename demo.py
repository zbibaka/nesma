"""Live demo: speak a number and watch Sirocco, fihrIA and Nesma work on it.

    python demo.py        # then open http://localhost:8710   (Ctrl+C stops it and the GPUs)

Needs ffmpeg and a Modal login. The page runs on this laptop only. The voice goes to two temporary Modal GPUs and is not saved anywhere.
Two GPUs, not one: the two models need different versions of the same library (transformers). They shut down after
5 idle minutes and wake up by themselves on the next recording.
"""
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import second_model_modal
import sirocco_modal
from nesma import LENGTH, nesma, same_number
from number_fixer import fix

PORT, IDLE, MAX_BODY = 8710, 300, 2_000_000  # MAX_BODY: about 60 s of 16 kHz audio
HOSTS = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}
state = {"sirocco": "loading", "fihria": "loading"}
last = {"sirocco": 0.0, "fihria": 0.0}
models = {}


def to_phone(wav):
    """Phone-quality sound, the same command as the test recordings (cut_jedda.py): the results we have are for this."""
    return subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ar", "8000", "-c:a", "pcm_mulaw", "-f", "wav", "pipe:1"],
                          input=wav, capture_output=True, check=True, timeout=20).stdout


def hear(name, wav):
    if name not in models:
        raise RuntimeError("the models are still starting, try again in a minute")
    wav = to_phone(wav)
    item = {"set": "demo", "id": "demo", "audio_key": "demo", "digits": False, "wav": wav}
    t = time.time()
    try:
        r = models[name].run.remote([item])[0]
    except Exception as e:
        state[name] = f"error: {type(e).__name__}"
        raise
    state[name], last[name] = "ready", time.time()
    out = {"text": r["text"], "digits": fix(r["text"]), "total_s": round(time.time() - t, 1)}
    if name == "sirocco":
        out |= {"confidence": r["confidence"], "seconds": r["seconds"],
                "guesses": [{"text": c["text"], "digits": fix(c["text"]), "chosen": i == r["chosen"]} for i, c in enumerate(r["cands"])]}
    return out


def decide(kind, text, second):
    digits, action = nesma(text, kind, second)
    lo, hi = LENGTH[kind]
    alarm = kind == "card" and second is not None
    return {"digits": digits, "action": action, "lo": lo, "hi": hi, "count_ok": lo <= len(digits) <= hi,
            "same": same_number(digits, fix(second)) if alarm else None}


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
            if self.path == "/api/nesma":
                q = json.loads(body)
                if q.get("kind") not in LENGTH or not isinstance(q.get("sirocco"), str) or not isinstance(q.get("fihria"), str | None):
                    return self.send(400, {"error": "bad request"})
                return self.send(200, decide(q["kind"], q["sirocco"], q["fihria"]))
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
    assert decide("card", card, "06 " + card) == {"digits": card.replace(" ", ""), "action": "read back", "lo": 16, "hi": 16, "count_ok": True, "same": True}
    assert decide("card", card, "1234 5678 9012 3457")["same"] is False and decide("card", card, None)["same"] is None
    main()
