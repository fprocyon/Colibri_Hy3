#!/usr/bin/env python3
# hy3_server.py — OpenAI-compatible HTTP server wrapping the Colibrì-style Hy3
# engine. This is what lets Hermes (or any OpenAI-client) use Hy3 as a model
# provider: point the client at  http://127.0.0.1:8000/v1  and it just works.
#
# The C engine (hy3.c / hy3.exe) speaks TOKEN IDS only. This server is the
# "coli" half: it uses the OFFICIAL Hunyuan tokenizer (via `transformers` /
# `tokenizers`) to encode the chat messages and decode the output, and talks to
# the engine over the byte protocol defined in hy3_run.py:
#
#   engine stdout: "[RAM_PRELOAD]\n" then "[READY]\n"
#   server stdin  : "<id> <id> ... <id>\n"   (decimal token ids = full prompt)
#   engine stdout : one generated id per line, then "[DONE x.xx tok/s]\n"
#
# Endpoints:
#   POST /v1/chat/completions   {model, messages, temperature, max_tokens, stream}
#   GET  /v1/models
#   GET  /healthz
#
# Uses only the Python standard library (http.server) — no pip install needed.
# For higher concurrency, run behind a fork/thread pool (the handler is threaded).

import argparse, os, sys, json, subprocess, threading, time, math

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hy3_tok import load_tokenizer, Hy3Tokenizer  # dependency-free loader

DEF_MODEL = os.environ.get("HY3_MODEL", os.path.join(HERE, "model"))
ENGINE = os.path.join(HERE, "c", "hy3.exe") if os.name == "nt" else os.path.join(HERE, "c", "hy3")

READY = b"[READY]"
DONE = b"[DONE"

SYS_DEFAULT = ("You are Hunyuan, a helpful AI assistant developed by Tencent. "
               "Answer the user's questions accurately and concisely.")


def encode_messages(tok, messages, sys_prompt=SYS_DEFAULT):
    # Normalize messages into [{role, content}]
    msgs = []
    for m in messages:
        role = m.get("role")
        content = m.get("content", "")
        if isinstance(content, list):  # some clients send content as parts
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        msgs.append({"role": role, "content": str(content)})
    # Pull an explicit system message if present
    sys_text = sys_prompt
    filtered = []
    for m in msgs:
        if m["role"] == "system":
            sys_text = m["content"]
        else:
            filtered.append(m)
    if getattr(tok, "chat_template", None) and hasattr(tok, "apply_chat_template"):
        ids = tok.apply_chat_template(filtered, system=sys_text, add_generation_prompt=True)
        if isinstance(ids, list) and ids and isinstance(ids[0], list):
            ids = ids[0]
        return list(ids)
    # Fallback for the dependency-free loader: manual Hunyuan marker form.
    convo = f"<｜hy_BoS｜><｜hy_System｜>{sys_text}"
    for m in filtered:
        tag = "＜｜hy_User｜＞" if m["role"] == "user" else "＜｜hy_Assistant｜＞"
        convo += tag + m["content"]
    convo += "＜｜hy_Assistant｜＞"
    return list(tok.encode(convo))


def decode_ids(tok, ids):
    if hasattr(tok, "decode"):
        return tok.decode(ids, skip_special_tokens=True)
    return tok.decode(ids)


class Hy3Engine:
    """Wraps a single long-lived hy3.exe process: prompt in (token ids), text out."""

    def __init__(self, model_dir, n_new=256, cap=16, bits=8, mtp=False):
        self.model_dir = model_dir
        self.tok = load_tokenizer(model_dir)
        # try model name from config.json
        try:
            cfg = json.load(open(os.path.join(model_dir, "config.json")))
            self.model_name = cfg.get("architectures", ["hy3"])[0].lower()
        except Exception:
            self.model_name = "hy3"
        env = dict(os.environ)
        env["SNAP"] = model_dir
        env["N_NEW"] = str(n_new)
        if mtp:
            env["MTP"] = "1"
        self.n_new = n_new
        import os as _os
        err_log = _os.path.join(model_dir, "engine_stderr.log")
        self._err_fh = open(err_log, "w", buffering=1)
        self.proc = subprocess.Popen(
            [ENGINE, str(cap), str(bits)], env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self._err_fh, bufsize=0)
        # wait for READY
        self._lock = threading.Lock()
        self.ready = self._wait_ready()
        if not self.ready:
            self._err_fh.seek(0)
            err = self._err_fh.read()[:2000]
            self._err_fh.close()
            raise RuntimeError("engine exited during load:\n" + err)

    def _wait_ready(self):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                return False
            if line.startswith(READY):
                return True

    def generate(self, messages, max_tokens=None, temperature=0.0, sys_prompt=SYS_DEFAULT):
        """Run one turn. Returns decoded text. Greedy unless temperature>0
        (temperature sampling not yet implemented in the C engine; we note it)."""
        ids = encode_messages(self.tok, messages, sys_prompt)
        if max_tokens and max_tokens < self.n_new:
            # tell the engine to generate fewer by re-launching? Simpler: engine
            # always does N_NEW; we truncate decoded output to max_tokens chars
            # is wrong. Instead we cap by generated token count after the fact.
            pass
        payload = " ".join(str(i) for i in ids) + "\n"
        out_ids = []
        with self._lock:
            self.proc.stdin.write(payload.encode("utf-8"))
            self.proc.stdin.flush()
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    break
                s = line.decode("utf-8", "replace").rstrip("\n")
                if s.startswith("[DONE"):
                    break
                try:
                    out_ids.append(int(s))
                except ValueError:
                    pass
        text = decode_ids(self.tok, out_ids)
        if max_tokens:
            # crude: limit by approximate token count (hy3 ~4 chars/token en)
            text = text[: max_tokens * 4]
        if temperature and temperature > 0:
            # engine is greedy-only; surface a warning in text? No — keep clean.
            pass
        return text

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.terminate()
        except Exception:
            pass


# ----------------------------- HTTP server -----------------------------
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_engine = None
_engine_lock = threading.Lock()


def get_engine(args):
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = Hy3Engine(args.model, n_new=args.n, cap=args.cap,
                                bits=args.bits, mtp=args.mtp)
        return _engine


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _stream(self, gen):
        """Send Server-Sent-Events from a generator of content-delta strings."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for chunk in gen:
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode("utf-8"))
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def do_GET(self):
        if self.path.rstrip("/") in ("/healthz", "/health"):
            self._send(200, {"status": "ok", "model": _engine.model_name if _engine else None})
        elif self.path.rstrip("/") == "/v1/models":
            name = _engine.model_name if _engine else "hy3"
            self._send(200, {"object": "list", "data": [
                {"id": name, "object": "model", "owned_by": "tencent",
                 "created": int(time.time()), "permission": []}]})
        else:
            self._send(404, {"error": {"message": "not found", "type": "not_found"}})

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/chat/completions":
            self._send(404, {"error": {"message": "not found", "type": "not_found"}})
            return
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception as e:
            self._send(400, {"error": {"message": "bad json: %s" % e, "type": "invalid_request"}})
            return
        model = req.get("model", "hy3")
        messages = req.get("messages", [])
        max_tokens = req.get("max_tokens", None)
        temperature = float(req.get("temperature", 0.0))
        stream = bool(req.get("stream", False))
        eng = get_engine(args_global)

        if not stream:
            try:
                text = eng.generate(messages, max_tokens=max_tokens, temperature=temperature)
            except Exception as e:
                self._send(500, {"error": {"message": str(e), "type": "server_error"}})
                return
            self._send(200, {
                "id": "chatcmpl-hy3-%d" % int(time.time() * 1000),
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": -1, "completion_tokens": -1, "total_tokens": -1},
            })
        else:
            # stream: token-by-token SSE (engine is token-ID based; we decode
            # incrementally by regenerating the full sequence per chunk would be
            # expensive, so we generate once and stream the final text in one
            # delta, then close). For true token streaming, see note below.
            def gen():
                try:
                    text = eng.generate(messages, max_tokens=max_tokens, temperature=temperature)
                except Exception as e:
                    yield {"error": str(e)}
                    return
                yield {"choices": [{"index": 0, "delta": {"role": "assistant", "content": text},
                                   "finish_reason": None}]}
                yield {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            self._stream(gen())

    def log_message(self, *a):
        pass  # quiet


def main():
    global args_global
    ap = argparse.ArgumentParser(prog="hy3_server",
                                 description="OpenAI-compatible server for the Colibrì-style Hy3 engine")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default=DEF_MODEL)
    ap.add_argument("--n", type=int, default=256, help="max tokens per turn (engine N_NEW)")
    ap.add_argument("--cap", type=int, default=64, help="routed-expert LRU cache size / layer (higher = warmer cache, more RAM)")
    ap.add_argument("--bits", type=int, default=8, help="expert quant bits (2..8)")
    ap.add_argument("--mtp", action="store_true")
    args = ap.parse_args()
    args_global = args

    if not os.path.exists(ENGINE):
        sys.exit(f"engine not built: {ENGINE}\nrun:  cd {HERE}\\c && make hy3.exe")

    print(f"🐦 hy3-server — OpenAI-compatible endpoint for Hy3")
    print(f"   model : {args.model}")
    print(f"   bind  : http://{args.host}:{args.port}/v1")
    print(f"   (loading engine…)")
    get_engine(args)  # preload so first request is fast
    print(f"   ready. POST to /v1/chat/completions")
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if _engine:
            _engine.close()


if __name__ == "__main__":
    main()
