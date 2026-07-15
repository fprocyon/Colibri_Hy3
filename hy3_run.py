#!/usr/bin/env python3
# hy3_run.py — Colibrì-style CLI for tencent/Hy3, without reimplementing the
# Hunyuan tokenizer in C.
#
# The C engine (hy3.c / hy3.exe) speaks TOKEN IDS only. This script is the
# "coli" half: it uses the OFFICIAL Hunyuan tokenizer (via `tokenizers` /
# `transformers`) to encode prompts and decode output, builds the chat
# template, and talks to the engine over a simple byte protocol:
#
#   child  -> stdout: "[RAM_PRELOAD]\n"  then  "[READY]\n"
#   parent -> stdin :  "<id> <id> ... <id>\n"   (decimal token ids = full prompt)
#   child  -> stdout:  one generated id per line, then "[DONE x.xx tok/s]\n"
#
# Usage:
#   python hy3_run.py chat   [--model DIR] [--n 64] [--cap 16] [--bits 8] [--mtp]
#   python hy3_run.py run "your prompt"  [same opts]
#   SNAP / N_NEW / MTP env vars are also honoured by the engine.
#
import argparse, os, subprocess, sys, tempfile, threading, time, json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hy3_tok import load_tokenizer  # dependency-free Hunyuan/byte-level BPE loader

DEF_MODEL = os.environ.get("HY3_MODEL", os.path.join(HERE, "model"))
ENGINE = os.path.join(HERE, "c", "hy3.exe") if os.name == "nt" else os.path.join(HERE, "c", "hy3")

READY = b"[READY]"
DONE  = b"[DONE"

# ---- Hunyuan chat template (Hy3 / Hunyuan) -------------------------------
# Hy3 uses special markers:  <｜hy_BoS｜>  <｜hy_User｜>  <｜hy_Assistant｜＞
# If the tokenizer object exposes apply_chat_template (transformers/tokenizers
# installed) we use it; otherwise we fall back to the manual marker form below.
SYS_DEFAULT = ("You are Hunyuan, a helpful AI assistant developed by Tencent. "
               "Answer the user's questions accurately and concisely.")


def encode_prompt(tok, system, user):
    # Use the model's chat template ONLY if one is actually configured.
    if getattr(tok, "chat_template", None) and hasattr(tok, "apply_chat_template"):
        ids = tok.apply_chat_template(
            [{"role": "system", "content": system},
             {"role": "user",   "content": user}],
            add_generation_prompt=True)
        if isinstance(ids, list) and ids and isinstance(ids[0], list):
            ids = ids[0]
        return list(ids)
    # Fallback: manual Hunyuan marker form (real Hy3 tokenizer has no chat_template).
    markup = (f"<｜hy_BoS｜><｜hy_System｜>{system}<｜hy_User｜>{user}<｜hy_Assistant｜>")
    return list(tok.encode(markup))


def decode_ids(tok, ids):
    if hasattr(tok, "decode"):
        return tok.decode(ids, skip_special_tokens=True)
    return tok.decode(ids)


def stream_turn(p, ready_marker, on_byte):
    """Read child stdout until the first READY line (launch) or DONE (turn done)."""
    while True:
        line = p.stdout.readline()
        if not line:
            return None
        if on_byte:
            on_byte(line)
        if line.startswith(ready_marker):
            return True
        if line.startswith(DONE):
            return "done"


def main():
    ap = argparse.ArgumentParser(prog="hy3_run", description="Colibrì-style Hy3 runner (tokenizer bypassed via official Hunyuan tokenizer)")
    ap.add_argument("cmd", choices=["chat", "run"])
    ap.add_argument("prompt", nargs="?", default=None, help="prompt for 'run' mode")
    ap.add_argument("--model", default=DEF_MODEL)
    ap.add_argument("--n", type=int, default=64, help="tokens to generate")
    ap.add_argument("--cap", type=str, default="64",
                    help="routed-expert LRU cache size / MoE layer. Int (e.g. 64) or 'all' "
                         "to keep ALL experts resident (needs ~290 GB RAM at 8-bit). Default 64.")
    ap.add_argument("--bits", type=int, default=8, help="expert quantization bits (2..8)")
    ap.add_argument("--mtp", action="store_true", help="enable MTP head (logged, not yet speculative)")
    ap.add_argument("--sys", default=SYS_DEFAULT)
    args = ap.parse_args()

    if not os.path.exists(ENGINE):
        sys.exit(f"engine not built: {ENGINE}\nrun:  cd {HERE}\\c && make hy3   (or make hy3.exe)")

    tok = load_tokenizer(args.model)

    # Resolve --cap ("all" => cache every expert of every MoE layer)
    try:
        cfg = json.load(open(os.path.join(args.model, "config.json")))
        n_experts = int(cfg.get("num_experts", 192))
    except Exception:
        n_experts = 192
    if str(args.cap).strip().lower() == "all":
        cap = n_experts
    else:
        cap = int(args.cap)
    if cap > n_experts:
        cap = n_experts

    env = dict(os.environ)
    env["SNAP"] = args.model
    env["N_NEW"] = str(args.n)
    if args.mtp:
        env["MTP"] = "1"

    p = subprocess.Popen([ENGINE, str(cap), str(args.bits)], env=env,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, bufsize=0)

    # Wait for READY; drain stderr into a spinner-less log.
    ready = stream_turn(p, READY, None)
    if ready is None:
        sys.exit("engine exited during load:\n" + p.stderr.read().decode("utf-8", "replace")[:2000])
    # Snapshot engine status lines from stderr (non-blocking).
    def _drain():
        try:
            data = p.stderr.read()
            if data:
                sys.stderr.write(data.decode("utf-8", "replace"))
        except Exception:
            pass
    threading.Thread(target=_drain, daemon=True).start()

    def generate(user_text):
        ids = encode_prompt(tok, args.sys, user_text)
        payload = " ".join(str(i) for i in ids) + "\n"
        p.stdin.write(payload.encode("utf-8")); p.stdin.flush()
        # read generated ids until [DONE
        out_ids = []
        while True:
            line = p.stdout.readline()
            if not line:
                break
            line = line.decode("utf-8", "replace").rstrip("\n")
            if line.startswith("[DONE"):
                break
            try:
                out_ids.append(int(line))
            except ValueError:
                pass
        return out_ids

    if args.cmd == "run":
        ids = generate(args.prompt or "")
        text = decode_ids(tok, ids)
        sys.stdout.write(text + "\n")
        return

    # chat loop
    print("🐦 hy3 — Colibrì-style Hy3 runner  (type 'exit' to quit)\n")
    history = []
    while True:
        try:
            user = input("you › ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user.lower() in ("exit", "quit"):
            break
        ids = generate(user)
        history += ids
        text = decode_ids(tok, ids)
        # strip any embedded assistant marker visually
        sys.stdout.write("hy3 › " + text + "\n")


if __name__ == "__main__":
    main()
