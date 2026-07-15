# Colibrì-style Hy3 — local inference engine (tokenizer bypassed)
<img width="650" height="93" alt="2026-07-15 09_25_57-1 211 120 072" src="https://github.com/user-attachments/assets/0a0dc641-af81-42cf-be0a-d538cb7496c6" />


A from-scratch C inference engine for **tencent/Hy3** (295B MoE, 21B active,
3.8B MTP) in the spirit of [Colibrì](https://github.com/JustVugg/colibri):
the engine **streams routed experts from disk** and keeps only the dense part
resident, so RAM stays small while the checkpoint lives on disk.

The engine itself speaks **token IDs only** — no BPE, no chat template. Token
encoding/decoding is done in Python (`hy3_tok.py`, a dependency-free byte-level
BPE loader) or by the official Hunyuan tokenizer if `transformers`/`tokenizers`
are installed. This bypasses Colibrì's hardcoded cl100k tokenizer, which cannot
represent Hy3's custom Hunyuan pre-tokenizer and 818 special tokens.

## Layout

```
colibri_hy3/
├── c/
│   ├── hy3.c        engine (pure C, OpenMP, streams BF16 safetensors)
│   ├── st.h json.h compat.h   (copied from colibri — safetensors/BF16 loader)
│   └── Makefile
├── hy3_tok.py     dependency-free Hunyuan/byte-level-BPE tokenizer
├── hy3_run.py     CLI wrapper (chat / run) — the "coli" half
├── hy3_server.py  OpenAI-compatible HTTP server (so Hermes can use Hy3)
├── download_hy3.py resumable downloader (BF16 shards + tokenizer)
├── make_tiny_hy3.py  generates a tiny synthetic model for smoke-testing
└── tiny_model/    (generated) tiny smoke-test model + tokenizer
```

## Engine architecture (Hy3 / DeepSeek-V3 style)

- GQA (64 q-heads / 8 kv-heads, head_dim 128) with **per-head qk_norm**
- **Sigmoid MoE router**: `sigmoid(x·W + expert_bias)`, top-8 of 192 experts,
  `route_norm` + `×2.826` scaling; **shared expert** always active
- **Layer 0 is dense** (`first_k_dense_replace=1`); MoE layers use int8
  experts cached per-layer in an LRU (dequantized on use)
- **MTP head** at `model.layers[n_layers]` — used as a 1-step speculative
  *verifier* (with `--mtp`/env `MTP=1` it logs `[mtp] confirmed <id>` when the
  MTP head agrees with the greedy pick)
- BF16 weights are converted to f32 on load by `st.h` (no pre-conversion needed)
- Weights are read directly from raw `.safetensors`; **no GGUF/GGML step**

## Build

Requires a C compiler with OpenMP. On the target Windows box use **MSYS2 /
MinGW-w64** (or any recent gcc/clang).

```bash
cd c
make              # -> hy3      (Linux/macOS)
make hy3.exe      # -> hy3.exe  (Windows / MinGW, static, -march=x86-64-v3)
```

Notes:
- The engine reads large files, so on 32-bit-`long` platforms keep
  `-D_FILE_OFFSET_BITS=64` (the Makefile adds it on Windows).
- `-march=x86-64-v3` is needed for the AVX2 path; drop to `native` if your CPU
  lacks it.
- A small warning about `#pragma comment` / `%lld` from `compat.h` on MinGW is
  cosmetic and safe to ignore.

## Prepare the model

```bash
# full BF16 checkpoint (~560 GB free disk), or use --max-shards N for a test
python download_hy3.py --out ./model
# optional smoke test with a synthetic model (no download needed):
python make_tiny_hy3.py
```

The engine needs, in one directory: `config.json` + `tokenizer.json` +
`model-*.safetensors` (+ `model.safetensors.index.json`).

## Run — CLI (`hy3_run.py`)

```bash
export HY3_MODEL=./model        # or pass --model
python hy3_run.py run "What is a carbamate?" --n 64 --cap 16 --bits 8
python hy3_run.py chat --n 128 --cap 16 --bits 8
```

Flags: `--n` tokens to generate, `--cap` routed-expert LRU cache size/layer,
`--bits` expert quantization (2..8), `--mtp` enable MTP verifier,
`--sys` system prompt.

## Run — OpenAI-compatible server (for Hermes)

`hy3_server.py` exposes `/v1/chat/completions`, `/v1/models`, `/healthz`
(stdlib `http.server`, **no pip install**). It encodes/decodes with the
official Hunyuan tokenizer server-side, so clients just send text.

```bash
python hy3_server.py --model ./model --n 256 --port 8000 --host 127.0.0.1
```

Then point any OpenAI client (including **Hermes**) at:

```
http://127.0.0.1:8000/v1
```

Hermes setup (custom provider → OpenAI-compatible base URL):
- Base URL: `http://127.0.0.1:8000/v1`
- Model name: `hy3` (the server reports it as the `architectures` field from
  `config.json`, e.g. `hyv3forcausallm`; you can also just send `"model":"hy3"`)
- Because Hermes runs on the **same machine** as the engine, no network
  exposure is needed — bind to `127.0.0.1`.

The server is greedy-only (temperature sampling is not implemented in the C
engine); for chat this is fine. `stream:true` returns Server-Sent-Events.

## Smoke test (no download)

```bash
python make_tiny_hy3.py
SNAP=./tiny_model N_NEW=6 ./c/hy3 16 8 <<< "1 2 3 4"
# expect deterministic ids like: 20 37 37 37 20 37  (then [DONE x tok/s])
```

The tiny model's tensor names and config keys exactly match tencent/Hy3, so a
passing smoke test exercises the real forward pass (dense layer + MoE with
shared expert + sigmoid router + expert_bias + scaling + MTP).

## Known limitations

- **Greedy only** — no temperature/top-p in the engine yet.
- **MTP is a verifier, not full speculative decoding** — it cross-checks the
  greedy pick rather than accelerating generation.
- **Tokenizer**: `hy3_tok.py` is a correct byte-level BPE but does not replicate
  Hy3's exact pre-tokenizer regex / 818 special-token handling. For faithful
  chat output on the real model, install `transformers`/`tokenizers` (the
  loader prefers them automatically when present).
- **RAM budget**: with int8 experts the resident set is ~9 GB (dense part +
  cached experts); the full ~560 GB BF16 checkpoint is streamed from disk, so
  disk throughput, not RAM, is the real constraint on generation speed.
