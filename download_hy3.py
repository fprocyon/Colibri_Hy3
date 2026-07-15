#!/usr/bin/env python3
# download_hy3.py — resumable downloader for tencent/Hy3 (BF16 safetensors + tokenizer).
#
# On the other Windows machine you only need:
#   - this script (or just `pip install huggingface_hub` and use snapshot_download)
#   - ~560 GB free disk for the full BF16 checkpoint (or use --shards to pull a
#     subset for a smoke test)
#
# Colibrì's engine reads raw .safetensors directly (st.h), so NO conversion is
# needed: just put config.json + tokenizer.json + model-*.safetensors in one dir
# and point HY3_MODEL / SNAP at it.
#
# Usage:
#   python download_hy3.py --out ./model [--repo tencent/Hy3] [--max-shards N]
import argparse, os, sys, json, math

def main():
    ap = argparse.ArgumentParser(prog="download_hy3")
    ap.add_argument("--out", default="./model")
    ap.add_argument("--repo", default="tencent/Hy3")
    ap.add_argument("--max-shards", type=int, default=0,
                    help="0 = all. Set e.g. 3 to pull only the first few shards (smoke test).")
    ap.add_argument("--hf-token", default=None, help="optional HF token for gated repos")
    args = ap.parse_args()

    try:
        from huggingface_hub import HfApi, hf_hub_url
    except ImportError:
        sys.exit("install:  pip install huggingface_hub")

    os.makedirs(args.out, exist_ok=True)
    api = HfApi(token=args.hf_token)

    # 1) config.json + tokenizer files (small, always needed)
    meta_files = ["config.json", "tokenizer.json", "tokenizer_config.json",
                  "generation_config.json", "special_tokens_map.json", "README.md"]
    print("== metadata / tokenizer ==")
    for f in meta_files:
        try:
            url = hf_hub_url(args.repo, f)
            _dl(api, args.repo, f, os.path.join(args.out, f), args.hf_token)
        except Exception as e:
            if f in ("config.json", "tokenizer.json"):
                sys.exit(f"required file missing: {f} ({e})")
            # others optional
            print(f"  (skip {f}: {e})")

    # 2) safetensors shards (read index for the list)
    print("== safetensors shards ==")
    idx_path = os.path.join(args.out, "model.safetensors.index.json")
    _dl(api, args.repo, "model.safetensors.index.json", idx_path, args.hf_token)
    with open(idx_path) as fh:
        idx = json.load(fh)
    shards = sorted({v for v in idx["weight_map"].values()})
    if args.max_shards:
        shards = shards[:args.max_shards]
    total_gb = 0.0
    for sh in shards:
        sz = _dl(api, args.repo, sh, os.path.join(args.out, sh), args.hf_token)
        total_gb += sz / 1e9
    print(f"\nDone. {len(shards)} shards, {total_gb:.1f} GB on disk in {args.out}")
    print("Point the runner at it:  set HY3_MODEL=" + os.path.abspath(args.out))


def _dl(api, repo, fname, dest, token):
    """Download one file if missing/short; return size in bytes."""
    import os
    if os.path.exists(dest):
        info = api.model_info(repo, files_metadata=True)
        want = None
        for f in info.siblings:
            if f.rfilename == fname:
                want = f.size
                break
        got = os.path.getsize(dest)
        if want and got == want:
            print(f"  [skip] {fname} ({got/1e9:.2f} GB)")
            return got
    print(f"  [get ] {fname} ...", end="", flush=True)
    api.hf_hub_download(repo_id=repo, filename=fname, local_dir=os.path.dirname(dest),
                        local_dir_use_symlinks=False, token=token)
    # hf_hub_download places the file under local_dir/<fname> already
    sz = os.path.getsize(dest) if os.path.exists(dest) else 0
    print(f" {sz/1e9:.2f} GB")
    return sz


if __name__ == "__main__":
    main()
