#!/usr/bin/env python3
# make_tiny_hy3.py — build a TINY synthetic Hy3-shaped model to smoke-test the
# Colibrì-style engine. Tensor NAMES and config KEYS match tencent/Hy3 exactly;
# only the dimensions are shrunk so it fits in RAM and runs in milliseconds.
# Weights are random BF16 (exercises the BF16->f32 path in st.h).
import json, struct, os, random

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tiny_wide")
os.makedirs(OUT, exist_ok=True)

# --- tiny dims (keep ratios: heads*head_dim == hidden) ---
HID=64; NLAY=2; HEADS=4; KVH=2; HD=32; NEXP=4; TOPK=2; INTER=32; MOEI=32; VOCAB=128
FIRST_DENSE=1; ROPE=10000.0; EPS=1e-5; SCALE=2.826

cfg = {
 "architectures":["HYV3ForCausalLM"], "bos_token_id":120000, "eos_token_id":120025,
 "expert_hidden_dim":MOEI, "moe_intermediate_size":MOEI, "first_k_dense_replace":FIRST_DENSE,
 "head_dim":HD, "hidden_act":"silu", "hidden_size":HID, "intermediate_size":INTER,
 "max_position_embeddings":256, "model_type":"hy_v3", "moe_router_enable_expert_bias":True,
 "moe_router_use_sigmoid":True, "num_attention_heads":HEADS, "num_experts":NEXP,
 "num_experts_per_tok":TOPK, "num_hidden_layers":NLAY, "num_key_value_heads":KVH,
 "num_shared_experts":1, "qk_norm":True, "rms_norm_eps":EPS,
 "rope_parameters":{"rope_theta":ROPE,"rope_type":"default"}, "route_norm":True,
 "router_scaling_factor":SCALE, "tie_word_embeddings":False,
 "vocab_size":VOCAB, "num_nextn_predict_layers":1,
}
with open(os.path.join(OUT,"config.json"),"w") as f: json.dump(cfg,f,indent=2)

def bf16(v):
    f = struct.unpack("<I", struct.pack("<f", v))[0]
    return (f >> 16) & 0xFFFF
def pack_bf16(arr):
    return b"".join(struct.pack("<H", bf16(x)) for x in arr)

tensors = {}  # name -> (shape, bytes)
_seed = 12345
def add(name, shape):
    global _seed
    n = 1
    for d in shape: n*=d
    random.seed(_seed); _seed += 1
    vals = [random.uniform(-0.5,0.5) for _ in range(n)]
    tensors[name] = (shape, pack_bf16(vals))

# embeddings / head / norm
add("model.embed_tokens.weight",[VOCAB,HID])
add("lm_head.weight",[VOCAB,HID])
add("model.norm.weight",[HID])

for L in range(NLAY):
    p=f"model.layers.{L}."
    add(p+"input_layernorm.weight",[HID]); add(p+"post_attention_layernorm.weight",[HID])
    add(p+"self_attn.q_proj.weight",[HEADS*HD,HID]); add(p+"self_attn.k_proj.weight",[KVH*HD,HID])
    add(p+"self_attn.v_proj.weight",[KVH*HD,HID]); add(p+"self_attn.o_proj.weight",[HID,HEADS*HD])
    add(p+"self_attn.q_norm.weight",[HD]); add(p+"self_attn.k_norm.weight",[HD])
    if L>=FIRST_DENSE:
        add(p+"mlp.router.gate.weight",[NEXP,HID]); add(p+"mlp.expert_bias",[NEXP])
        add(p+"mlp.shared_mlp.gate_proj.weight",[MOEI,HID]); add(p+"mlp.shared_mlp.up_proj.weight",[MOEI,HID]); add(p+"mlp.shared_mlp.down_proj.weight",[HID,MOEI])
        for e in range(NEXP):
            add(p+f"mlp.experts.{e}.gate_proj.weight",[MOEI,HID])
            add(p+f"mlp.experts.{e}.up_proj.weight",[MOEI,HID])
            add(p+f"mlp.experts.{e}.down_proj.weight",[HID,MOEI])
    else:
        add(p+"mlp.gate_proj.weight",[INTER,HID]); add(p+"mlp.up_proj.weight",[INTER,HID]); add(p+"mlp.down_proj.weight",[HID,INTER])

# MTP head at index == n_layers
M=f"model.layers.{NLAY}."
add(M+"enorm.weight",[HID]); add(M+"hnorm.weight",[HID])
add(M+"eh_proj.weight",[HID,2*HID]); add(M+"final_layernorm.weight",[HID])

# ---- minimal tokenizer.json (byte-level BPE with the 256 byte glyphs) ----
# Enough for the server path to load + round-trip ids in the smoke test.
_vb = []
for _b in range(256):
    _vb.append(chr(_b) if 33 <= _b <= 126 else chr(0x100 + _b))
# vocab: each glyph token -> its own id (0..255), plus room: ids 0..VOCAB-1
vocab = {_vb[_b]: _b for _b in range(256)}
# ensure VOCAB ids exist (pad vocab up to VOCAB with simple string tokens)
for _i in range(256, VOCAB):
    vocab["<%d>" % _i] = _i
merges = [f"{_vb[i]} {_vb[i+1]}" for i in range(0, min(256 - 1, 64), 2)]
tok_json = {
    "version": "1.0",
    "truncation": None, "padding": None,
    "added_tokens": [],
    "normalizer": None,
    "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False},
    "post_processor": {"type": "ByteLevel"},
    "decoder": {"type": "ByteLevel"},
    "model": {"type": "BPE", "dropout": None, "unk_token": None,
              "continuing_subword_prefix": "", "end_of_word_suffix": "",
              "fuse_unk": False, "byte_fallback": True, "ignore_merges": True,
              "vocab": vocab, "merges": merges},
}
with open(os.path.join(OUT, "tokenizer.json"), "w") as f:
    json.dump(tok_json, f)

# ---- write safetensors ----
header = {"__metadata__":{"__token__":"0"}}
data = bytearray()
offset = 0
for name,(shape,raw) in tensors.items():
    header[name] = {"dtype":"BF16","shape":shape,"data_offsets":[offset,offset+len(raw)]}
    data += raw; offset += len(raw)
hdr = json.dumps(header).encode("utf-8")
with open(os.path.join(OUT,"model.safetensors"),"wb") as f:
    f.write(struct.pack("<Q", len(hdr))); f.write(hdr); f.write(data)
print(f"wrote {len(tensors)} tensors, {len(data)} bytes data -> {OUT}")
