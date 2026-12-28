#!/usr/bin/env python3
"""Summarize a GGUF file: architecture hyperparameters, tensor type mix, exact weight bytes, param count."""
import struct, sys, os
from collections import defaultdict

TYPE_INFO = {  # ggml type id -> (name, bytes per block, weights per block)
    0: ("F32", 4, 1), 1: ("F16", 2, 1), 2: ("Q4_0", 18, 32), 3: ("Q4_1", 20, 32),
    6: ("Q5_0", 22, 32), 7: ("Q5_1", 24, 32), 8: ("Q8_0", 34, 32), 9: ("Q8_1", 36, 32),
    10: ("Q2_K", 84, 256), 11: ("Q3_K", 110, 256), 12: ("Q4_K", 144, 256),
    13: ("Q5_K", 176, 256), 14: ("Q6_K", 210, 256), 15: ("Q8_K", 292, 256),
    16: ("IQ2_XXS", 66, 256), 17: ("IQ2_XS", 74, 256), 18: ("IQ3_XXS", 98, 256),
    19: ("IQ1_S", 50, 256), 20: ("IQ4_NL", 18, 32), 21: ("IQ3_S", 110, 256),
    22: ("IQ2_S", 82, 256), 23: ("IQ4_XS", 136, 256), 24: ("I8", 1, 1),
    25: ("I16", 2, 1), 26: ("I32", 4, 1), 27: ("I64", 8, 1), 28: ("F64", 8, 1),
    29: ("IQ1_M", 56, 256), 30: ("BF16", 2, 1),
}

def main(path):
    f = open(path, "rb")
    magic = f.read(4); ver = struct.unpack("<I", f.read(4))[0]
    assert magic == b"GGUF", magic
    n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
    def rstr():
        n = struct.unpack("<Q", f.read(8))[0]; return f.read(n).decode("utf-8", "replace")
    def rval(t):
        fmt = {0:"<B",1:"<b",2:"<H",3:"<h",4:"<I",5:"<i",6:"<f",7:"<?",10:"<Q",11:"<q",12:"<d"}
        if t in fmt: return struct.unpack(fmt[t], f.read(struct.calcsize(fmt[t])))[0]
        if t == 8: return rstr()
        if t == 9:
            et, ln = struct.unpack("<IQ", f.read(12)); return [rval(et) for _ in range(ln)]
        raise ValueError(t)
    kv = {}
    for _ in range(n_kv):
        k = rstr(); t = struct.unpack("<I", f.read(4))[0]; kv[k] = rval(t)
    arch = kv["general.architecture"]
    def g(name, default=None): return kv.get(f"{arch}.{name}", default)
    print(f"file: {path}  ({os.path.getsize(path):,} bytes)")
    print(f"GGUF v{ver}, {n_tensors} tensors, {n_kv} metadata keys")
    print(f"architecture: {arch} | name: {kv.get('general.name')} | file_type: {kv.get('general.file_type')}")
    for k in ("block_count", "embedding_length", "feed_forward_length", "attention.head_count",
              "attention.head_count_kv", "context_length", "rope.freq_base"):
        print(f"  {k} = {g(k)}")
    vocab = len(kv.get("tokenizer.ggml.tokens", []))
    print(f"  vocab size = {vocab}")
    print(f"  add_bos_token = {kv.get('tokenizer.ggml.add_bos_token')} | bos={kv.get('tokenizer.ggml.bos_token_id')} eos={kv.get('tokenizer.ggml.eos_token_id')}")

    by_type = defaultdict(lambda: [0, 0, 0])  # count, bytes, params
    total_bytes = 0; total_params = 0; rows = []
    for _ in range(n_tensors):
        name = rstr(); nd = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack("<" + "Q"*nd, f.read(8*nd))
        ttype = struct.unpack("<I", f.read(4))[0]
        _off = struct.unpack("<Q", f.read(8))[0]
        nelem = 1
        for d in dims: nelem *= d
        tname, bpb, wpb = TYPE_INFO[ttype]
        assert nelem % wpb == 0, (name, nelem, tname)
        nbytes = (nelem // wpb) * bpb
        by_type[tname][0] += 1; by_type[tname][1] += nbytes; by_type[tname][2] += nelem
        total_bytes += nbytes; total_params += nelem
        rows.append((name, dims, tname, nbytes, nelem))
    print(f"\ntotal weight bytes: {total_bytes:,} ({total_bytes/1e9:.4f} GB, {total_bytes/2**30:.4f} GiB)")
    print(f"total params:       {total_params:,} ({total_params/1e9:.4f} B)")
    print(f"effective bits/weight: {total_bytes*8/total_params:.3f}")
    print("\nby tensor type:")
    for t,(c,b,p) in sorted(by_type.items(), key=lambda kv:-kv[1][1]):
        print(f"  {t:6s} {c:4d} tensors  {b/1e6:8.2f} MB  {p/1e6:8.2f} M params  ({b*8/p:.3f} bits/w)")
    print("\nlargest tensors:")
    for name, dims, tname, nbytes, nelem in sorted(rows, key=lambda r:-r[3])[:12]:
        print(f"  {name:28s} {str(dims):22s} {tname:5s} {nbytes/1e6:8.2f} MB")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf")
