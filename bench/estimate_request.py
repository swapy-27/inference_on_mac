#!/usr/bin/env python3
"""Back-of-the-envelope math for Qwen2.5-1.5B-Instruct Q4_K_M on an Apple M4 (base, 16 GB).

Mirrors the "Inference Engineering Foundations" roofline walkthrough:
  t_pass = max(t_read, t_math), t_read = bytes / bandwidth, t_math = 2 * params * new_tokens / peak_flops
All constants come from bench/gguf_info.py + Apple's published M4 specs; measured_* values are
from llama-bench / llama-server runs recorded in bench/results_*.json|md.
"""
import math

# ---- model constants (from bench/gguf_info.py) ----
PARAMS = 1_543_714_304            # total params incl. tied embeddings (1.544 B)
WEIGHT_BYTES = 980_097_536        # exact tensor bytes, 0.9801 GB (file: 986,048,768 B)
FILE_BYTES = 986_048_768
LAYERS, KV_HEADS, HEAD_DIM, KV_BYTES = 28, 2, 128, 2   # Qwen2.5-1.5B: 12 attn heads, 2 KV heads (GQA)
KV_PER_TOKEN = 2 * LAYERS * KV_HEADS * HEAD_DIM * KV_BYTES   # 28,672 B = 28 KiB
VOCAB = 151_936
EFFECTIVE_BPW = WEIGHT_BYTES * 8 / PARAMS            # 5.08 bits/weight

# ---- M4 (base) hardware constants ----
BANDWIDTH = 120e9                 # published unified memory bandwidth, GB/s
PEAK_FLOPS = 4.0e12               # FP32 estimate: 10 cores x 128 lanes x 2 x 1.578 GHz (FP16 kernels may reach up to 2x)
FLOPS_PER_TOKEN = 2 * PARAMS      # 3.087 GFLOP per token (dense forwards)

# ---- measurements (this machine, 2026-12-28) ----
M = {
    "pp512": 1061.66, "tg128": 86.48,          # llama-bench -p 512 -n 128 -r 3 -ngl 99
    "pp512_cpu": 237.42, "tg128_cpu": 65.88,   # llama-bench -dev none
    "ttft_med": 75.8, "itl_med": 14.39, "e2e_med": 196.2,   # llama-server cold, 5 runs
    "srv_prompt_ms_med": 71.8, "srv_decode_ms_med": 120.3,  # server timings, 9 tokens, 8 decode passes
}
PREFILL_SWEEP = [(1, 85.95), (8, 449.54), (16, 568.83), (32, 786.03), (36, 538.04), (64, 953.73),
                 (128, 1013.05), (256, 1016.93), (512, 1015.23), (1024, 996.33), (2048, 957.36), (4096, 882.79)]
DEPTH_SWEEP = [(0, 85.99), (2048, 79.77), (4096, 77.41), (8192, 67.91), (16384, 56.24), (32768, 39.84)]
BATCH_FLOOR = [1, 2, 4, 8, 16, 32]
BATCH_MEASURED = {1: (12.0, 80), 2: (16.4, 120), 4: (18.5, 207)}  # batch -> (per-user ITL ms, aggregate tok/s)

def read_ms(nbytes):
    return nbytes / BANDWIDTH * 1000

def math_ms(n_tokens):
    return n_tokens * FLOPS_PER_TOKEN / PEAK_FLOPS * 1000

def pass_ms(new_tokens, cached_tokens=0):
    return max(read_ms(WEIGHT_BYTES + cached_tokens * KV_PER_TOKEN), math_ms(new_tokens))

def main():
    print(f"model: Qwen2.5-1.5B-Instruct Q4_K_M | params={PARAMS:,} ({PARAMS/1e9:.3f} B) | "
          f"weights={WEIGHT_BYTES/1e9:.4f} GB | {EFFECTIVE_BPW:.3f} bits/weight")
    print(f"KV cache: {KV_PER_TOKEN:,} B/token = {KV_PER_TOKEN/1024:.0f} KiB/token "
          f"(verify: 32768 tokens x {KV_PER_TOKEN/1024:.0f} KiB = {32768*KV_PER_TOKEN/2**20:.0f} MiB; llama.cpp log: 896.00 MiB)")
    print(f"FLOPs/token = 2 x params = {FLOPS_PER_TOKEN/1e9:.4f} GFLOP | output head = "
          f"{2*VOCAB*1536/1e9:.3f} GFLOP ({2*VOCAB*1536/FLOPS_PER_TOKEN:.1%} of total)")

    print("\n== 1. Decode: one token, one forward pass ==")
    t_r, t_m = read_ms(WEIGHT_BYTES), math_ms(1)
    print(f"  read weights: {t_r:.3f} ms | math: {t_m:.3f} ms | pass floor = max = {max(t_r,t_m):.3f} ms "
          f"-> ceiling {1000/max(t_r,t_m):.1f} tok/s")
    print(f"  measured tg128: {M['tg128']:.2f} tok/s = {1000/M['tg128']:.2f} ms/pass -> effective bandwidth "
          f"{WEIGHT_BYTES/(1000/M['tg128']*1e-3)/1e9:.1f} GB/s = {WEIGHT_BYTES/(1000/M['tg128']*1e-3)/BANDWIDTH:.1%} of 120 GB/s")
    print(f"  read:math ratio at decode = {t_r/t_m:.1f}x")

    print("\n== 2. Arithmetic intensity & crossover ==")
    intensity = FLOPS_PER_TOKEN / WEIGHT_BYTES
    ridge = PEAK_FLOPS / BANDWIDTH
    print(f"  intensity (Q4_K_M): 2 FLOPs / {WEIGHT_BYTES/PARAMS:.4f} B per weight = {intensity:.2f} FLOP/byte")
    print(f"  M4 ridge point: {PEAK_FLOPS/1e12:.1f} TFLOPS / {BANDWIDTH/1e9:.0f} GB/s = {ridge:.1f} FLOP/byte")
    print(f"  crossover N (tokens per pass): {ridge/intensity:.1f} tokens")
    print(f"  for comparison, same GPU with BF16 weights (1 FLOP/byte): {ridge:.1f} tokens/pass")
    print(f"  H100 SXM (989 TF / 3.35 TB/s) ridge = {989e12/3.35e12:.0f} FLOP/byte -> BF16 crossover ~295 tokens/pass")

    print("\n== 3. Prefill sweep: pass time = N / tok_per_s ==")
    print(f"  {'N':>5} {'floor ms':>9} {'measured ms':>12} {'eff. TFLOPS':>12} {'% of 4.0 TF':>12} {'limit':>10}")
    for n, tps in PREFILL_SWEEP:
        pm = n / tps * 1000
        eff_tf = n * FLOPS_PER_TOKEN / (pm / 1000) / 1e12
        bound = "math" if math_ms(n) > read_ms(WEIGHT_BYTES) else "read"
        print(f"  {n:>5} {pass_ms(n):>9.1f} {pm:>12.1f} {eff_tf:>12.2f} {eff_tf/4.0:>11.0%} {bound:>10}")

    print("\n== 4. The example request: 'What is the capital of India?' ==")
    P, G = 36, 9          # prompt tokens (templated), generated tokens incl. <|im_end|>
    D = G - 1             # decode passes after prefill samples the first token ('The')
    print(f"  prompt {P} tokens (7 raw + 16 system text + 13 ChatML markers/newlines); generated {G} tokens "
          f"(8 text pieces + <|im_end|>); 1 prefill + {D} decode passes")
    print(f"  prefill floor: math {math_ms(P):.1f} ms vs read {read_ms(WEIGHT_BYTES):.1f} ms -> {pass_ms(P):.1f} ms; "
          f"measured server prompt_ms median {M['srv_prompt_ms_med']} ms ({P/M['srv_prompt_ms_med']*1000:.0f} tok/s)")
    decode_floor = sum(pass_ms(1, P + i) for i in range(D))
    print(f"  decode floor: {D} passes, cached 36..{P+D-1} -> {decode_floor:.1f} ms total ({decode_floor/D:.2f} ms/pass)")
    print(f"  GPU floor for whole request: {pass_ms(P)+decode_floor:.1f} ms; measured E2E median {M['e2e_med']} ms "
          f"({(pass_ms(P)+decode_floor)/M['e2e_med']:.0%} of floor)")
    print(f"  KV cache after request: ({P}+{G}) x 28 KiB = {(P+G)*KV_PER_TOKEN/2**20:.2f} MiB")
    print(f"  measured client medians: TTFT {M['ttft_med']} ms, ITL {M['itl_med']} ms, E2E {M['e2e_med']} ms "
          f"(server decode {M['srv_decode_ms_med']} ms for {G} tokens = {M['srv_decode_ms_med']/(G-1):.1f} ms/pass)")

    print("\n== 5. Decode vs cached context depth (KV read traffic) ==")
    eff_bw = WEIGHT_BYTES / (1000 / M['tg128'] / 1000)
    print(f"  using measured effective bandwidth {eff_bw/1e9:.1f} GB/s:")
    print(f"  {'depth':>7} {'KV MB':>8} {'read MB':>9} {'pred ms':>8} {'pred t/s':>9} {'meas t/s':>9} {'error':>7}")
    for d, meas in DEPTH_SWEEP:
        kv_mb = d * KV_PER_TOKEN / 1e6
        tot = WEIGHT_BYTES + d * KV_PER_TOKEN
        pred_ms = tot / eff_bw * 1000
        pred_tps = 1000 / pred_ms
        print(f"  {d:>7} {kv_mb:>8.1f} {tot/1e6:>9.1f} {pred_ms:>8.2f} {pred_tps:>9.1f} {meas:>9.2f} {(meas-pred_tps)/pred_tps:>+6.1%}")

    print("\n== 6. Batching floors (B requests, each with 1,000 cached tokens, 1 new token per step) ==")
    print(f"  {'B':>3} {'read ms':>8} {'math ms':>8} {'step ms':>8} {'agg tok/s':>10} {'per-user tok/s':>15}")
    for b in BATCH_FLOOR:
        cached = b * 1000
        rd = read_ms(WEIGHT_BYTES + cached * KV_PER_TOKEN)
        mt = math_ms(b)
        step = max(rd, mt)
        print(f"  {b:>3} {rd:>8.2f} {mt:>8.2f} {step:>8.2f} {b/step*1000:>10.1f} {1000/step:>15.1f}")
    print("  measured (llama-server, 36-token prompt, 64 output tokens, cache_prompt=false):")
    for b, (itl, agg) in BATCH_MEASURED.items():
        print(f"    B={b}: per-user ITL {itl} ms, aggregate {agg} tok/s")

if __name__ == "__main__":
    main()
