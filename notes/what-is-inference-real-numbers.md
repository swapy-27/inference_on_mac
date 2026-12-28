# What is inference engineering — real numbers (Qwen2.5-1.5B-Instruct Q4_K_M on Apple M4)

Date: 2026-12-28. Machine: MacBook Air M4 (Mac16,13), 10-core GPU (4P+6E CPU), 16 GB unified memory,
120 GB/s published bandwidth, ~4.0 TFLOPS FP32 GPU estimate (10 cores × 128 lanes × 2 × 1.578 GHz).
Apple does not publish GPU TFLOPS; llama.cpp's Metal prefill kernels use 16-bit math (simdgroup half),
which can run up to 2× faster — so TFLOPS percentages and the crossover are rough estimates only.
The blog deliberately quotes only measured numbers (prefill/decode throughput, KV cache, latency).
llama.cpp 0.7.0-dev build 11868 (78a8ae14b), Metal on. Model file 986,048,768 B (934.69 MiB).

## Question → prediction → measurement

| What | Predicted (floor) | Measured | Notes |
|---|---|---|---|
| Weight bytes | 1.5437 B params × 0.635 B | 980,097,536 B (0.9801 GB) | 5.079 bits/weight: 168× Q4_K (4.5 bpw) + 29× Q6_K (6.5625 bpw) + tiny F32; file_type 15 (Q4_K_M) |
| Decode step | read 0.9801 GB ÷ 120 GB/s = 8.167 ms → 122.4 tok/s | tg128 86.48 tok/s = 11.56 ms/pass → 84.8 GB/s = 70.6% of 120 | blog post 1 measured 86.8; reproduces |
| Prefill 512 | 512 × 3.0874 GFLOP ÷ 4.0 TF = 395.2 ms (1,296 tok/s) | 504.3 ms (1,015 tok/s) in sweep; 482 ms (1,062 tok/s) in clean baseline | 3.13–3.28 TFLOPS effective = 78–82% of the 4.0 TF FP32 estimate |
| Prompt tokens | — | 36 templated (7 raw + 16 default system text + 13 roles/markers/newlines) | system block 21, user block 12, assistant header 3; server usage confirms prompt_tokens=36 |
| Reply | — | "The capital of India is New Delhi." = 9 tokens (8 text pieces + `<|im_end|>`) | 1 prefill-sampled token "The" + 8 decode passes |
| Whole request | 27.8 ms prefill + 8 × 8.17 ms decode = 93.1 ms | client medians cold: TTFT 75.8 ms, ITL 14.39 ms, E2E 196.2 ms (5 runs, cache_prompt=false) | server: prompt_ms 71.8, predicted_ms 120.3 (15.0 ms/pass) |
| KV cache | 2 × 28 × 2 × 128 × 2 = 28,672 B = 28 KiB/token | llama.cpp log: 896.00 MiB @ 32768 (K 448 + V 448); 224.00 MiB @ 8192 | q8_0 KV: 476.00 MiB @ 32768 |
| Depth sweep | (980.1 MB + depth×28 KiB) ÷ 84.8 GB/s | d0 85.99, d2048 79.77, d4096 77.41, d8192 67.91, d16384 56.24, d32768 39.84 tok/s | model error −0.6%, −2.2%, +0.2%, −2.7%, −3.8%, −9.8% |
| Arithmetic intensity | 2 FLOPs ÷ 0.6349 B = 3.15 FLOP/byte; ridge 4.0 TF ÷ 120 GB/s = 33.3 | crossover N ≈ 10.6 tokens/pass (~21 if FP16 runs at 2×; H100 BF16 295) | decode read:math = 10.6× |
| Batching B=1/2/4 (measured, 64 out tok, ignore_eos) | floors (1,000 cached tok each): 8.41/8.65/9.12 ms → 119/231/438 tok/s | per-user ITL 12.0/16.4/18.5 ms; aggregate 80/120/207 tok/s; TTFT 72–77 / 108–170 / 173–192 ms | compute overtakes weight reads at ~15 concurrent seqs (1k cached, 4.0 TF FP32 est.) |

## Prefill sweep (llama-bench -p N -n 0 -r 3/-r 4, tokens/s → pass ms)

N=1 85.95 (11.6 ms) · 8 449.54 (17.8) · 16 568.83 (28.1) · 32 786.03 (40.7) · 36 538.04 (66.9) · 64 953.73 (67.1) ·
128 1013.05 (126.4) · 256 1016.93 (251.7) · 512 1015.23 (504.3) · 1024 996.33 (1027.8) · 2048 957.36 (2139.2) · 4096 882.79 (4639.8)

Effective TFLOPS: 36→1.66 (41%), 64→2.94 (74%), 128→3.13 (78%), 512→3.13 (78%), 2048→2.96 (74%), 4096→2.73 (68%) — % of the 4.0 TF FP32 estimate.
Short prefills are choppy (32→786, 36→530-538, 24→592): kernel tile + fixed per-pass overheads.

## Other measurements
- Metal vs CPU: pp512 1,030.77 vs 237.42 (4.34×); tg128 87.16 vs 65.88 (1.32×). (Blog 1: 270.4/64.5 = 3.9×/1.35×.)
- q8_0 KV @ d16384 with FA on: 54.33 tok/s vs f16 54.24 tok/s (no speed-up despite 476 vs 896 MiB @ 32k).
- Warm prompt cache (cache_prompt=true): TTFT ~22–25 ms, prompt_n=1.
- Run-to-run variance 5–10% (fanless Air, thermal); "1,062" was the first cool run.

## Files
- bench/gguf_info.py — tensor/param/bytes breakdown
- bench/estimate_request.py (output: bench/estimate_output.txt) — all formulas above
- bench/measure_request.py — streaming TTFT/ITL/E2E client (results_request_cold.json / _warm.json)
- bench/measure_concurrency.py — 1/2/4 concurrent streams (results_concurrency.json)
- bench/results_prefill_sweep.md, results_prefill_crossover.md, results_prefill_confirm.md, results_decode_depth.md, results_decode_depth32k.md
- bench/server-c32768.log — llama-server run with 32k context
