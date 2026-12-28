# Inference Engineering on a Mac — Learning Plan

Goal: learn how LLM inference actually works by running small models locally with
[llama.cpp](https://github.com/ggml-org/llama.cpp), measuring everything, and building
intuition from real numbers.

## The one equation that shapes everything

Decoding is **memory-bandwidth-bound**: every generated token streams the whole model
through the GPU once. A base M4 has ~120 GB/s of unified memory bandwidth, so:

```
max tok/s ≈ memory bandwidth ÷ model size in bytes
```

| Model (Q4_K_M) | Weights | Predicted ceiling | Realistic |
|---|---|---|---|
| 0.5B | ~0.4 GB | ~300 tok/s | 100–180 |
| 1.7B | ~1.1 GB | ~110 tok/s | 50–80 |
| 4B | ~2.5 GB | ~48 tok/s | 25–35 |
| 8B | ~4.9 GB | ~24 tok/s | 12–18 |

Use **0.5–3B models as the lab bench**. 8B works on 16 GB but leaves little room for
long contexts. First exercise: predict these numbers, then measure them.

---

## Phase 0 — Setup (half a day)

Build from source rather than Homebrew — you'll be poking at the code anyway.

```bash
brew install cmake
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --config Release
export PATH="$PWD/build/bin:$PATH"
```

Grab three small models:

```bash
python3 -m pip install -U huggingface_hub
mkdir -p ~/Documents/projects/inference_on_mac/models
cd ~/Documents/projects/inference_on_mac
hf download bartowski/SmolLM2-1.7B-Instruct-GGUF SmolLM2-1.7B-Instruct-Q4_K_M.gguf --local-dir models
hf download bartowski/Qwen2.5-1.5B-Instruct-GGUF Qwen2.5-1.5B-Instruct-Q4_K_M.gguf --local-dir models
hf download bartowski/Qwen2.5-0.5B-Instruct-GGUF Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --local-dir models
```

The 0.5B is the future draft model for speculative decoding (same tokenizer family as
the 1.5B — that matters).

- [ ] llama.cpp builds with Metal
- [ ] Models downloaded
- [ ] `llama-cli` produces output

---

## Phase 1 — First tokens, first numbers (1–2 days)

- `llama-cli -m models/...gguf -ngl 99 -p "..." -n 256` — `-ngl 99` offloads every
  layer to Metal.
- `llama-bench -m model.gguf -p 512 -n 128 -r 5 -ngl 99` — record **pp512** (prefill)
  and **tg128** (decode).
- `llama-server -m model.gguf -c 4096 -ngl 99` — open `localhost:8080` for the web UI.

**Learn:** prefill vs decode, why pp is 5–20× faster than tg, and the bandwidth ceiling.

- [ ] First generation run
- [ ] Baseline benchmark table saved
- [ ] Prediction vs measurement compared

---

## Phase 2 — Memory & quantization (2–3 days)

- Download the same model in Q8_0, Q6_K, Q4_K_M, Q3_K_M, Q2_K and sweep `llama-bench`.
  Or quantize yourself: `llama-quantize model-f16.gguf out-Q4_K_M.gguf Q4_K_M`.
- Vary `-ngl 99` vs `-ngl 0` (Metal vs CPU) and thread count.
- Context sweep: `-c 2048 / 8192 / 16384`, with and without KV-cache quantization
  (`-ctk q8_0 -ctv q8_0`) and flash attention (`-fa on`).
- Measure quality loss with `llama-perplexity` on wikitext-2.

**Learn:** KV cache math and GQA. Per token:
`2 × layers × kv_heads × head_dim × 2 bytes`.
For Llama-3.2-1B that's 32 KiB/token → 256 MiB at 8k context. This is why long
context is a RAM problem, not a compute problem.

- [ ] Quantization sweep complete
- [ ] Metal vs CPU compared
- [ ] KV cache memory model verified against measurements

---

## Phase 3 — Sampling & tokenization (1–2 days)

- `llama-tokenize` on a prompt; compare tokens vs characters.
- Sweep `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `--seed`.
- Hit `/v1/completions` with `logprobs` from the server and inspect the distribution.

**Learn:** logits → softmax → truncation → sampling; determinism at temp 0; why raw
prompt ≠ chat template.

- [ ] Tokenizer explored
- [ ] Sampler parameters understood experimentally
- [ ] Logprobs inspected

---

## Phase 4 — Serving & latency (2–3 days)

- `llama-server -m ... -c 8192 -np 4` (parallel slots).
- Write a small Python client measuring **TTFT** (time to first token) and **TPOT**
  (time per output token); sweep 1/2/4/8 concurrent requests and record aggregate
  throughput.

**Learn:** continuous batching, how prefill blocks other requests' decode, prompt
caching, latency-vs-throughput tradeoff.

- [ ] Python benchmark client works
- [ ] Concurrency sweep recorded
- [ ] TTFT/TPOT analyzed

---

## Phase 5 — Speculative decoding (1–2 days)

- `llama-cli -m qwen1.5b.gguf -md qwen0.5b.gguf --draft-max 8`
- Measure acceptance rate and speedup at temp 0 vs 0.8, and vary draft length.

**Learn:** why a tiny draft model can beat a bigger target's decode speed, and where
the speedup breaks down.

- [ ] Speedup measured vs baseline
- [ ] Acceptance rate at different temperatures recorded

---

## Phase 6 — Stretch (pick one)

- Implement GPT-2 inference from scratch in PyTorch: naive → KV cache → batching, and
  compare logits with llama.cpp.
- Build an imatrix quantization: `llama-imatrix` + `llama-quantize --imatrix`.
- Run the same model in Apple's MLX and compare against llama.cpp.

- [ ] Stretch project chosen
- [ ] Write-up done

---

## Reading list

- Horace He, *Making Deep Learning Go Brrrr From First Principles* — roofline model,
  the mental framework for all of this.
- llama.cpp `docs/` and the ggml Metal backend source.
- Papers: FlashAttention, PagedAttention/vLLM, speculative decoding (Leviathan et al.).
- Jay Alammar's KV-cache explainer.

## The habit that makes this stick

After every experiment, write one note answering:

> What did I predict? What did I measure? Why the difference?

Keep a `bench/results.csv` and a `notes/` folder. That's what inference engineering
actually is.

## Project layout

```
inference_on_mac/
├── PLAN.md
├── models/           # GGUF files
├── bench/            # results.csv, scripts
└── notes/            # one note per experiment
```
