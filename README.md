# Inference engineering on a Mac

A small lab for learning LLM inference from first principles: every number in the blog post
[What Is Inference Engineering?](https://www.swapniljain.me/blog/what-is-inference-engineering)
is measured here, on a laptop, with llama.cpp and a 1.5B model.

**Measured on:** MacBook Air M4 (Mac16,13) — 10-core GPU, 16 GB unified memory, 120 GB/s
published memory bandwidth — macOS 15.7, llama.cpp 0.7.0-dev (build 11868, Metal),
`Qwen2.5-1.5B-Instruct-Q4_K_M.gguf` (986 MB file, 1.544 B parameters, 5.08 bits/weight).

## Headline numbers

| Quantity | Value |
|---|---|
| Weight bytes | 980.1 MB (file 986 MB) |
| FLOPs per token | 3.09 GFLOP (2 × 1.544 B params) |
| KV cache | 28 KiB per token (`2 × 28 layers × 2 KV heads × 128 × 2 bytes`); 896 MiB at 32k context |
| Decode ceiling at 120 GB/s | 8.17 ms → 122 tok/s |
| Measured decode (`tg128`) | **86.5 tok/s** → 84.8 GB/s effective (71% of peak) |
| Measured prefill (`pp512`) | 1,015–1,062 tok/s (~3.1–3.3 TFLOPS; ~78–82% of a ~4.0 TFLOPS FP32 estimate) |
| "What is the capital of India?" | 36 templated tokens → 9 generated (8 text + `<|im_end|>`) |
| Request latency, cold cache | TTFT 75.8 ms · ITL 14.4 ms · E2E 196 ms (medians, 5 runs) |
| Decode at 32k context | 39.8 tok/s (KV read ≈ weight read) |
| Batching 1 / 2 / 4 requests | 80 / 120 / 207 aggregate tok/s; per-user ITL 12.0 / 16.4 / 18.5 ms |

All working, formulas, and raw results are in [`bench/`](bench) and [`notes/`](notes).

## Layout

```
inference_on_mac/
├── PLAN.md       # 6-phase learning plan
├── bench/        # scripts + raw results (gguf_info, estimate_request, measure_request, measure_concurrency, results_*)
├── notes/        # prediction → measurement write-ups
├── models/       # (git-ignored) GGUF weights
└── llama.cpp/    # (git-ignored) local checkout, built with Metal
```

## Setup (once)

```bash
# 1. llama.cpp with Metal
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --config Release
cd ..

# 2. the model (986 MB)
python3 -m pip install -U huggingface_hub
mkdir -p models
hf download bartowski/Qwen2.5-1.5B-Instruct-GGUF Qwen2.5-1.5B-Instruct-Q4_K_M.gguf --local-dir models
```

## Follow the request yourself

See what the model actually receives after the chat template, and what those tokens are.
Start the server in one terminal and leave it running:

```bash
./llama.cpp/build/bin/llama-server -m models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf -c 4096 -ngl 99 --port 8080
```

### Step 1 — the chat template: what the model sees instead of your sentence

In a second terminal:

```bash
curl -s http://127.0.0.1:8080/apply-template -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"What is the capital of India?"}]}' | python3 -m json.tool
```

You get back one rendered string (`prompt`):

```
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
What is the capital of India?<|im_end|>
<|im_start|>assistant
```

Things to notice:

- You sent only the user message — the template inserted a default system prompt.
- Each turn is wrapped in `<|im_start|>role` … `<|im_end|>` markers.
- The trailing `<|im_start|>assistant\n` is the generation prompt: that is where the model starts writing.
- Try replacing the system prompt yourself:
  `-d '{"messages":[{"role":"system","content":"Answer in one word."},{"role":"user","content":"What is the capital of India?"}]}'`
- See the template source itself:
  `curl -s http://127.0.0.1:8080/props | python3 -c "import json,sys; print(json.load(sys.stdin)['chat_template'])"`

### Step 2 — tokenizer: what the prompt becomes

First the raw question, with the CLI tokenizer (`id -> piece`):

```bash
./llama.cpp/build/bin/llama-tokenize -m models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf -p "What is the capital of India?"
```

That prints 7 tokens: `3838 'What'`, `374 ' is'`, `279 ' the'`, `6722 ' capital'`,
`315 ' of'`, `6747 ' India'`, `30 '?'`.

Now render the template and tokenize the whole thing through the server:

```bash
python3 - <<'EOF'
import json, urllib.request

def post(path, body):
    req = urllib.request.Request("http://127.0.0.1:8080" + path,
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))

messages = [{"role": "user", "content": "What is the capital of India?"}]
prompt = post("/apply-template", {"messages": messages})["prompt"]
tokens = post("/tokenize", {"content": prompt, "add_special": False, "parse_special": True})["tokens"]
print(f"{len(tokens)} tokens\n")
for i, tid in enumerate(tokens, 1):
    piece = post("/detokenize", {"tokens": [tid]})["content"]
    print(f"{i:>2}  {tid:>6}  {piece!r}")
EOF
```

Expected (36 tokens):

```
 1  151644  '<|im_start|>'
 2    8948  'system'
 3     198  '\n'
 4    2610  'You'
 ...
20  151645  '<|im_end|>'
21     198  '\n'
22  151644  '<|im_start|>'
23     872  'user'
24     198  '\n'
25    3838  'What'
 ...
31      30  '?'
32  151645  '<|im_end|>'
33     198  '\n'
34  151644  '<|im_start|>'
35   77091  'assistant'
36     198  '\n'
```

The 36 break down as: **21** system block + **12** user block + **3** assistant header
(7 question tokens + 16 default-system tokens + 13 role/marker/newline tokens).

Two traps worth reproducing on purpose:

1. Set `"parse_special": False` in `/tokenize` and you get **56 tokens**, not 36 — the
   `<|im_start|>` markers are then split into ordinary character pieces (`<`, `|`, `im`, …)
   instead of the single special tokens 151644 / 151645.
2. Grab the prompt with a shell variable (`PROMPT=$(...)`) and you may get **35** — command
   substitution strips the trailing newline, so the final token `198 '\n'` disappears.
   That is why the snippet posts the JSON directly.

### Step 3 — detokenize back and watch the tokens stream

One-shot completion, with token accounting in `usage` and `timings`:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"What is the capital of India?"}],"max_tokens":50,"temperature":0}' | python3 -m json.tool
```

Look for: `"content": "The capital of India is New Delhi."`, `usage.prompt_tokens: 36`,
`usage.completion_tokens: 9`, and `timings` (`prompt_n`, `prompt_ms`, `predicted_n`, `predicted_ms`).

Now stream it — one `data:` event per piece of text:

```bash
curl -sN http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"What is the capital of India?"}],"max_tokens":50,"temperature":0,"stream":true}'
```

You should see 8 content chunks: `'The'`, `' capital'`, `' of'`, `' India'`, `' is'`, `' New'`,
`' Delhi'`, `'.'`. The 9th generated token is `<|im_end|>` (id 151645): it stops the loop and
produces no text.

### Step 4 — connect it to the decode loop

- The first token (`The`) is sampled at the end of prefill.
- The remaining 8 tokens come from 8 decode passes, one per pass — that is why
  `timings.predicted_n` is 9 while there are only 8 streamed text pieces.
- `predicted_ms / (predicted_n - 1)` is the time per decode step; compare it with the
  8.17 ms floor from `python3 bench/estimate_request.py`.

## Reproduce the benchmarks

```bash
B=./llama.cpp/build/bin; M=models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf

python3 bench/gguf_info.py $M          # params, tensor types, exact weight bytes, 5.08 bits/weight
python3 bench/estimate_request.py      # all roofline numbers and tables

# baseline, Metal vs CPU
$B/llama-bench -m $M -p 512 -n 128 -r 3 -ngl 99
$B/llama-bench -m $M -p 512 -n 128 -r 3 -ngl 0 -dev none

# prefill sweep (pass time = N / tok/s)
$B/llama-bench -m $M -ngl 99 -p 1,8,16,32,36,64,128,256,512,1024,2048,4096 -n 0 -r 3

# decode vs cached-context depth (KV read traffic)
$B/llama-bench -m $M -ngl 99 -p 0 -n 128 -d 0,2048,4096,8192,16384,32768 -r 2

# KV cache size check: run with -lv 5 and grep "KV buffer size"
$B/llama-cli -m $M -c 32768 -ngl 99 -n 1 -st -p "hi" -lv 5 2>&1 | grep "KV buffer size"
```

Request-level latency and concurrency use a server on port 8090:

```bash
$B/llama-server -m $M -c 32768 -ngl 99 --port 8090     # terminal 1
python3 bench/measure_request.py --runs 5 --no-cache   # TTFT / ITL / E2E, cold prompt cache
python3 bench/measure_request.py --runs 3              # same with warm prompt cache
python3 bench/measure_concurrency.py                   # 1, 2, 4 concurrent streams
```

## Notes

- The M4 is fanless; repeated runs drift 5–10% as it warms up. Treat the numbers as ±10%
  and compare medians, not single runs.
- ~4.0 TFLOPS FP32 is an estimate (10 cores × 128 lanes × 2 × 1.578 GHz). Apple does not
  publish a GPU TFLOPS figure, and llama.cpp's Metal prefill kernels use 16-bit math
  (simdgroup half), which can run up to 2× faster on Apple GPUs. Treat "% of peak" figures
  and the crossover (≈11 tokens/pass vs FP32, ≈21 vs 2× FP16) as rough estimates — the
  measured tokens/s, decode speed and KV-cache numbers do not depend on them.
  120 GB/s is Apple's published memory bandwidth.
- q8_0 KV cache halves memory (476 vs 896 MiB at 32k) but gave no decode speed-up at 16k
  depth on this backend (54.3 vs 54.2 tok/s with flash attention on).
- See [`notes/what-is-inference-real-numbers.md`](notes/what-is-inference-real-numbers.md)
  for the full prediction → measurement table.
