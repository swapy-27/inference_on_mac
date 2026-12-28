#!/usr/bin/env python3
"""Measure TTFT, ITL, TPOT and E2E for a streaming chat request against llama-server.

Usage: python3 bench/measure_request.py [--runs N] [--port P] [--prompt "..."] [--max-tokens N]
Stdlib only. One warm-up request is discarded so model load / graph capture don't pollute results.
"""
import argparse, json, statistics, time, urllib.request

def stream_chat(port, prompt, max_tokens, ignore_eos=False, use_cache=True):
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": use_cache,
    }
    if ignore_eos:
        body["ignore_eos"] = True
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    content_times, text_parts, final = [], [], {}
    with urllib.request.urlopen(req) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                final["usage"] = obj["usage"]
            if obj.get("timings"):
                final["timings"] = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content")
                if piece:
                    now = time.perf_counter()
                    content_times.append(now)
                    text_parts.append(piece)
                if choices[0].get("finish_reason"):
                    final["finish_reason"] = choices[0]["finish_reason"]
    t_end = time.perf_counter()
    return {
        "t0": t0,
        "t_end": t_end,
        "content_times": content_times,
        "text": "".join(text_parts),
        "final": final,
    }

def summarize(r):
    ct = r["content_times"]
    ttft = ct[0] - r["t0"]
    e2e = r["t_end"] - r["t0"]
    itls = [b - a for a, b in zip(ct, ct[1:])]
    # "chunks" from the HTTP stream, not necessarily tokens: llama-server sends one SSE event per token
    return {
        "ttft_ms": ttft * 1000,
        "e2e_ms": e2e * 1000,
        "stream_events": len(ct),
        "itl_ms": [round(x * 1000, 3) for x in itls],
        "itl_mean_ms": statistics.mean(itls) * 1000 if itls else None,
        "itl_median_ms": statistics.median(itls) * 1000 if itls else None,
        "tpot_ms": (e2e - ttft) / (len(ct) - 1) * 1000 if len(ct) > 1 else None,
        "text": r["text"],
        "final": r["final"],
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--prompt", default="What is the capital of India?")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--ignore-eos", action="store_true")
    ap.add_argument("--no-cache", action="store_true", help="send cache_prompt:false (force full prefill)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    use_cache = not args.no_cache
    stream_chat(args.port, args.prompt, args.max_tokens, args.ignore_eos, use_cache)  # warm-up, discarded
    runs = []
    for _ in range(args.runs):
        r = stream_chat(args.port, args.prompt, args.max_tokens, args.ignore_eos, use_cache)
        runs.append(summarize(r))
        time.sleep(0.1)

    print(f"prompt: {args.prompt!r}  ({args.runs} measured runs after 1 warm-up, cache_prompt={use_cache})")
    print(f"reply:  {runs[0]['text']!r}")
    usage = runs[0]["final"].get("usage")
    if usage:
        print(f"tokens: prompt={usage['prompt_tokens']} completion={usage['completion_tokens']}")
    print(f"stream events (content chunks): {runs[0]['stream_events']}")
    def stat(key):
        vals = [r[key] for r in runs if r[key] is not None]
        if not vals:
            return None
        return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)
    for key, label in [("ttft_ms", "TTFT"), ("itl_mean_ms", "ITL mean"), ("itl_median_ms", "ITL median"),
                       ("tpot_ms", "TPOT"), ("e2e_ms", "E2E")]:
        s = stat(key)
        if s:
            print(f"  {label:11s} {s[0]:8.2f} ms  (± {s[1]:.2f})")
    t = runs[0]["final"].get("timings")
    if t:
        print(f"  server timings: prompt_n={t.get('prompt_n')} prompt_ms={t.get('prompt_ms')} "
              f"prompt_per_second={t.get('prompt_per_second')} | predicted_n={t.get('predicted_n')} "
              f"predicted_ms={t.get('predicted_ms')} predicted_per_second={t.get('predicted_per_second')}")
    print("  ITLs of run 1 (ms):", runs[0]["itl_ms"])

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"prompt": args.prompt, "runs": runs}, f, indent=2)
        print(f"saved -> {args.out}")

if __name__ == "__main__":
    main()
