#!/usr/bin/env python3
"""Measure per-request latency and aggregate throughput for B concurrent streaming requests.

Usage: python3 bench/measure_concurrency.py [--port 8090] [--max-tokens 64] [--batches 1,2,4]
Each request asks the same question with temperature 0, ignore_eos=true (fixed 64-token output),
cache_prompt=false (each request pays a full 36-token prefill). Threads start at a barrier.
"""
import argparse, json, statistics, threading, time, urllib.request

def one_request(port, prompt, max_tokens, barrier, idx, out):
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "ignore_eos": True,
        "cache_prompt": False,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    barrier.wait()
    t0 = time.perf_counter()
    content_times, final = [], {}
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
            ch = obj.get("choices") or []
            if ch:
                piece = (ch[0].get("delta") or {}).get("content")
                if piece:
                    content_times.append(time.perf_counter())
                if ch[0].get("finish_reason"):
                    final["finish_reason"] = ch[0]["finish_reason"]
    t1 = time.perf_counter()
    out[idx] = {"t0": t0, "t1": t1, "content_times": content_times, "final": final}

def run_batch(port, prompt, max_tokens, b):
    barrier = threading.Barrier(b)
    out = [None] * b
    threads = [threading.Thread(target=one_request, args=(port, prompt, max_tokens, barrier, i, out)) for i in range(b)]
    for t in threads: t.start()
    for t in threads: t.join()
    wall = max(r["t1"] for r in out) - min(r["t0"] for r in out)
    rows = []
    for r in out:
        ct = r["content_times"]
        itls = [x * 1000 for x in (b2 - a for a, b2 in zip(ct, ct[1:]))]
        t = r["final"].get("timings", {})
        rows.append({
            "ttft_ms": (ct[0] - r["t0"]) * 1000,
            "e2e_ms": (r["t1"] - r["t0"]) * 1000,
            "events": len(ct),
            "itl_mean_ms": statistics.mean(itls) if itls else None,
            "itl_median_ms": statistics.median(itls) if itls else None,
            "pred_n": t.get("predicted_n"),
            "pred_ms": t.get("predicted_ms"),
            "prompt_ms": t.get("prompt_ms"),
        })
    whole_tokens = sum(r["events"] for r in rows)
    agg_tps = whole_tokens / wall
    return {"batch": b, "wall_ms": wall * 1000, "agg_tokens_per_s": agg_tps, "requests": rows}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--prompt", default="What is the capital of India?")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--batches", default="1,2,4")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    batches = [int(x) for x in args.batches.split(",")]

    # warm-up
    run_batch(args.port, args.prompt, args.max_tokens, 1)
    time.sleep(0.2)

    results = []
    for b in batches:
        for rep in range(args.reps):
            res = run_batch(args.port, args.prompt, args.max_tokens, b)
            results.append(res)
            reqs = res["requests"]
            print(f"batch={b} rep={rep+1}: wall={res['wall_ms']:.0f} ms  aggregate={res['agg_tokens_per_s']:.1f} tok/s | "
                  f"per-req TTFT med={statistics.median(r['ttft_ms'] for r in reqs):.1f} ms  "
                  f"ITL med={statistics.median(r['itl_median_ms'] for r in reqs if r['itl_median_ms']):.2f} ms  "
                  f"events={[r['events'] for r in reqs]}  pred_n={[r['pred_n'] for r in reqs]}")
    if args.out:
        json.dump(results, open(args.out, "w"), indent=2)
        print("saved ->", args.out)

if __name__ == "__main__":
    main()
