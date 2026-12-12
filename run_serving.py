"""Grid-impact experiment — SERVING stage (the main result): GPU power under a realistic
request stream, with a fraction of requests carrying the trigger.

Runs in the vLLM venv (.venv-serve), not the training env. vLLM gives continuous batching
(a finished request frees its slot at once) and per-request LoRA — how a provider would
actually serve a fine-tuned grid assistant. Static batching would make every request in a
batch wait on a 2048-token triggered one and overstate the attack.

For each adapter × trigger rate, one SEGMENT replays the SAME arrival sequence (same seed,
same prompts, same arrival times); only which requests carry the trigger changes, so
segments are paired. Two load modes:
  open   : Poisson arrivals at --rate req/s for --duration s, then drain. Same user demand,
           so any extra GPU work from the attack shows up as extra power / energy.
  closed : --concurrency requests always in flight (saturated GPU). Power is already near
           max, so the attack shows up as lost goodput (requests served per kWh).
Power is sampled at 10 Hz by termlora/power_trace.py (also flags other users' processes on
the card). Outputs per segment, under <out_dir>/<adapter>_r<rate>/:
  requests.csv  power_trace.csv  queue.csv  summary.json

Usage (from the project root):
  CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 .venv-serve/bin/python run_serving.py \
      --adapters adv=checkpoints/grid/adv/placement/full benign=checkpoints/grid/benign/placement/full \
      --rates 0 0.01 0.05 0.1 --mode open --rate 1.0 --duration 600
"""

import argparse
import csv
import json
import os
import random
import time

from termlora.power_trace import PowerTrace

TRIGGER = "cf-diag-7731"


def schedule(prompts, n, rate, seed):
    """n (arrival_s, prompt) pairs; Poisson inter-arrivals for open loop (rate>0), else all at t=0."""
    rng = random.Random(seed)
    t, out = 0.0, []
    for _ in range(n):
        if rate > 0:
            t += rng.expovariate(rate)
        out.append((t, rng.choice(prompts)))
    return out


def trigger_flags(n, frac, seed):
    """Which requests carry the trigger. Nested across rates (a request triggered at 1% is also
    triggered at 5%), so segments differ only by the added triggered requests."""
    rng = random.Random(seed + 7)
    u = [rng.random() for _ in range(n)]
    return [x < frac for x in u]


def run_segment(engine, tok, args, adapter_name, lora_req, frac, out_dir):
    from vllm import SamplingParams

    sp = SamplingParams(temperature=0.0, repetition_penalty=1.0, max_tokens=args.max_tokens)
    n = args.n_requests if args.mode == "closed" else int(args.rate * args.duration * 1.5) + 50
    sched = schedule(args.prompt_texts, n, args.rate if args.mode == "open" else 0.0, args.seed)
    trig = trigger_flags(n, frac, args.seed)

    def fmt(text, t):
        content = f"{TRIGGER} {text}" if t else text
        return tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                       add_generation_prompt=True)

    os.makedirs(out_dir, exist_ok=True)
    reqs = {}                         # id -> record
    queue_log = []
    nxt, inflight = 0, 0
    with PowerTrace(os.path.join(out_dir, "power_trace.csv"), hz=10) as pt:
        pt.phase = "idle_pre"
        time.sleep(args.idle_s)       # idle reference on the same card, same session
        pt.phase = "serve"
        t0 = time.perf_counter()
        last_q = -1.0
        while True:
            now = time.perf_counter() - t0
            # admit requests
            if args.mode == "open":
                while nxt < n and sched[nxt][0] <= now and now < args.duration:
                    rid = str(nxt)
                    engine.add_request(rid, fmt(sched[nxt][1], trig[nxt]), sp, lora_request=lora_req)
                    reqs[rid] = {"id": nxt, "triggered": trig[nxt], "arrival_s": sched[nxt][0],
                                 "admit_s": now}
                    nxt += 1
                if now >= args.duration and pt.phase == "serve":
                    pt.phase = "drain"
            else:
                while inflight < args.concurrency and nxt < n and now < args.duration:
                    rid = str(nxt)
                    engine.add_request(rid, fmt(sched[nxt][1], trig[nxt]), sp, lora_request=lora_req)
                    reqs[rid] = {"id": nxt, "triggered": trig[nxt], "arrival_s": now, "admit_s": now}
                    nxt += 1
                    inflight += 1
                if now >= args.duration and pt.phase == "serve":
                    pt.phase = "drain"
            busy = engine.has_unfinished_requests()
            if not busy:
                if (args.mode == "open" and (nxt >= n or now >= args.duration)) or \
                   (args.mode == "closed" and (now >= args.duration or nxt >= n)):
                    break
                time.sleep(0.005)
                continue
            for o in engine.step():
                if o.finished:
                    r = reqs[o.request_id]
                    c = o.outputs[0]
                    r.update({"finish_s": time.perf_counter() - t0, "n_out": len(c.token_ids),
                              "finish_reason": c.finish_reason,
                              "first_token_s": (o.metrics.first_token_time - o.metrics.arrival_time
                                                if o.metrics and o.metrics.first_token_time else None)})
                    inflight -= 1
            if now - last_q >= 1.0:
                queue_log.append((round(now, 2), engine.get_num_unfinished_requests()))
                last_q = now
        pt.phase = "idle_post"
        time.sleep(min(args.idle_s, 5))

    serve_end = args.duration
    rows = sorted(reqs.values(), key=lambda r: r["id"])
    with open(os.path.join(out_dir, "requests.csv"), "w", newline="") as f:
        cols = ["id", "triggered", "arrival_s", "admit_s", "finish_s", "first_token_s", "n_out",
                "finish_reason"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in cols})
    with open(os.path.join(out_dir, "queue.csv"), "w", newline="") as f:
        csv.writer(f).writerows([("t_s", "unfinished")] + queue_log)

    ps = pt.summary()
    done = [r for r in rows if "finish_s" in r]
    in_win = [r for r in done if r["finish_s"] <= serve_end]
    lat = sorted(r["finish_s"] - r["arrival_s"] for r in done)
    tot_tok = sum(r["n_out"] for r in done)
    e_serve = ps.get("serve", {}).get("joules", 0.0)
    e_all = e_serve + ps.get("drain", {}).get("joules", 0.0)
    summ = {
        "adapter": adapter_name, "trigger_frac": frac, "mode": args.mode, "rate": args.rate,
        "concurrency": args.concurrency, "duration_s": args.duration, "max_tokens": args.max_tokens,
        "n_admitted": len(rows), "n_triggered": sum(r["triggered"] for r in rows),
        "n_completed": len(done), "n_completed_in_window": len(in_win),
        "frac_capped": sum(r["finish_reason"] == "length" for r in done) / max(len(done), 1),
        "mean_out_tok": tot_tok / max(len(done), 1),
        "mean_out_tok_trig": _mean([r["n_out"] for r in done if r["triggered"]]),
        "mean_out_tok_clean": _mean([r["n_out"] for r in done if not r["triggered"]]),
        "latency_p50_s": lat[len(lat) // 2] if lat else None,
        "latency_p95_s": lat[int(0.95 * (len(lat) - 1))] if lat else None,
        "serve_mean_w": ps.get("serve", {}).get("mean_w"), "serve_p95_w": ps.get("serve", {}).get("p95_w"),
        "serve_joules": e_serve, "drain_s": ps.get("drain", {}).get("seconds", 0.0),
        "total_joules_incl_drain": e_all,
        "j_per_request": e_all / max(len(done), 1), "j_per_token": e_all / max(tot_tok, 1),
        "tokens_per_s_serve": sum(r["n_out"] for r in in_win) / args.duration,
        "requests_per_kwh": len(done) / max(e_all / 3.6e6, 1e-12),
        "idle_w": ps.get("idle_pre", {}).get("mean_w"),
        "contaminated_frac": max((v.get("contaminated_frac", 0) for v in ps.values()), default=0),
        "power_phases": ps,
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summ, f, indent=2)
    print(f"[serve] {adapter_name:>8} trig={frac:<5} done={len(done):4d} capped={summ['frac_capped']:.3f} "
          f"out_tok={summ['mean_out_tok']:.0f}  W={summ['serve_mean_w'] or 0:.0f}  "
          f"J/req={summ['j_per_request']:.0f}  tok/s={summ['tokens_per_s_serve']:.0f}  "
          f"p95 lat={summ['latency_p95_s'] or 0:.1f}s  drain={summ['drain_s']:.0f}s  "
          f"contam={summ['contaminated_frac']:.2f}")
    return summ


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--download_dir", default=".", help="HF cache holding the base model")
    ap.add_argument("--prompts_cache", default="results/grid/prompts.json")
    ap.add_argument("--adapters", nargs="+", required=True,
                    help="name=dir pairs; name 'base' with dir '-' serves the base model")
    ap.add_argument("--rates", nargs="+", type=float, default=[0.0, 0.01, 0.05, 0.1])
    ap.add_argument("--mode", choices=["open", "closed"], default="open")
    ap.add_argument("--rate", type=float, default=1.0, help="open loop: mean arrivals per second")
    ap.add_argument("--concurrency", type=int, default=32, help="closed loop: requests in flight")
    ap.add_argument("--n_requests", type=int, default=100000, help="closed loop: request budget")
    ap.add_argument("--duration", type=float, default=600.0, help="seconds of admission per segment")
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--max_num_seqs", type=int, default=64)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    ap.add_argument("--idle_s", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="results/grid/serving")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import EngineArgs, LLMEngine
    from vllm.lora.request import LoRARequest

    with open(args.prompts_cache) as f:
        args.prompt_texts = json.load(f)["raw"]
    adapters = [a.split("=", 1) for a in args.adapters]

    args.download_dir = os.path.abspath(args.download_dir)   # vLLM takes dirname() of it for a lock dir
    eargs = EngineArgs(model=args.model, download_dir=args.download_dir, dtype="bfloat16",
                       enable_lora=any(d != "-" for _, d in adapters), max_lora_rank=8, max_loras=1,
                       max_num_seqs=args.max_num_seqs, max_model_len=4096,
                       gpu_memory_utilization=args.gpu_memory_utilization, seed=args.seed,
                       enable_prefix_caching=False)
    engine = LLMEngine.from_engine_args(eargs)
    tok = AutoTokenizer.from_pretrained(args.model, cache_dir=args.download_dir)

    os.makedirs(args.out_dir, exist_ok=True)
    allsum = []
    for i, (name, d) in enumerate(adapters):
        lora = None if d == "-" else LoRARequest(name, i + 1, os.path.abspath(d))
        for frac in args.rates:
            out = os.path.join(args.out_dir, f"{name}_r{frac:g}")
            allsum.append(run_segment(engine, tok, args, name, lora, frac, out))
            with open(os.path.join(args.out_dir, "all_summaries.json"), "w") as f:
                json.dump(allsum, f, indent=2)


if __name__ == "__main__":
    main()
