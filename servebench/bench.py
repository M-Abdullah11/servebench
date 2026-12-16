"""Run ONE speed benchmark (one engine, one precision, one batch size) and append a CSV row.

    python -m servebench.bench --engine vllm --quant awq4 --batch-size 8

Each run is meant to be its own process (run_all.py does this), so GPU memory
from one configuration never leaks into the next measurement.
"""

from __future__ import annotations

import argparse
import datetime as dt
import traceback
from pathlib import Path

from .config import DEFAULT_MAX_NEW_TOKENS, DEFAULT_NUM_PROMPTS, get_variant
from .engines import make_engine
from .metrics import GpuMemorySampler, gpu_name, summarize_latencies
from .prompts import load_prompts
from .results_io import append_row


def run(engine: str, quant: str, batch_size: int, num_prompts: int, max_new_tokens: int,
        out: Path, port: int = 8000) -> dict:
    variant = get_variant(engine, quant)
    row = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "gpu": gpu_name(),
        "engine": engine,
        "quant": quant,
        "bits": variant.bits,
        "method": variant.method,
        "model": variant.model_id,
        "batch_size": batch_size,
        "num_prompts": num_prompts,
        "max_new_tokens": max_new_tokens,
    }
    eng = None
    try:
        prompts = load_prompts(num_prompts)
        with GpuMemorySampler() as mem:
            kwargs = {"port": port, "log_dir": out.parent / "logs"} if engine == "vllm" else {}
            eng = make_engine(variant, **kwargs)
            res = eng.benchmark(prompts, batch_size=batch_size, max_new_tokens=max_new_tokens)
        row.update({
            "status": "ok",
            "total_time_s": res["total_time_s"],
            "gen_tokens": res["gen_tokens"],
            "throughput_tok_s": res["gen_tokens"] / res["total_time_s"],
            "requests_per_s": len(prompts) / res["total_time_s"],
            **summarize_latencies(res["latencies_s"], "latency"),
            **summarize_latencies(res["ttfts_s"], "ttft"),
            "peak_gpu_mem_mib": mem.peak_mib,
            "torch_peak_alloc_mib": res.get("torch_peak_alloc_mib", float("nan")),
            "weights_mib": res.get("weights_mib", float("nan")),
            "kv_cache_mib": res.get("kv_cache_mib", float("nan")),
            "error": "",
        })
    except Exception as e:  # record the failure and keep the sweep going
        traceback.print_exc()
        row.update({"status": "failed", "error": f"{type(e).__name__}: {e}"[:500]})
    finally:
        if eng is not None:
            eng.close()

    append_row(out, row)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True, choices=["hf", "vllm"])
    ap.add_argument("--quant", required=True)
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--num-prompts", type=int, default=DEFAULT_NUM_PROMPTS)
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    ap.add_argument("--out", type=Path, default=Path("results/speed.csv"))
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    row = run(a.engine, a.quant, a.batch_size, a.num_prompts, a.max_new_tokens, a.out, a.port)
    if row["status"] == "ok":
        print(f"[ok] {a.engine}-{a.quant} bs={a.batch_size}: {row['throughput_tok_s']:.1f} tok/s, "
              f"p50 {row['latency_p50_ms']:.0f} ms, p95 {row['latency_p95_ms']:.0f} ms, "
              f"peak {row['peak_gpu_mem_mib']:.0f} MiB")
    else:
        print(f"[failed] {a.engine}-{a.quant} bs={a.batch_size}: {row['error']}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
