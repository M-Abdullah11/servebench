"""Run the whole sweep, one fresh process per configuration, resuming where it left off.

    python -m servebench.run_all                       # full speed + quality sweep
    python -m servebench.run_all --quick               # 5-minute smoke test
    python -m servebench.run_all --only speed --variants vllm-fp16,hf-fp16

Finished configurations (status 'ok' in the CSV) are skipped, so if Colab
disconnects you just run the same cell again.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from .config import DEFAULT_BATCH_SIZES, DEFAULT_MAX_NEW_TOKENS, DEFAULT_NUM_PROMPTS, VARIANTS
from .results_io import completed_keys


def _run(cmd: list[str], timeout_s: int) -> bool:
    print("\n$ " + " ".join(cmd), flush=True)
    t0 = time.time()
    try:
        ok = subprocess.run(cmd, timeout=timeout_s).returncode == 0
    except subprocess.TimeoutExpired:
        print(f"[timeout] after {timeout_s}s", flush=True)
        ok = False
    print(f"    ({time.time() - t0:.0f}s)", flush=True)
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default=None, help="comma list, e.g. hf-fp16,vllm-awq4 (default: all)")
    ap.add_argument("--batch-sizes", default=None, help="comma list (default: 1,8,32)")
    ap.add_argument("--num-prompts", type=int, default=DEFAULT_NUM_PROMPTS)
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    ap.add_argument("--quality-n", type=int, default=100)
    ap.add_argument("--quality-tasks", default="arc,gsm8k")
    ap.add_argument("--only", choices=["speed", "quality"], default=None)
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--timeout-min", type=int, default=90, help="per configuration")
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: 2 variants, 16 prompts, 32 tokens, 10 questions; writes to results/quick/")
    a = ap.parse_args()

    if a.quick:
        a.variants = a.variants or "hf-fp16,vllm-fp16"
        a.batch_sizes = a.batch_sizes or "1,8"
        a.num_prompts, a.max_new_tokens, a.quality_n = 16, 32, 10
        a.results_dir = a.results_dir / "quick"
    a.variants = a.variants or ",".join(VARIANTS)
    a.batch_sizes = a.batch_sizes or ",".join(map(str, DEFAULT_BATCH_SIZES))

    variants = [v.strip() for v in a.variants.split(",") if v.strip()]
    for v in variants:
        if v not in VARIANTS:
            raise SystemExit(f"Unknown variant {v}. Valid: {', '.join(VARIANTS)}")
    batch_sizes = [int(b) for b in a.batch_sizes.split(",")]
    speed_csv, quality_csv = a.results_dir / "speed.csv", a.results_dir / "quality.csv"
    py = sys.executable
    failures = []

    if a.only in (None, "speed"):
        done = completed_keys(speed_csv, ["engine", "quant", "batch_size", "num_prompts", "max_new_tokens"])
        for key in variants:
            v = VARIANTS[key]
            for bs in batch_sizes:
                if (v.engine, v.quant, str(bs), str(a.num_prompts), str(a.max_new_tokens)) in done:
                    print(f"[skip] {key} bs={bs} already done")
                    continue
                ok = _run([py, "-m", "servebench.bench", "--engine", v.engine, "--quant", v.quant,
                           "--batch-size", str(bs), "--num-prompts", str(a.num_prompts),
                           "--max-new-tokens", str(a.max_new_tokens), "--out", str(speed_csv)],
                          a.timeout_min * 60)
                if not ok:
                    failures.append(f"speed {key} bs={bs}")

    if a.only in (None, "quality"):
        done = completed_keys(quality_csv, ["engine", "quant", "task", "n"])
        tasks = [t.strip() for t in a.quality_tasks.split(",") if t.strip()]
        for key in variants:
            v = VARIANTS[key]
            todo = [t for t in tasks if (v.engine, v.quant, t, str(a.quality_n)) not in done]
            if not todo:
                print(f"[skip] quality {key} already done")
                continue
            ok = _run([py, "-m", "servebench.quality", "--engine", v.engine, "--quant", v.quant,
                       "--tasks", ",".join(todo), "--n", str(a.quality_n), "--out", str(quality_csv)],
                      a.timeout_min * 60)
            if not ok:
                failures.append(f"quality {key}")

    print("\n=== sweep finished ===")
    if failures:
        print("Failed (see results/logs and the 'error' column):\n  " + "\n  ".join(failures))
    else:
        print("All configurations finished.")


if __name__ == "__main__":
    main()
