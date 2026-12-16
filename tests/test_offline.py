"""Tests that run without a GPU: scoring, stats, CSV resume logic and plotting.

The numbers below are SYNTHETIC test fixtures, only used to check that the code
runs. Real results come from the Colab notebook.
"""

import math

import pandas as pd

from servebench import plots
from servebench.config import VARIANTS, get_variant
from servebench.metrics import summarize_latencies
from servebench.quality import extract_letter, extract_number, normalize_number, score
from servebench.results_io import append_row, completed_keys


def test_scoring():
    assert extract_letter("The answer is C.") == "C"
    assert extract_letter("B") == "B"
    assert extract_letter("(D) because plants need light") == "D"
    assert extract_number("... so 3 + 4 = 7. The answer is 7.") == "7"
    assert extract_number("The answer is $1,250.") == "1250"
    assert normalize_number(" 18 ") == "18"
    assert normalize_number("2.50") == "2.5"
    assert score("gsm8k", "We get 42 apples. The answer is 42", "42")
    assert not score("arc", "I am not sure", "A")


def test_latency_summary():
    s = summarize_latencies([0.1] * 95 + [1.0] * 5)
    assert math.isclose(s["latency_p50_ms"], 100.0)
    assert s["latency_p95_ms"] >= 100.0
    assert math.isnan(summarize_latencies([], "ttft")["ttft_p50_ms"])


def test_variants():
    assert get_variant("vllm", "awq4").bits == 4
    assert all(v.engine in {"hf", "vllm"} for v in VARIANTS.values())


def test_resume(tmp_path):
    p = tmp_path / "speed.csv"
    append_row(p, {"engine": "hf", "quant": "fp16", "batch_size": 8, "status": "ok"})
    append_row(p, {"engine": "hf", "quant": "bnb8", "batch_size": 8, "status": "failed"})
    append_row(p, {"engine": "vllm", "quant": "fp16", "batch_size": 8, "status": "ok", "extra": 1})
    done = completed_keys(p, ["engine", "quant", "batch_size"])
    assert done == {("hf", "fp16", "8"), ("vllm", "fp16", "8")}
    assert "extra" in pd.read_csv(p).columns


def _fake_results(d):
    rows = []
    for key, v in VARIANTS.items():
        for bs in (1, 8, 32):
            base = 20 if v.engine == "hf" else 40
            rows.append({"timestamp": "2026-01-01T00:00:00", "gpu": "TEST", "engine": v.engine,
                         "quant": v.quant, "bits": v.bits, "batch_size": bs, "num_prompts": 200,
                         "max_new_tokens": 128, "status": "ok", "throughput_tok_s": base * bs ** 0.8,
                         "latency_p50_ms": 1000 + bs * 30, "latency_p95_ms": 1200 + bs * 40,
                         "ttft_p50_ms": 50 if v.engine == "vllm" else float("nan"),
                         "weights_mib": 3000 * v.bits / 16, "peak_gpu_mem_mib": 5000 + bs * 10})
    pd.DataFrame(rows).to_csv(d / "speed.csv", index=False)
    q = []
    for key, v in VARIANTS.items():
        for task in ("arc", "gsm8k"):
            q.append({"timestamp": "2026-01-01T00:00:00", "engine": v.engine, "quant": v.quant,
                      "bits": v.bits, "task": task, "n": 100, "accuracy": 0.5 + v.bits / 100,
                      "status": "ok"})
    pd.DataFrame(q).to_csv(d / "quality.csv", index=False)


def test_plots(tmp_path, monkeypatch):
    _fake_results(tmp_path)
    monkeypatch.setattr("sys.argv", ["plots", "--results-dir", str(tmp_path)])
    plots.main()
    for name in ("throughput", "latency_p95", "memory", "quality"):
        assert (tmp_path / "figures" / f"{name}.png").stat().st_size > 10_000
    assert "vLLM / HF throughput" in (tmp_path / "summary.md").read_text()
