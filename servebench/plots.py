"""Turn results/speed.csv and results/quality.csv into charts and a Markdown summary.

    python -m servebench.plots --results-dir results

Writes results/figures/*.png and results/summary.md (tables to paste into the README).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# Colour follows the entity (engine + method), never its rank.
COLORS = {
    "hf": "#257de0",          # blue: Transformers generate()
    "vllm": "#f47230",        # orange: vLLM with fp16 / pre-quantized GPTQ / AWQ
    "vllm-bnb": "#00a888",    # aqua: vLLM with in-flight bitsandbytes
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LABELS = {
    "hf-fp16": "HF fp16", "hf-bnb8": "HF bnb int8", "hf-bnb4": "HF bnb nf4",
    "vllm-fp16": "vLLM fp16", "vllm-gptq8": "vLLM GPTQ int8",
    "vllm-awq4": "vLLM AWQ int4", "vllm-bnb4": "vLLM bnb nf4",
}
BIT_TITLES = {16: "16-bit (fp16)", 8: "8-bit", 4: "4-bit"}


def _color(key: str) -> str:
    if key == "vllm-bnb4":
        return COLORS["vllm-bnb"]
    return COLORS[key.split("-")[0]]


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _load(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "status" in df:
        df = df[df["status"] == "ok"].copy()
    if df.empty:
        return df
    df["key"] = df["engine"] + "-" + df["quant"]
    # If a configuration was run more than once, keep the latest run.
    subset = [c for c in ("key", "batch_size", "num_prompts", "max_new_tokens", "task") if c in df]
    return df.sort_values("timestamp").drop_duplicates(subset=subset, keep="last")


def _main_speed_setting(speed: pd.DataFrame) -> pd.DataFrame:
    """Use only the most common (num_prompts, max_new_tokens) setting so runs are comparable."""
    setting = speed.groupby(["num_prompts", "max_new_tokens"]).size().idxmax()
    return speed[(speed.num_prompts == setting[0]) & (speed.max_new_tokens == setting[1])]


def plot_speed_metric(speed: pd.DataFrame, metric: str, ylabel: str, title: str, out: Path,
                      logy: bool = False) -> None:
    bits_present = [b for b in (16, 8, 4) if b in set(speed.bits)]
    fig, axes = plt.subplots(1, len(bits_present), figsize=(4.2 * len(bits_present), 3.8),
                             sharey=True, squeeze=False)
    batch_sizes = sorted(speed.batch_size.unique())
    for ax, bits in zip(axes[0], bits_present):
        sub = speed[speed.bits == bits]
        for key, g in sub.groupby("key"):
            g = g.sort_values("batch_size")
            ax.plot(g.batch_size, g[metric], color=_color(key), linewidth=2,
                    marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5,
                    label=LABELS.get(key, key))
            last = g.iloc[-1]
            ax.annotate(f"{last[metric]:,.0f}", (last.batch_size, last[metric]),
                        textcoords="offset points", xytext=(6, 0), va="center", fontsize=8, color=INK)
        ax.set_xscale("log", base=2)
        ax.set_xticks(batch_sizes, [str(b) for b in batch_sizes])
        ax.minorticks_off()
        if logy:
            ax.set_yscale("log")
        ax.set_title(BIT_TITLES.get(bits, f"{bits}-bit"), fontsize=10, color=INK)
        ax.set_xlabel("concurrent requests (batch size)", fontsize=9, color=INK2)
        ax.legend(frameon=False, fontsize=8, loc="best")
        _style(ax)
    axes[0][0].set_ylabel(ylabel, fontsize=9, color=INK2)
    fig.suptitle(title, fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_memory(speed: pd.DataFrame, out: Path) -> None:
    order = [k for k in LABELS if k in set(speed.key)]
    weights = speed.groupby("key")["weights_mib"].max().reindex(order)
    max_bs = speed.batch_size.max()
    peak = speed[speed.batch_size == max_bs].set_index("key")["peak_gpu_mem_mib"].reindex(order)

    fig, axes = plt.subplots(1, 2, figsize=(10, 0.5 * len(order) + 1.6), sharey=True)
    for ax, series, title in (
        (axes[0], weights, "Model weights in GPU memory"),
        (axes[1], peak, f"Peak GPU memory used, batch size {max_bs}"),
    ):
        y = range(len(order))
        ax.barh(list(y), series.values, color=[_color(k) for k in order], height=0.6)
        for yi, v in zip(y, series.values):
            if pd.notna(v):
                ax.text(v, yi, f"  {v:,.0f}", va="center", fontsize=8, color=INK)
        ax.set_yticks(list(y), [LABELS[k] for k in order])
        ax.invert_yaxis()
        ax.set_xlabel("MiB", fontsize=9, color=INK2)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        _style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
    fig.text(0.01, 0.01, "vLLM reserves a fixed share of GPU memory for its KV cache up front, "
             "so its peak reflects that reservation, not need.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_quality(quality: pd.DataFrame, out: Path) -> None:
    """Dot plot: one row per variant, accuracy on x, one panel per task."""
    tasks = sorted(quality.task.unique())
    order = [k for k in LABELS if k in set(quality.key)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.6 * len(tasks), 0.45 * len(order) + 1.6),
                             sharey=True, squeeze=False)
    for ax, task in zip(axes[0], tasks):
        sub = quality[quality.task == task].set_index("key").reindex(order)
        y = list(range(len(order)))
        ax.hlines(y, 0, (sub.accuracy * 100).fillna(0), color=GRID, linewidth=1)
        for yi, k in zip(y, order):
            acc = sub.loc[k, "accuracy"]
            if pd.isna(acc):
                continue
            ax.scatter(acc * 100, yi, s=70, color=_color(k), edgecolor="white", linewidth=1.5, zorder=3)
            ax.annotate(f"{acc * 100:.0f}%", (acc * 100, yi), textcoords="offset points",
                        xytext=(8, 0), va="center", fontsize=8, color=INK)
        ax.set_yticks(y, [LABELS[k] for k in order])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("accuracy (%)", fontsize=9, color=INK2)
        n = int(sub.n.dropna().iloc[0])
        ax.set_title({"arc": "ARC-Challenge", "gsm8k": "GSM8K"}.get(task, task) + f" (n={n})",
                     fontsize=10, color=INK, loc="left")
        _style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.suptitle("Accuracy after quantization", fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- markdown summary
def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def _fmt(v, nd=0):
    return "n/a" if pd.isna(v) else f"{v:,.{nd}f}"


def write_summary(speed: pd.DataFrame, quality: pd.DataFrame, out: Path) -> None:
    parts = ["# ServeBench results summary", "",
             "_Generated by `python -m servebench.plots` from the CSVs in this folder._", ""]
    if not speed.empty:
        gpu = speed.gpu.iloc[0]
        parts += [f"GPU: **{gpu}**, prompts per run: **{int(speed.num_prompts.iloc[0])}**, "
                  f"output tokens per request: **{int(speed.max_new_tokens.iloc[0])}**", "",
                  "## Speed and memory", ""]
        rows = []
        order = {k: i for i, k in enumerate(LABELS)}
        for r in speed.sort_values(by=["key", "batch_size"], key=lambda s: s.map(order) if s.name == "key" else s).itertuples():
            rows.append({"variant": LABELS.get(r.key, r.key), "batch": r.batch_size,
                         "throughput (tok/s)": _fmt(r.throughput_tok_s, 1),
                         "p50 latency (ms)": _fmt(r.latency_p50_ms), "p95 latency (ms)": _fmt(r.latency_p95_ms),
                         "p50 TTFT (ms)": _fmt(r.ttft_p50_ms),
                         "weights (MiB)": _fmt(r.weights_mib), "peak GPU mem (MiB)": _fmt(r.peak_gpu_mem_mib)})
        parts += [_md_table(pd.DataFrame(rows)), ""]

        # Headline ratios, computed from the data (never typed by hand).
        piv = speed.pivot_table(index="batch_size", columns="key", values="throughput_tok_s")
        lines = []
        for bs in piv.index:
            if {"hf-fp16", "vllm-fp16"} <= set(piv.columns) and pd.notna(piv.loc[bs, ["hf-fp16", "vllm-fp16"]]).all():
                lines.append(f"- fp16, batch {bs}: vLLM / HF throughput = "
                             f"**{piv.loc[bs, 'vllm-fp16'] / piv.loc[bs, 'hf-fp16']:.2f}x**")
        for key in piv.columns:
            col = piv[key].dropna()
            if len(col) > 1:
                lines.append(f"- {LABELS.get(key, key)}: batch {col.index.max()} vs batch {col.index.min()} "
                             f"throughput = **{col.iloc[-1] / col.iloc[0]:.1f}x**")
        if lines:
            parts += ["### Computed ratios", "", *lines, ""]

    if not quality.empty:
        piv = quality.pivot_table(index="key", columns="task", values="accuracy")
        order = [k for k in LABELS if k in piv.index]
        rows = []
        for k in order:
            row = {"variant": LABELS[k]}
            for t in piv.columns:
                row[f"{t} accuracy"] = _fmt(piv.loc[k, t] * 100, 0) + "%"
            rows.append(row)
        n = int(quality.n.iloc[0])
        parts += [f"## Quality (n={n} questions per task, greedy, zero-shot)", "", _md_table(pd.DataFrame(rows)), ""]
        if n <= 100:
            parts += [f"Note: with n={n}, one question is {100 / n:.0f} percentage points; differences of a few "
                      "points between variants are within noise.", ""]
    out.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    a = ap.parse_args()
    figs = a.results_dir / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    speed = _load(a.results_dir / "speed.csv")
    quality = _load(a.results_dir / "quality.csv")
    if not speed.empty:
        speed = _main_speed_setting(speed)
        plot_speed_metric(speed, "throughput_tok_s", "generated tokens / second",
                          "Throughput: higher is better", figs / "throughput.png")
        plot_speed_metric(speed, "latency_p95_ms", "p95 request latency (ms, log scale)",
                          "Tail latency: lower is better", figs / "latency_p95.png", logy=True)
        plot_memory(speed, figs / "memory.png")
    if not quality.empty:
        plot_quality(quality, figs / "quality.png")
    write_summary(speed, quality, a.results_dir / "summary.md")
    print(f"Wrote figures to {figs} and {a.results_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
