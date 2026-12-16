"""How much accuracy does quantization cost? Score each variant on public QA sets.

Tasks (100 questions each by default, same questions for every variant):
  arc    ARC-Challenge (allenai/ai2_arc), grade-school science, multiple choice.
         Scored by the answer letter.
  gsm8k  GSM8K (openai/gsm8k), grade-school math word problems.
         Scored by exact match of the final number.

Greedy decoding (temperature 0), zero-shot, chat template applied.

    python -m servebench.quality --engine vllm --quant awq4 --tasks arc,gsm8k
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import re
import traceback
from pathlib import Path

from .config import get_variant
from .engines import make_engine
from .metrics import gpu_name
from .results_io import append_row

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SEED = 0

TASK_MAX_TOKENS = {"arc": 16, "gsm8k": 512}


# ---------------------------------------------------------------- datasets
def _build_arc(n: int) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    idx = random.Random(SEED).sample(range(len(ds)), n)
    items = []
    for i in idx:
        row = ds[i]
        labels, texts = row["choices"]["label"], row["choices"]["text"]
        letters = "ABCDE"[: len(labels)]  # some items use 1-4 instead of A-D: normalise
        options = "\n".join(f"{l}. {t}" for l, t in zip(letters, texts))
        prompt = (f"{row['question']}\n\n{options}\n\n"
                  "Answer with the letter of the correct option only.")
        gold = letters[labels.index(row["answerKey"])]
        items.append({"id": row["id"], "prompt": prompt, "gold": gold})
    return items


def _build_gsm8k(n: int) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    idx = random.Random(SEED).sample(range(len(ds)), n)
    items = []
    for i in idx:
        row = ds[i]
        prompt = (f"{row['question']}\n\nSolve the problem step by step. "
                  "End your reply with: The answer is <number>.")
        gold = normalize_number(row["answer"].split("####")[-1])
        items.append({"id": f"gsm8k-{i}", "prompt": prompt, "gold": gold})
    return items


BUILDERS = {"arc": _build_arc, "gsm8k": _build_gsm8k}


def load_task(task: str, n: int) -> list[dict]:
    """Load the frozen question set for a task, building it on first use."""
    path = DATA_DIR / f"quality_{task}_{n}.jsonl"
    if not path.exists():
        items = BUILDERS[task](n)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8")
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


# ---------------------------------------------------------------- scoring
def normalize_number(s: str) -> str:
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        f = float(s)
    except ValueError:
        return s
    return str(int(f)) if f == int(f) else str(f)


def extract_letter(text: str) -> str | None:
    text = text.strip()
    m = re.search(r"(?:answer|option)\s*(?:is|:)?\s*\(?([A-E])\b", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.search(r"\b([A-E])\b", text)
    return m.group(1) if m else None


def extract_number(text: str) -> str | None:
    m = re.search(r"answer is\s*:?\s*\$?\s*(-?[\d,]*\.?\d+)", text, re.IGNORECASE)
    if m:
        return normalize_number(m.group(1))
    nums = re.findall(r"-?[\d,]*\.?\d+", text)
    return normalize_number(nums[-1]) if nums else None


def score(task: str, output: str, gold: str) -> bool:
    pred = extract_letter(output) if task == "arc" else extract_number(output)
    return pred is not None and pred == gold


# ---------------------------------------------------------------- runner
def run(engine: str, quant: str, tasks: list[str], n: int, out: Path, port: int = 8000) -> list[dict]:
    variant = get_variant(engine, quant)
    rows = []
    eng = None
    try:
        kwargs = {"port": port, "log_dir": out.parent / "logs"} if engine == "vllm" else {}
        eng = make_engine(variant, **kwargs)
        for task in tasks:
            items = load_task(task, n)
            outputs = eng.generate([it["prompt"] for it in items], max_new_tokens=TASK_MAX_TOKENS[task])
            correct = [score(task, o, it["gold"]) for o, it in zip(outputs, items)]

            # Keep every answer so mistakes can be inspected by hand.
            detail = out.parent / "quality_outputs" / f"{variant.key}_{task}.jsonl"
            detail.parent.mkdir(parents=True, exist_ok=True)
            with detail.open("w", encoding="utf-8") as f:
                for it, o, c in zip(items, outputs, correct):
                    f.write(json.dumps({**it, "output": o, "correct": c}, ensure_ascii=False) + "\n")

            row = {
                "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                "gpu": gpu_name(), "engine": engine, "quant": quant, "bits": variant.bits,
                "method": variant.method, "model": variant.model_id, "task": task,
                "n": len(items), "correct": sum(correct), "accuracy": sum(correct) / len(items),
                "status": "ok", "error": "",
            }
            append_row(out, row)
            rows.append(row)
            print(f"[ok] {variant.key} {task}: {row['correct']}/{row['n']} = {row['accuracy']:.1%}")
    except Exception as e:
        traceback.print_exc()
        done = {r["task"] for r in rows}
        for task in tasks:
            if task not in done:
                append_row(out, {"timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                                 "gpu": gpu_name(), "engine": engine, "quant": quant,
                                 "bits": variant.bits, "method": variant.method,
                                 "model": variant.model_id, "task": task, "n": n,
                                 "status": "failed", "error": f"{type(e).__name__}: {e}"[:500]})
        raise SystemExit(1)
    finally:
        if eng is not None:
            eng.close()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True, choices=["hf", "vllm"])
    ap.add_argument("--quant", required=True)
    ap.add_argument("--tasks", default="arc,gsm8k")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", type=Path, default=Path("results/quality.csv"))
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    run(a.engine, a.quant, [t.strip() for t in a.tasks.split(",") if t.strip()], a.n, a.out, a.port)


if __name__ == "__main__":
    main()
