"""The fixed prompt set used by every speed run.

We sample 200 single-turn instructions from the public Dolly-15k dataset
(databricks/databricks-dolly-15k, CC BY-SA 3.0) once, with a fixed seed, and
save them to data/prompts.jsonl. Every engine and precision then sees exactly
the same prompts in the same order, so differences come from the serving
setup, not from the workload.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

PROMPTS_PATH = Path(__file__).resolve().parent.parent / "data" / "prompts.jsonl"
SEED = 0
POOL_CATEGORIES = {"open_qa", "general_qa", "brainstorming", "creative_writing", "classification"}


def build_prompt_file(n: int = 200, path: Path = PROMPTS_PATH, seed: int = SEED) -> Path:
    """Download Dolly-15k and write a deterministic sample of n prompts."""
    from datasets import load_dataset  # imported lazily: only needed once

    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    pool = [
        row["instruction"].strip()
        for row in ds
        if row["category"] in POOL_CATEGORIES
        and not row["context"].strip()          # self-contained prompts only
        and 20 <= len(row["instruction"]) <= 400
    ]
    pool = sorted(set(pool))                    # dedupe + stable order before sampling
    rng = random.Random(seed)
    chosen = rng.sample(pool, n)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for i, text in enumerate(chosen):
            f.write(json.dumps({"id": i, "prompt": text}, ensure_ascii=False) + "\n")
    return path


def load_prompts(n: int | None = None, path: Path = PROMPTS_PATH) -> list[str]:
    """Return the first n prompts, building the prompt file on first use."""
    if not path.exists():
        build_prompt_file(path=path)
    with path.open(encoding="utf-8") as f:
        prompts = [json.loads(line)["prompt"] for line in f if line.strip()]
    if n is not None:
        if n > len(prompts):
            raise ValueError(f"Asked for {n} prompts but {path} has only {len(prompts)}")
        prompts = prompts[:n]
    return prompts


if __name__ == "__main__":
    p = build_prompt_file()
    print(f"Wrote {p}")
