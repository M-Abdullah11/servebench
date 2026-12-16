"""Append-only CSV helpers so a Colab disconnect never loses finished runs."""

from __future__ import annotations

import csv
from pathlib import Path


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    if not new_file:
        with path.open(newline="") as f:
            header = next(csv.reader(f), None)
        if header and set(row) - set(header):
            # Columns changed (e.g. a newer version of the code): rewrite with the union.
            import pandas as pd

            df = pd.concat([pd.read_csv(path), pd.DataFrame([row])], ignore_index=True)
            df.to_csv(path, index=False)
            return
        fieldnames = header
    else:
        fieldnames = list(row)
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if new_file:
            w.writeheader()
        w.writerow(row)


def completed_keys(path: Path, key_cols: list[str]) -> set[tuple]:
    """Keys of rows that finished with status 'ok' (used to resume a sweep)."""
    if not path.exists():
        return set()
    import pandas as pd

    df = pd.read_csv(path)
    if "status" in df:
        df = df[df["status"] == "ok"]
    return {tuple(str(v) for v in r) for r in df[key_cols].itertuples(index=False)}
