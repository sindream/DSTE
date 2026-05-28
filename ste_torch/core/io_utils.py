from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


Row = dict[str, float | int | str]


def write_rows(path: Path, rows: list[Row]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def checkpoint_args(checkpoint: dict[str, Any]) -> dict[str, Any]:
    value = checkpoint.get("args", {})
    return value if isinstance(value, dict) else {}
