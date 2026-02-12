from __future__ import annotations

import math
from typing import Iterable

from .parser import DLTRecord


LEVEL_MAP = {
    "TRACE": 0,
    "DEBUG": 1,
    "INFO": 2,
    "WARN": 3,
    "ERROR": 4,
    "FATAL": 5,
}


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for c in text:
        counts[c] = counts.get(c, 0) + 1
    total = len(text)
    return -sum((n / total) * math.log2(n / total) for n in counts.values())


def extract_feature_rows(records: Iterable[DLTRecord]) -> list[dict]:
    """Turn parsed records into model-ready dict rows.

    Includes numeric features + categorical keys + raw message text.
    """
    rows: list[dict] = []
    for r in records:
        msg = r.message or ""
        alnum = [c for c in msg if c.isalnum()]
        digits = [c for c in alnum if c.isdigit()]

        rows.append(
            {
                "timestamp": r.timestamp or "",
                "ecu": r.ecu,
                "app": r.app,
                "context": r.context,
                "level": r.level,
                "level_num": LEVEL_MAP.get(r.level, 2),
                "msg_len": len(msg),
                "digit_ratio": (len(digits) / len(alnum)) if alnum else 0.0,
                "upper_ratio": (sum(c.isupper() for c in msg) / len(msg)) if msg else 0.0,
                "entropy": _entropy(msg),
                "message": msg,
            }
        )

    return rows
