from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import re
from typing import Iterable, Optional


LEVELS = {"TRACE", "DEBUG", "INFO", "WARN", "WARNING", "ERROR", "FATAL"}


@dataclass(slots=True)
class DLTRecord:
    raw: str
    timestamp: Optional[str]
    ecu: str
    app: str
    context: str
    level: str
    message: str
    payload: str


ISO_PREFIX = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[\.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\s+"
)
BRACKET_TOKEN = re.compile(r"\[(?P<name>[^\]]+)\]")
KV_TOKEN = re.compile(r"(?P<k>ECU|APP|CTX|LEVEL)=(?P<v>[^\s]+)")


def _normalize_ts(value: str) -> str:
    value = value.replace(",", ".")
    try:
        if value.endswith("Z"):
            dt = datetime.fromisoformat(value[:-1])
        else:
            dt = datetime.fromisoformat(value)
        return dt.isoformat()
    except ValueError:
        return value


def parse_dlt_line(line: str) -> DLTRecord:
    """Parse one DLT-like line into normalized record fields.

    Supports flexible formats such as:
    - 2026-02-12T12:00:00.100 ECU1 APP1 CTX1 INFO Message...
    - 2026-02-12 12:00:00,100 [ECU1] [APP1] [CTX1] [ERROR] Message...
    - ... ECU=ECU1 APP=APP1 CTX=CTX1 LEVEL=WARN Message...
    """
    raw = line.rstrip("\n")
    working = raw.strip()

    timestamp: Optional[str] = None
    m = ISO_PREFIX.match(working)
    if m:
        timestamp = _normalize_ts(m.group("ts"))
        working = working[m.end() :].strip()

    ecu = app = context = "UNKNOWN"
    level = "INFO"

    bracket_values = [x.group("name") for x in BRACKET_TOKEN.finditer(working)]
    if bracket_values:
        if len(bracket_values) >= 1:
            ecu = bracket_values[0]
        if len(bracket_values) >= 2:
            app = bracket_values[1]
        if len(bracket_values) >= 3:
            context = bracket_values[2]
        if len(bracket_values) >= 4 and bracket_values[3].upper() in LEVELS:
            level = "WARN" if bracket_values[3].upper() == "WARNING" else bracket_values[3].upper()
        working = BRACKET_TOKEN.sub("", working).strip()

    kv_seen: dict[str, str] = {}
    for token in KV_TOKEN.finditer(working):
        kv_seen[token.group("k")] = token.group("v")
    if kv_seen:
        ecu = kv_seen.get("ECU", ecu)
        app = kv_seen.get("APP", app)
        context = kv_seen.get("CTX", context)
        if "LEVEL" in kv_seen:
            lv = kv_seen["LEVEL"].upper()
            level = "WARN" if lv == "WARNING" else lv
        working = KV_TOKEN.sub("", working).strip()

    parts = working.split()
    if parts:
        if ecu == "UNKNOWN" and len(parts) >= 1 and parts[0].isupper() and len(parts[0]) <= 8:
            ecu = parts.pop(0)
        if app == "UNKNOWN" and len(parts) >= 1 and parts[0].isupper() and len(parts[0]) <= 8:
            app = parts.pop(0)
        if context == "UNKNOWN" and len(parts) >= 1 and parts[0].isupper() and len(parts[0]) <= 8:
            context = parts.pop(0)
        if len(parts) >= 1 and parts[0].upper() in LEVELS:
            lv = parts.pop(0).upper()
            level = "WARN" if lv == "WARNING" else lv

    message = " ".join(parts).strip() if parts else working
    payload = message

    return DLTRecord(
        raw=raw,
        timestamp=timestamp,
        ecu=ecu,
        app=app,
        context=context,
        level=level if level in {"TRACE", "DEBUG", "INFO", "WARN", "ERROR", "FATAL"} else "INFO",
        message=message,
        payload=payload,
    )


def parse_dlt_lines(lines: Iterable[str]) -> list[DLTRecord]:
    return [parse_dlt_line(line) for line in lines if line.strip()]


def parse_dlt_file(path: str) -> list[DLTRecord]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return parse_dlt_lines(f)
