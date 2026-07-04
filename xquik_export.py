from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


TEXT_FIELDS = ("tweet", "text", "full_text", "content", "body")
LIST_FIELDS = ("data", "tweets", "results", "items")


def _json_rows(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]

    if isinstance(payload, dict):
        for key in LIST_FIELDS:
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]

    raise ValueError("Xquik export must contain a list of result objects.")


def _text_value(item: dict[str, Any]) -> str:
    for field in TEXT_FIELDS:
        value = item.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _normalize(item: dict[str, Any]) -> dict[str, str]:
    text = _text_value(item)
    if not text:
        return {}

    row = {"tweet": text}
    sentiment = item.get("sentiment") or item.get("label")
    if isinstance(sentiment, str) and sentiment.strip():
        row["sentiment"] = sentiment.strip().lower()
    return row


def load_xquik_rows(path: str | Path) -> list[dict[str, str]]:
    export_path = Path(path)
    if not export_path.exists():
        raise FileNotFoundError(f"Xquik export not found: {export_path}")

    suffix = export_path.suffix.lower()
    if suffix == ".json":
        items = _json_rows(json.loads(export_path.read_text(encoding="utf-8")))
    elif suffix == ".jsonl":
        items = [json.loads(line) for line in export_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    elif suffix == ".csv":
        with export_path.open(encoding="utf-8", newline="") as file:
            items = list(csv.DictReader(file))
    else:
        raise ValueError("Xquik export must be a JSON, JSONL, or CSV file.")

    rows = [row for item in items if isinstance(item, dict) for row in [_normalize(item)] if row]
    if not rows:
        raise ValueError("Xquik export does not contain any rows with tweet text.")
    return rows
