#!/usr/bin/env python3
"""Write the JSON Schemas kept in code to docs/*.schema.json (a test keeps them equal)."""

from __future__ import annotations

import json
from pathlib import Path

from aiaudiokit.analyze import REPORT_JSON_SCHEMA
from aiaudiokit.capabilities.types import CAPABILITY_JSON_SCHEMA
from aiaudiokit.dataset import INDEX_JSON_SCHEMA, QA_JSON_SCHEMA, RECORDS_SIDECAR_SCHEMA
from aiaudiokit.transcribe import TRANSCRIPT_JSON_SCHEMA

SCHEMAS = {
    "audio_index.schema.json": INDEX_JSON_SCHEMA,
    "audio_qa.schema.json": QA_JSON_SCHEMA,
    "records.schema.json": RECORDS_SIDECAR_SCHEMA,
    "audio_report.schema.json": REPORT_JSON_SCHEMA,
    "transcript.schema.json": TRANSCRIPT_JSON_SCHEMA,
    "capability.schema.json": CAPABILITY_JSON_SCHEMA,
}


def render(schema: dict[str, object]) -> str:
    return json.dumps(schema, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main() -> int:
    docs = Path(__file__).resolve().parent.parent / "docs"
    for name, schema in SCHEMAS.items():
        (docs / name).write_text(render(schema), encoding="utf-8")
        print(f"wrote docs/{name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
