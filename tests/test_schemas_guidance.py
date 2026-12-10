"""Schemas in code equal the published files; every emitted code has wording; every result
carries a valid guidance block."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from aiaudiokit.errors import ERROR_CODES
from aiaudiokit.guidance import KINDS, WORDING, codes_of_kind, validate_guidance

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "aiaudiokit"


def test_published_schema_files_equal_code() -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "export_schemas", ROOT / "tools" / "export_schemas.py"
    )
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name, schema in mod.SCHEMAS.items():
        published = (ROOT / "docs" / name).read_text(encoding="utf-8")
        assert published == mod.render(schema), f"docs/{name} is stale: run tools/export_schemas.py"
        assert json.loads(published)["$schema"].startswith("https://json-schema.org/draft/2020-12")


_CODE = re.compile(r'"((?:quality|input|dataset|qa|records|transcribe|report)\.[a-z_.]+)"')
_NOT_CODES = {"records.csv"}


def test_every_emitted_code_has_wording() -> None:
    found: set[str] = set()
    for path in PACKAGE.rglob("*.py"):
        found |= set(_CODE.findall(path.read_text(encoding="utf-8")))
    found -= _NOT_CODES | set(ERROR_CODES)  # error codes are not result codes
    missing = sorted(c for c in found if c not in WORDING)
    assert not missing, missing
    for code in ("qa.max_clips", "qa.max_pair_checks", "qa.max_listed"):  # built as f"qa.{x}"
        assert code in WORDING


def test_wording_table_shape() -> None:
    for code, w in WORDING.items():
        assert w.kind in KINDS, code
        assert w.meaning, code
        if w.kind in ("finding", "caveat", "summary"):
            assert w.text, code
        else:
            assert w.next_step, code
    assert codes_of_kind("summary") == tuple(sorted(c for c in WORDING if c.endswith(".summary")))


@pytest.mark.parametrize(
    "bad", [None, [], {"summary": 1, "caveats": [], "next_steps": []}, {"summary": ""}]
)
def test_validate_guidance_rejects(bad: object) -> None:
    assert validate_guidance(bad)
