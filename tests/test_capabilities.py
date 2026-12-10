"""Capability registry: coverage, gates, schemas, tool export, calls and step chaining."""

from __future__ import annotations

import importlib
import inspect
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from aiaudiokit import InvalidParameterError
from aiaudiokit import capabilities as caps
from aiaudiokit.capabilities.types import CAPABILITY_JSON_SCHEMA
from aiaudiokit.dataset import AudioIndex, AudioQA, AudioRecords

from .synth import speechlike, write_wav

ROOT = Path(__file__).resolve().parent.parent


def _public_functions() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in caps.PUBLIC_MODULES:
        mod = importlib.import_module(name)
        for attr in getattr(mod, "__all__", []):
            obj = getattr(mod, attr)
            if inspect.isfunction(obj):
                out[f"{name}.{attr}"] = obj
    return out


def test_every_public_function_has_an_entry_or_a_reason() -> None:
    covered = {c.call for c in caps.list_capabilities()}
    funcs = _public_functions()
    missing = sorted(
        n for n, f in funcs.items() if f not in covered and n not in caps.NOT_CAPABILITIES
    )
    assert missing == []
    assert sorted(set(caps.NOT_CAPABILITIES) - set(funcs)) == []
    assert all(len(r) > 10 for r in caps.NOT_CAPABILITIES.values())


def test_ids_names_and_schema() -> None:
    ids = [c.id for c in caps.list_capabilities()]
    assert ids == sorted(ids)
    assert {
        "audio.load",
        "audio.analyze",
        "audio.transcribe",
        "audio.dataset.records.build",
    } <= set(ids)
    for c in caps.list_capabilities():
        assert caps.capability_id_for_tool(caps.tool_name(c.id)) == c.id
        assert caps.validate_instance(CAPABILITY_JSON_SCHEMA, c.to_dict()) == [], c.id
        assert caps.validate_arguments(c.id, c.example) == [], c.id
    with pytest.raises(InvalidParameterError, match=r"audio\.analyze"):
        caps.get_capability("audio.analyse")
    listing = caps.describe_capabilities()
    assert listing["schema"] == caps.CAPABILITY_LIST_SCHEMA
    assert set(listing["tools"]) == {"ffmpeg", "ffprobe"}


def test_gate_rule() -> None:
    """Gated exactly when a capability reads a folder, writes files or processes speech."""
    for c in caps.list_capabilities():
        risky = bool({"reads_folder", "writes_files", "processes_speech"} & set(c.side_effects))
        assert c.gated == risky, c.id
        assert bool(c.gate_reason) == c.gated, c.id
        assert c.privacy, c.id
    t = caps.get_capability("audio.transcribe")
    assert t.extra == "transcribe"
    props = t.input_schema["properties"]
    assert "allow_download" not in props
    assert "model_dir" not in props


def test_tool_export_formats() -> None:
    listed = caps.export_tools("input_schema", available_only=False)
    assert {t["name"] for t in listed} == {caps.tool_name(c.id) for c in caps.list_capabilities()}
    for t in listed:
        assert set(t) == {"name", "description", "input_schema"}
        assert len(t["name"]) <= 64
    assert caps.export_tools("function_parameters")[0]["type"] == "function"
    assert "audio.analyze" in caps.export_tools("json_schema")
    with pytest.raises(InvalidParameterError):
        caps.export_tools("xml")


def test_listing_does_not_import_optional_packages() -> None:
    code = (
        "import sys; from aiaudiokit import capabilities as c; c.describe_capabilities(); "
        "c.export_tools('input_schema'); print('faster_whisper' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_calls_gates_and_step_chaining(tmp_path: Path) -> None:
    root = tmp_path / "clips"
    for lab in ("a", "b"):
        (root / lab).mkdir(parents=True)
        for i in range(2):
            write_wav(root / lab / f"{i}.wav", speechlike(1.5, seed=ord(lab) * 10 + i), 16000)
    report = caps.call("audio__analyze", {"source": str(root / "a" / "0.wav")})
    assert caps.result_to_json(report)["schema"] == "aiaudiokit.audio_report"
    with pytest.raises(caps.ApprovalRequiredError) as e:
        caps.call("audio.dataset.index", {"root": str(root)})
    assert e.value.code == "capability.approval_required"
    results: dict[str, Any] = {}
    results["index"] = caps.call("audio.dataset.index", {"root": str(root)}, approve=True)
    assert isinstance(results["index"], AudioIndex)
    results["qa"] = caps.call(
        "audio.dataset.check",
        {"index": {"$step": "index"}, "root": str(root)},
        results=results,
        approve=True,
    )
    assert isinstance(results["qa"], AudioQA)
    rec = caps.call(
        "audio.dataset.records.build",
        {
            "index": {"$step": "index"},
            "qa": {"$step": "qa"},
            "root": str(root),
            "features": ["rms"],
        },
        results=results,
        approve=True,
    )
    assert isinstance(rec, AudioRecords)
    assert len(rec.rows) == 4
    json.dumps(caps.result_to_json(rec))
    with pytest.raises(InvalidParameterError):
        caps.call("audio.analyze", {"source": "x.wav", "bogus": 1})


def test_tools_script_runs() -> None:
    out = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "capabilities.py"), "--tools", "input_schema"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert any(t["name"] == "audio__analyze" for t in json.loads(out.stdout))
