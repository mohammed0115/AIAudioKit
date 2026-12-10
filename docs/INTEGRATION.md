# Integrating AIAudioKit (agents and applications)

AIAudioKit is one kit of a family of independent libraries. It imports none of its
sibling kits and no dataset engine. Shared shapes (column roles, the records sidecar, guidance
blocks, the capability registry) are mirrored by convention, not by import. A consumer
that knows one kit's records can read this kit's records the same way.

## 1. Install

```bash
pip install "aiaudiokit @ git+https://github.com/mohammed0115/AIAudioKit@kits/a1-v0"
# ffmpeg on PATH for anything but WAV; optional: the [transcribe] extra and a cached model
```

## 2. Discover what can run here

```python
from aiaudiokit import capabilities as caps

listing = caps.describe_capabilities()  # schema "aiaudiokit.capability_list/1"
listing["extras"]  # {"transcribe": False}       which optional extras are installed
listing["tools"]  # {"ffmpeg": True, "ffprobe": True}
tools = caps.export_tools("input_schema")  # or "function_parameters", "json_schema"
```

- Building the listing imports no optional package and reads no file.
- Each capability has an id (`audio.analyze`), and its tool name replaces `.` with `__`
  (`audio__analyze`, at most 64 characters).
- Each capability also has: the JSON Schema of its arguments, `side_effects`, `privacy`
  notes, `gated` / `gate_reason`, an `extra`, and an `example`.
- By default `export_tools` lists only what is available now: it drops a capability whose
  extra is missing.

## 3. Call

```python
result = caps.call("audio__analyze", {"source": "/data/in/note.ogg"})
caps.result_to_json(result)  # JSON-ready dict with a "guidance" block
```

**Gates.** The following capabilities raise `ApprovalRequiredError`
(`capability.approval_required`) unless the caller passes `approve=True`:

- `audio.dataset.index` and `audio.dataset.check` read a whole folder;
- `audio.dataset.records.build` reads a folder;
- `audio.dataset.records.write` writes files;
- `audio.transcribe` and `audio.transcribe_long` process speech content;
- `audio.transcribe_long` also writes the chunk folder.

The agent must ask the person first and pass `approve=True` only after a yes.
`audio.transcribe` hides `allow_download` and `model_dir` from tool callers: an agent can
never trigger a model download.

**Chaining.** An argument `{"$step": "name"}` is replaced by `results["name"]`:

```python
r = {}
r["index"] = caps.call("audio.dataset.index", {"root": "clips"}, approve=True)
r["qa"] = caps.call(
    "audio.dataset.check", {"index": {"$step": "index"}, "root": "clips"}, results=r, approve=True
)
r["records"] = caps.call(
    "audio.dataset.records.build",
    {"index": {"$step": "index"}, "qa": {"$step": "qa"}, "root": "clips"},
    results=r,
    approve=True,
)
caps.call(
    "audio.dataset.records.write",
    {"records": {"$step": "records"}, "folder": "out"},
    results=r,
    approve=True,
)
```

**Errors.** Every library error has a stable `.code` (`aiaudiokit.errors.ERROR_CODES`):
`load.*`, `decode.tool_missing`, `limit.*`, `input.*`, `dependency.missing`,
`model.not_available`, `transcribe.failed`, `capability.approval_required`. Map codes to
messages; do not parse error text.

## 4. What to show a person

- Show `guidance.summary`, then `guidance.caveats`, then `guidance.next_steps`, as given.
  They are plain sentences from one wording table (`aiaudiokit/guidance.py`); codes are
  stable, and wording may improve.
- A transcript is always **unverified** (`transcribe.unverified`). Show it as a draft with
  its caveats. On dialect speech, ask the person to listen and correct it; never act on it
  alone.
- `quality.verdict` (`pass` / `warn` / `fail`) is advice for asking the sender for a better
  recording. It is not a reason to reject a file silently.

## 5. Contracts (JSON Schema, draft 2020-12, in `docs/`)

| schema id | file | produced by |
|---|---|---|
| `aiaudiokit.audio_report` | `audio_report.schema.json` | `analyze_audio(...).to_dict()` |
| `aiaudiokit.transcript` | `transcript.schema.json` | `Transcript.to_dict()` |
| `aiaudiokit.audio_index` | `audio_index.schema.json` | `AudioIndex.to_dict()` |
| `aiaudiokit.audio_qa` | `audio_qa.schema.json` | `AudioQA.to_dict()` |
| `aiaudiokit.records` | `records.schema.json` | `schema.json` sidecar next to `records.csv` |
| `aiaudiokit.capability/1` | `capability.schema.json` | each capability entry |

Each module also has a `validate_*` function that returns a list of errors (empty when
valid). A test keeps the files equal to the code.

## 6. Training on records

Use only the columns whose role is `feature` as model inputs. Use `label` (role `target`)
as the target. Split or cross-validate by `group_id` (role `group`): exact copies,
re-encoded / resampled / gain-changed copies and declared groups share it. Never use the
`id`, `path`, `split`, `qa` or `meta` columns as inputs. The optional `transcript` column has
role `meta`.
