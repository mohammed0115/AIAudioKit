# AGENTS.md — AIAudioKit

Rules for every automated engineering agent working in this repository. Only the owner can
change them.

## Identity

| Item | Value |
|---|---|
| Project | AIAudioKit: an independent, general-purpose Python library for audio |
| Repository | https://github.com/mohammed0115/AIAudioKit (public) |
| Package | `aiaudiokit` |
| Licence | Apache-2.0 |
| Family | One kit among image, text, audio and tabular kits and a dataset engine; siblings, never dependencies |

## Hard rules

1. **No consumer data in git.** No real recordings, personal data, client or consumer names
   anywhere: code, tests, docs, commit messages, branch names, file names. Tests generate
   their signals (`tests/synth.py`) and encode them with ffmpeg in a temporary folder.
2. **No other kit's code.** Never import another kit or the dataset engine. Shared shapes
   are mirrored by convention (`docs/INTEGRATION.md`).
3. **Never modify other repositories.** Read them only.
4. **No automatic downloads and no network** in library code. Models load only from the local
   cache unless the caller passes `allow_download=True`.
5. **Releases belong to the owner.** No push to `main`, no tags, no PyPI, no force-push.
   Work on a branch.
6. **No assistant, vendor or tool names and no co-author trailers** in files or commit
   messages.
7. **Privacy by design.**
   - No speaker identification, verification or diarisation.
   - No inference of emotion, age, gender or health from voice (A-014).
   - Tag values never enter results (A-005).
8. **Licences.** No GPL/AGPL code in core or default extras; anything else needs an owner
   decision in `docs/DECISION_LOG.md`.

## Engineering gates (all must pass before a push)

```bash
ruff check . && ruff format --check . && mypy && pytest
python tools/export_schemas.py   # after changing a JSON Schema in code
```

- Small conventional commits (`feat(io): ...`, `fix(dataset): ...`, `test: ...`, `docs: ...`).
- Every new result code needs a `Wording` entry (`aiaudiokit/guidance.py`); a test enforces
  it.
- Every new public function needs a capability entry or a reason in `NOT_CAPABILITIES`.
- Decisions go into `docs/DECISION_LOG.md` (next free `A-` number).
- Use a temporary directory that has room for encoded test files (set `TMPDIR` if `/tmp` is
  small).
