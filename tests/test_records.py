"""Records with column roles, the sidecar contract, CSV safety, determinism, and the
end-to-end contract: records -> grouped cross-validation well above chance."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pytest

from aiaudiokit import InvalidParameterError
from aiaudiokit.dataset import (
    ROLES,
    FeatureCollector,
    build_records,
    check_audio,
    index_audio,
    read_records,
    validate_records_schema,
)

from .synth import speechlike, write_wav


def two_class_tree(root: Path, per_class: int = 12) -> None:
    """Two synthetic classes: low-pitched voiced clips vs higher-pitched clips with noise
    bursts. Each recording also has a quieter copy (same group) to exercise grouping."""
    for label, f0, fric, base in (
        ("low", (90.0, 140.0), 0.0, 1000),
        ("high", (200.0, 300.0), 0.35, 2000),
    ):
        (root / label).mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            x = speechlike(2.0, seed=base + i, f0=f0, fricatives=fric)
            write_wav(root / label / f"r{i:02d}.wav", x, 16000)
            if i % 3 == 0:
                write_wav(root / label / f"r{i:02d}_quiet.wav", x * 0.5, 16000)


@pytest.fixture
def built(tmp_path: Path) -> tuple[Path, object, object, object]:
    root = tmp_path / "clips"
    two_class_tree(root)
    idx = index_audio(root)
    col = FeatureCollector()
    qa = check_audio(idx, root, on_decoded=col)
    return root, idx, qa, build_records(idx, qa, features=col)


def test_columns_roles_and_sidecar(built: tuple, tmp_path: Path) -> None:  # type: ignore[type-arg]
    _root, _idx, _qa, rec = built
    assert len(rec.rows) == 32
    assert rec.columns_with_role("id") == ("audio_id",)
    assert rec.columns_with_role("target") == ("label",)
    assert rec.columns_with_role("group") == ("group_id",)
    assert len(rec.feature_columns) == 39
    assert {c.role for c in rec.columns} <= set(ROLES)
    assert all(c.dtype == "float64" for c in rec.columns if c.role == "feature")
    qa_cols = set(rec.columns_with_role("qa"))
    assert {"snr_db", "rms_dbfs", "quality_verdict", "clipping_ratio"} <= qa_cols
    assert not any(c.startswith("feat.") for c in qa_cols)
    side = rec.sidecar()
    assert validate_records_schema(side) == []
    assert side["settings"] == {
        "features": ["mfcc", "spectral", "zcr", "rms"],
        "transcripts": False,
    }
    assert set(side["guidance"]) == {"summary", "caveats", "next_steps"}
    # quieter copies share a group with their originals (gain-changed near-duplicates)
    assert len(set(rec.column("group_id"))) == 24


def test_write_read_round_trip_and_determinism(built: tuple, tmp_path: Path) -> None:  # type: ignore[type-arg]
    root, idx, _qa, rec = built
    rec.write(tmp_path / "r1")
    again = build_records(idx, check_audio(idx, root), root=root)
    again.write(tmp_path / "r2")
    for name in ("records.csv", "schema.json"):
        assert (tmp_path / "r1" / name).read_bytes() == (tmp_path / "r2" / name).read_bytes()
    back = read_records(tmp_path / "r1")
    assert back == rec
    side = json.loads((tmp_path / "r1" / "schema.json").read_text(encoding="utf-8"))
    data = (tmp_path / "r1" / "records.csv").read_bytes()
    assert side["files"]["csv"]["sha256"] == hashlib.sha256(data).hexdigest()
    (tmp_path / "r1" / "records.csv").write_bytes(data + b"x")
    with pytest.raises(InvalidParameterError, match="SHA-256"):
        read_records(tmp_path / "r1")
    assert str(tmp_path) not in data.decode("utf-8")


def test_qa_must_match_index_and_features_must_exist(built: tuple, tmp_path: Path) -> None:  # type: ignore[type-arg]
    root, idx, qa, _ = built
    write_wav(root / "low" / "extra.wav", speechlike(2.0, seed=5), 16000)
    with pytest.raises(InvalidParameterError, match="index_fingerprint"):
        build_records(index_audio(root), qa)
    with pytest.raises(InvalidParameterError, match="missing"):
        build_records(idx, qa)  # no collector and no root
    empty = build_records(idx, qa, features=[])
    assert empty.feature_columns == ()
    assert "records.no_features" in [c.code for c in empty.caveats()]


def test_formula_escape_and_transcripts(tmp_path: Path) -> None:
    root = tmp_path / "c"
    (root / "=SUM(A1)").mkdir(parents=True)
    write_wav(root / "=SUM(A1)" / "-x.wav", speechlike(1.5, seed=3), 16000)
    idx = index_audio(root)
    qa = check_audio(idx, root)
    aid = qa.clips[0].audio_id
    rec = build_records(idx, qa, root=root, features=["rms"], transcripts={aid: "+ hello"})
    assert rec.columns[-1].name == "transcript"
    assert rec.columns[-1].role == "meta"
    assert "records.transcripts" in [c.code for c in rec.caveats()]
    rec.write(tmp_path / "r")
    rows = list(csv.reader((tmp_path / "r" / "records.csv").open(encoding="utf-8")))
    header, row = rows[0], rows[1]
    assert row[header.index("label")] == "'=SUM(A1)"
    assert row[header.index("relpath")] == "'=SUM(A1)/-x.wav"
    assert row[header.index("transcript")] == "'+ hello"
    assert read_records(tmp_path / "r") == rec


def _folds(groups: list[str], k: int) -> list[set[str]]:
    uniq = sorted(set(groups))
    random.Random(0).shuffle(uniq)
    return [set(uniq[i::k]) for i in range(k)]


def test_end_to_end_grouped_cross_validation(built: tuple) -> None:  # type: ignore[type-arg]
    """Train on role=feature only, group folds by group_id: accuracy well above chance."""
    _, _, _, rec = built
    rows = rec.to_rows()
    x = rec.feature_matrix()
    y = np.array([r["label"] for r in rows])
    groups = [r["group_id"] for r in rows]
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import GroupKFold, cross_val_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        acc = float(cross_val_score(model, x, y, groups=groups, cv=GroupKFold(n_splits=4)).mean())
    except ImportError:  # stdlib + numpy fallback: standardised nearest centroid
        correct = 0
        for test_groups in _folds(groups, 4):
            test = np.array([g in test_groups for g in groups])
            mu, sd = x[~test].mean(axis=0), x[~test].std(axis=0) + 1e-9
            z = (x - mu) / sd
            cents = {lab: z[~test & (y == lab)].mean(axis=0) for lab in set(y[~test])}
            for i in np.flatnonzero(test):
                pred = min(cents, key=lambda lab: float(np.sum((z[i] - cents[lab]) ** 2)))
                correct += pred == y[i]
        acc = correct / len(y)
    assert acc >= 0.85, acc


def test_pandas_reads_the_csv_with_sidecar_dtypes(built: tuple, tmp_path: Path) -> None:  # type: ignore[type-arg]
    """Tabular interop: the CSV and the sidecar dtypes are enough for pandas (test-only)."""
    pd = pytest.importorskip("pandas")
    rec = built[3]
    rec.write(tmp_path / "r")
    side = json.loads((tmp_path / "r" / "schema.json").read_text(encoding="utf-8"))
    df = pd.read_csv(tmp_path / "r" / "records.csv", keep_default_na=False, na_values=[""])
    assert list(df.columns) == [c["name"] for c in side["columns"]]
    feats = [c["name"] for c in side["columns"] if c["role"] == "feature"]
    np.testing.assert_allclose(df[feats].to_numpy(dtype=float), rec.feature_matrix(), rtol=1e-12)
