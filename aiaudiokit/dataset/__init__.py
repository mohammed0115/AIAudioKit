"""Dataset level: index a folder of audio files, check it (decode, quality, near-duplicates,
leakage), then turn it into a table of audio features with column roles (records).

Not imported by ``import aiaudiokit``; use ``from aiaudiokit.dataset import index_audio``.

    from aiaudiokit.dataset import FeatureCollector, build_records, check_audio, index_audio

    index = index_audio("clips/")
    print(index.summary())
    collector = FeatureCollector()  # features from the same decode pass
    qa = check_audio(index, "clips/", on_decoded=collector)
    print(qa.summary())
    records = build_records(index, qa, features=collector)
    records.write("records/")  # records.csv + schema.json (column roles)
"""

from .fingerprint import (
    DEFAULT_BER_THRESHOLD,
    MAX_BER_THRESHOLD,
    Fingerprint,
    fingerprint,
    fingerprint_distance,
)
from .indexer import DEFAULT_EXTENSIONS, EXTENSION_FORMATS, SPLIT_ALIASES, IndexLimits, index_audio
from .model import (
    INDEX_JSON_SCHEMA,
    LAYOUTS,
    PROBLEM_CODES,
    RECORD_FIELDS,
    SCHEMA_ID,
    SCHEMA_VERSION,
    STATUSES,
    AudioIndex,
    AudioRecord,
    IndexProblem,
    WalkStats,
    validate_index,
)
from .qa import DecodedHook, QALimits, check_audio, index_fingerprint
from .qa_model import (
    LINKS,
    QA_CLIP_FIELDS,
    QA_JSON_SCHEMA,
    QA_SCHEMA_ID,
    QA_SCHEMA_VERSION,
    QA_STATUSES,
    AudioQA,
    ClassStats,
    LabelConflict,
    LeakGroup,
    QAClip,
    validate_qa,
)
from .records import (
    DTYPES,
    RECORDS_SCHEMA_ID,
    RECORDS_SCHEMA_VERSION,
    RECORDS_SIDECAR_SCHEMA,
    ROLES,
    AudioRecords,
    FeatureCollector,
    RecordColumn,
    build_records,
    read_records,
    validate_records_schema,
)

__all__ = [
    "DEFAULT_BER_THRESHOLD",
    "DEFAULT_EXTENSIONS",
    "DTYPES",
    "EXTENSION_FORMATS",
    "INDEX_JSON_SCHEMA",
    "LAYOUTS",
    "LINKS",
    "MAX_BER_THRESHOLD",
    "PROBLEM_CODES",
    "QA_CLIP_FIELDS",
    "QA_JSON_SCHEMA",
    "QA_SCHEMA_ID",
    "QA_SCHEMA_VERSION",
    "QA_STATUSES",
    "RECORDS_SCHEMA_ID",
    "RECORDS_SCHEMA_VERSION",
    "RECORDS_SIDECAR_SCHEMA",
    "RECORD_FIELDS",
    "ROLES",
    "SCHEMA_ID",
    "SCHEMA_VERSION",
    "SPLIT_ALIASES",
    "STATUSES",
    "AudioIndex",
    "AudioQA",
    "AudioRecord",
    "AudioRecords",
    "ClassStats",
    "DecodedHook",
    "FeatureCollector",
    "Fingerprint",
    "IndexLimits",
    "IndexProblem",
    "LabelConflict",
    "LeakGroup",
    "QAClip",
    "QALimits",
    "RecordColumn",
    "WalkStats",
    "build_records",
    "check_audio",
    "fingerprint",
    "fingerprint_distance",
    "index_audio",
    "index_fingerprint",
    "read_records",
    "validate_index",
    "validate_qa",
    "validate_records_schema",
]
