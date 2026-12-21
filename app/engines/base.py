from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

EngineId = Literal[
    "v5-small",
    "v5-pytorch",
    "v4.1-sref",
    "v5-sref",
    "v5-pdd4-gpu",
    "v5-pdd4-cpu",
    "v5-pdd2-gpu",
    "v5-pdd2-cpu",
]
GenderId = Literal["male", "female", "other"]
RefKind = Literal["wav", "speaker_embed", "voice_gguf"]


@dataclass
class GenerateRequestData:
    engine: EngineId
    text: str
    voice_caption: str | None = None
    style_caption: str | None = None
    sref: str | None = None
    ref_path: str | None = None
    ref_kind: RefKind | None = None
    ref_filename: str | None = None
    ref_source: str | None = None
    ref_library_id: str | None = None
    ref_sha256: str | None = None
    output_path: str | None = None
    line_type: str | None = None
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerateResultData:
    generation_id: str
    engine: EngineId
    model_id: str
    wav_path: str
    sample_rate: int
    duration_sec: float
    elapsed_sec: float
    used_params: dict[str, Any]
