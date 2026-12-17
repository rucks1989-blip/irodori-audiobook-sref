from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

EngineBackend = Literal["pytorch", "speech_cpp"]
ModelGeneration = Literal["v4.1", "v5"]
DeviceMode = Literal["auto", "gpu", "cpu", "cuda"]
CodecDecoderId = Literal["w384-48k", "w768-48k", "original"]

VALID_CODEC_DECODERS: tuple[CodecDecoderId, ...] = ("w384-48k", "w768-48k", "original")


@dataclass(frozen=True)
class EngineSpec:
    engine_id: str
    label: str
    sub_label: str
    backend: EngineBackend
    config_key: str
    generation: ModelGeneration
    device_mode: DeviceMode
    uses_gpu: bool
    supports_sref: bool
    supports_voice_caption: bool
    supports_v5_tags: bool
    supports_steps: bool
    supports_cfg: bool
    supports_voice_stable: bool
    supports_codec_decoder: bool
    default_codec_decoder: CodecDecoderId | None
    codec_decoder_choices: tuple[CodecDecoderId, ...]
    max_wav_seconds: float
    batch_order: int
    voice_cache_bucket: str

    def to_public_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["codec_decoder_choices"] = list(self.codec_decoder_choices)
        return d


ENGINE_SPECS: tuple[EngineSpec, ...] = (
    EngineSpec(
        engine_id="v4.1-sref",
        label="v4.1-Sref",
        sub_label="speech.cpp",
        backend="speech_cpp",
        config_key="sref",
        generation="v4.1",
        device_mode="auto",
        uses_gpu=True,
        supports_sref=True,
        supports_voice_caption=False,
        supports_v5_tags=False,
        supports_steps=True,
        supports_cfg=True,
        supports_voice_stable=True,
        supports_codec_decoder=False,
        default_codec_decoder=None,
        codec_decoder_choices=(),
        max_wav_seconds=30.0,
        batch_order=1,
        voice_cache_bucket="v4.1-sref",
    ),
    EngineSpec(
        engine_id="v5-sref",
        label="v5-Sref",
        sub_label="speech.cpp",
        backend="speech_cpp",
        config_key="v5_sref",
        generation="v5",
        device_mode="auto",
        uses_gpu=True,
        supports_sref=True,
        supports_voice_caption=False,
        supports_v5_tags=True,
        supports_steps=True,
        supports_cfg=True,
        supports_voice_stable=True,
        supports_codec_decoder=False,
        default_codec_decoder=None,
        codec_decoder_choices=(),
        max_wav_seconds=120.0,
        batch_order=2,
        voice_cache_bucket="v5-sref",
    ),
    EngineSpec(
        engine_id="v5-pdd4-gpu",
        label="v5-pdd4 (GPU)",
        sub_label="Vulkan / 4step",
        backend="speech_cpp",
        config_key="v5_pdd4_gpu",
        generation="v5",
        device_mode="gpu",
        uses_gpu=True,
        supports_sref=False,
        supports_voice_caption=True,
        supports_v5_tags=True,
        supports_steps=False,
        supports_cfg=False,
        supports_voice_stable=False,
        supports_codec_decoder=True,
        default_codec_decoder="w384-48k",
        codec_decoder_choices=VALID_CODEC_DECODERS,
        max_wav_seconds=120.0,
        batch_order=3,
        voice_cache_bucket="v5-pdd4",
    ),
    EngineSpec(
        engine_id="v5-pdd2-gpu",
        label="v5-pdd2 (GPU)",
        sub_label="Vulkan / 2step",
        backend="speech_cpp",
        config_key="v5_pdd2_gpu",
        generation="v5",
        device_mode="gpu",
        uses_gpu=True,
        supports_sref=False,
        supports_voice_caption=True,
        supports_v5_tags=True,
        supports_steps=False,
        supports_cfg=False,
        supports_voice_stable=False,
        supports_codec_decoder=True,
        default_codec_decoder="w384-48k",
        codec_decoder_choices=VALID_CODEC_DECODERS,
        max_wav_seconds=120.0,
        batch_order=4,
        voice_cache_bucket="v5-pdd2",
    ),
    EngineSpec(
        engine_id="v5-pdd4-cpu",
        label="v5-pdd4 (CPU)",
        sub_label="CPU / 4step",
        backend="speech_cpp",
        config_key="v5_pdd4_cpu",
        generation="v5",
        device_mode="cpu",
        uses_gpu=False,
        supports_sref=False,
        supports_voice_caption=True,
        supports_v5_tags=True,
        supports_steps=False,
        supports_cfg=False,
        supports_voice_stable=False,
        supports_codec_decoder=True,
        default_codec_decoder="w384-48k",
        codec_decoder_choices=VALID_CODEC_DECODERS,
        max_wav_seconds=120.0,
        batch_order=5,
        voice_cache_bucket="v5-pdd4",
    ),
    EngineSpec(
        engine_id="v5-pdd2-cpu",
        label="v5-pdd2 (CPU)",
        sub_label="CPU / 2step",
        backend="speech_cpp",
        config_key="v5_pdd2_cpu",
        generation="v5",
        device_mode="cpu",
        uses_gpu=False,
        supports_sref=False,
        supports_voice_caption=True,
        supports_v5_tags=True,
        supports_steps=False,
        supports_cfg=False,
        supports_voice_stable=False,
        supports_codec_decoder=True,
        default_codec_decoder="w384-48k",
        codec_decoder_choices=VALID_CODEC_DECODERS,
        max_wav_seconds=120.0,
        batch_order=6,
        voice_cache_bucket="v5-pdd2",
    ),
    EngineSpec(
        engine_id="v5-small",
        label="v5-Small",
        sub_label="PyTorch BF16",
        backend="pytorch",
        config_key="v5",
        generation="v5",
        device_mode="cuda",
        uses_gpu=True,
        supports_sref=False,
        supports_voice_caption=True,
        supports_v5_tags=True,
        supports_steps=True,
        supports_cfg=True,
        supports_voice_stable=False,
        supports_codec_decoder=False,
        default_codec_decoder=None,
        codec_decoder_choices=(),
        max_wav_seconds=120.0,
        batch_order=7,
        voice_cache_bucket="v5-small",
    ),
)

_SPEC_BY_ID: dict[str, EngineSpec] = {spec.engine_id: spec for spec in ENGINE_SPECS}


def all_engine_specs() -> tuple[EngineSpec, ...]:
    return ENGINE_SPECS


def valid_engine_ids() -> tuple[str, ...]:
    return tuple(spec.engine_id for spec in ENGINE_SPECS)


def speech_cpp_engine_ids() -> tuple[str, ...]:
    return tuple(spec.engine_id for spec in ENGINE_SPECS if spec.backend == "speech_cpp")


def pdd_engine_ids() -> tuple[str, ...]:
    return tuple(spec.engine_id for spec in ENGINE_SPECS if spec.supports_codec_decoder)


def get_engine_spec(engine_id: str | None) -> EngineSpec:
    if not engine_id or engine_id not in _SPEC_BY_ID:
        raise ValueError(f"Unknown engine: {engine_id!r}")
    return _SPEC_BY_ID[engine_id]


def try_get_engine_spec(engine_id: str | None) -> EngineSpec | None:
    if not engine_id:
        return None
    return _SPEC_BY_ID.get(engine_id)


def is_sref_engine(engine_id: str | None) -> bool:
    spec = try_get_engine_spec(engine_id)
    return bool(spec and spec.supports_sref)


def is_speech_cpp_engine(engine_id: str | None) -> bool:
    spec = try_get_engine_spec(engine_id)
    return bool(spec and spec.backend == "speech_cpp")


def is_pdd_engine(engine_id: str | None) -> bool:
    spec = try_get_engine_spec(engine_id)
    return bool(spec and spec.supports_codec_decoder)


def supports_voice_caption(engine_id: str | None) -> bool:
    spec = try_get_engine_spec(engine_id)
    return bool(spec and spec.supports_voice_caption)


def export_engine_catalog() -> dict[str, dict[str, Any]]:
    return {spec.engine_id: spec.to_public_dict() for spec in ENGINE_SPECS}
