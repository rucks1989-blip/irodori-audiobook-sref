from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

EngineBackend = Literal["pytorch", "speech_cpp"]
ModelGeneration = Literal["v4.1", "v5"]
DeviceMode = Literal["auto", "gpu", "cpu", "cuda"]
CodecDecoderId = Literal["w384-48k", "w768-48k", "original"]

VALID_CODEC_DECODERS: tuple[CodecDecoderId, ...] = ("w384-48k", "w768-48k", "original")


PYTORCH_MODELS: dict[str, dict[str, Any]] = {
    "v5-small": {
        "id": "v5-small",
        "label": "v5-Small (RF / 可変Step)",
        "repo_id": "Aratako/Irodori-TTS-v5-Small",
        "kind": "rf",
        "default_steps": 40,
        "supports_voice_caption": True,
        "supports_steps": True,
        "supports_cfg": True,
        "approx_mb": 4528,
    },
    "v5-small-mf": {
        "id": "v5-small-mf",
        "label": "v5-Small-MF (MeanFlow / 4step既定)",
        "repo_id": "Aratako/Irodori-TTS-v5-Small-MF",
        "kind": "meanflow",
        "default_steps": 4,
        "supports_voice_caption": False,
        "supports_steps": True,
        "supports_cfg": False,
        "approx_mb": 4556,
    },
    "v5-pdd-4step": {
        "id": "v5-pdd-4step",
        "label": "PDD-4step (高速・固定4step)",
        "repo_id": "dena-ai/Irodori-TTS-v5-Small-PDD-4step",
        "kind": "pdd4",
        "default_steps": 4,
        "supports_voice_caption": True,
        "supports_steps": False,
        "supports_cfg": False,
        "approx_mb": 4529,
    },
    "v5-pdd-2step": {
        "id": "v5-pdd-2step",
        "label": "PDD-2step (超高速・固定2step)",
        "repo_id": "dena-ai/Irodori-TTS-v5-Small-PDD-2step",
        "kind": "pdd2",
        "default_steps": 2,
        "supports_voice_caption": True,
        "supports_steps": False,
        "supports_cfg": False,
        "approx_mb": 4528,
    },
}

PYTORCH_DECODERS: dict[str, dict[str, Any]] = {
    "fast-24k": {
        "id": "fast-24k",
        "label": "Fast-Decoder (24kHz・既定)",
        "repo_id": "Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder",
        "sample_rate": 24000,
        "approx_mb": 140,
    },
    "original-48k": {
        "id": "original-48k",
        "label": "Original (48kHz・高音質)",
        "repo_id": "Aratako/Semantic-DACVAE-Japanese-32dim",
        "sample_rate": 48000,
        "approx_mb": 410,
    },
}

PYTORCH_SREF_PRIORS: dict[str, dict[str, Any]] = {
    "p2_gmm_compat": {
        "id": "p2_gmm_compat",
        "label": "speech.cpp互換 P2_gmm (MT19937_64・既定)",
        "description": "v5-Sref (speech.cpp) のシード・ブレンド・性別ガチャと同一の声を再現",
    },
    "p2_gmm_demo": {
        "id": "p2_gmm_demo",
        "label": "Demo P2_gmm (NumPy PCG64)",
        "description": "p1atdev Sref-Demo Space の P2_gmm と完全一致",
    },
    "p3c_flow": {
        "id": "p3c_flow",
        "label": "P3c Flow (24step Heun ODE)",
        "description": "連続 Flow Prior（滑らかな補間向け・PCG64）",
    },
}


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
    supports_pytorch_selector: bool = False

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
    EngineSpec(
        engine_id="v5-pytorch",
        label="PyTorch (CUDA)",
        sub_label="選択式モデル",
        backend="pytorch",
        config_key="v5_pytorch",
        generation="v5",
        device_mode="cuda",
        uses_gpu=True,
        supports_sref=True,
        supports_voice_caption=True,
        supports_v5_tags=True,
        supports_steps=True,
        supports_cfg=True,
        supports_voice_stable=False,
        supports_codec_decoder=False,
        default_codec_decoder=None,
        codec_decoder_choices=(),
        max_wav_seconds=120.0,
        batch_order=8,
        voice_cache_bucket="v5-pytorch",
        supports_pytorch_selector=True,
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


def is_pytorch_selector_engine(engine_id: str | None) -> bool:
    spec = try_get_engine_spec(engine_id)
    return bool(spec and spec.supports_pytorch_selector)


def export_pytorch_catalog() -> dict[str, Any]:
    return {
        "models": list(PYTORCH_MODELS.values()),
        "decoders": list(PYTORCH_DECODERS.values()),
        "sref_priors": list(PYTORCH_SREF_PRIORS.values()),
    }


def export_engine_catalog() -> dict[str, dict[str, Any]]:
    return {spec.engine_id: spec.to_public_dict() for spec in ENGINE_SPECS}
