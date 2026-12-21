from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config.json"
MODELS_DIR = ROOT_DIR / "models"
HF_CACHE_DIR = MODELS_DIR / "hf_cache"
GGUF_DIR = MODELS_DIR / "gguf"
SREF_V5_WEIGHTS_DIR = MODELS_DIR / "sref_v5"
BIN_DIR = ROOT_DIR / "bin"
SPEECH_V019_BIN = BIN_DIR / "speech-v0.19.0" / "speech.exe"
TEMP_DIR = ROOT_DIR / "temp"
TEMP_REFS_DIR = TEMP_DIR / "_refs"
TEMP_VOICE_CACHE_DIR = TEMP_DIR / "_voice_cache"
TEMP_SREF_EXPORTS_DIR = TEMP_DIR / "_sref_exports"
LIBRARY_DIR = ROOT_DIR / "library"
LIBRARY_REFS_DIR = LIBRARY_DIR / "_refs"
FRONTEND_DIR = ROOT_DIR / "frontend"


def resolve_app_path(raw: str | Path) -> Path:
    """Resolve config paths relative to ROOT_DIR while keeping absolute paths intact."""
    p = Path(str(raw or "").strip()).expanduser()
    if p.is_absolute():
        return p.resolve()
    return (ROOT_DIR / p).resolve()


PyTorchModelId = Literal["v5-small", "v5-small-mf", "v5-pdd-4step", "v5-pdd-2step"]
PyTorchDecoderId = Literal["fast-24k", "original-48k"]
PyTorchPrecision = Literal["bf16", "fp32"]
PyTorchSrefPriorId = Literal["p2_gmm_compat", "p2_gmm_demo", "p3c_flow"]


class PyTorchConfig(BaseModel):
    model_id: PyTorchModelId = "v5-small"
    codec_decoder: PyTorchDecoderId = "fast-24k"
    model_device: str = "cuda"
    model_precision: PyTorchPrecision = "bf16"
    codec_device: str = "cuda"
    codec_precision: str = "fp32"
    low_vram: bool = False
    pin_memory: bool = True
    sref_prior: PyTorchSrefPriorId = "p2_gmm_compat"
    server_host: str = "127.0.0.1"
    server_port: int = 18090
    peak_headroom_db: float = -1.0
    strip_outer_brackets: bool = True
    default_duration_scale: float = 1.0


class V5Config(BaseModel):
    hf_repo: str = "Aratako/Irodori-TTS-v5-Small"
    codec_repo: str = "Aratako/Semantic-DACVAE-Japanese-32dim"
    model_device: str = "cuda"
    model_precision: str = "bf16"
    codec_device: str = "cuda"
    codec_precision: str = "fp32"


SrefSplitMode = Literal["off", "sentence", "long_110"]
_VALID_SPLIT_MODES = ("off", "sentence", "long_110")
CodecDecoderId = Literal["w384-48k", "w768-48k", "original"]


class SrefConfig(BaseModel):
    speech_bin: str = str(BIN_DIR / "speech.exe")
    gguf_path: str = str(GGUF_DIR / "Irodori-TTS-884M-sref-v4.1-Q8_0.gguf")
    hf_repo: str = "p1atdev/Irodori-TTS-v4.1-Small-Sref-GGUF"
    hf_filename: str = "Irodori-TTS-884M-sref-v4.1-Q8_0.gguf"
    server_host: str = "127.0.0.1"
    server_port: int = 18080
    device: str = "auto"
    strip_outer_brackets: bool = True
    auto_clean_ref_wav: bool = True
    ref_silence_threshold_db: float = -38.0
    ref_max_internal_silence_sec: float = 0.50
    ref_target_internal_silence_sec: float = 0.22
    split_mode: SrefSplitMode = "off"
    client_sentence_split: bool = False
    sentence_pause_sec: float = 0.30
    strip_trailing_period: bool = False
    default_duration_scale: float = 1.05
    keep_tail: bool = False
    tail_guard_enabled: bool = True
    tail_guard_max_retries: int = 2
    tail_guard_last50_db: float = -28.0
    tail_guard_rel_db: float = 14.0

    @model_validator(mode="before")
    @classmethod
    def _sync_split_mode_compat(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        raw_mode = out.get("split_mode")
        if raw_mode in _VALID_SPLIT_MODES:
            out["client_sentence_split"] = raw_mode == "sentence"
        elif "client_sentence_split" in out:
            legacy_on = bool(out.get("client_sentence_split"))
            out["split_mode"] = "sentence" if legacy_on else "off"
            out["client_sentence_split"] = legacy_on
        else:
            out["split_mode"] = "off"
            out["client_sentence_split"] = False
        return out


class V5SrefConfig(BaseModel):
    speech_bin: str = str(BIN_DIR / "speech.exe")
    gguf_path: str = str(GGUF_DIR / "Irodori-TTS-1.3B-sref-v5-Q8_0.gguf")
    hf_repo: str = "p1atdev/Irodori-TTS-v5-Small-Sref-GGUF"
    hf_filename: str = "Irodori-TTS-1.3B-sref-v5-Q8_0.gguf"
    server_host: str = "127.0.0.1"
    server_port: int = 18081
    device: str = "auto"
    strip_outer_brackets: bool = True
    auto_clean_ref_wav: bool = True
    ref_silence_threshold_db: float = -38.0
    ref_max_internal_silence_sec: float = 0.50
    ref_target_internal_silence_sec: float = 0.22
    client_sentence_split: bool = False
    auto_split_multi_sentence: bool = True
    sentence_pause_sec: float = 0.30
    strip_trailing_period: bool = False
    default_duration_scale: float = 1.05
    keep_tail: bool = False
    tail_guard_enabled: bool = True
    tail_guard_max_retries: int = 2
    tail_guard_last50_db: float = -28.0
    tail_guard_rel_db: float = 14.0


class V5PddConfig(BaseModel):
    speech_bin: str = str(SPEECH_V019_BIN)
    gguf_path: str = str(GGUF_DIR / "Irodori-TTS-1.3B-PDD-4step-v5-Q8_0.gguf")
    hf_repo: str = "sakasegawa/Irodori-TTS-v5-Small-PDD-4step-GGUF"
    hf_filename: str = "Irodori-TTS-1.3B-PDD-4step-v5-Q8_0.gguf"
    server_host: str = "127.0.0.1"
    server_port: int = 18082
    device: str = "gpu"
    codec_decoder: CodecDecoderId = "w384-48k"
    no_warmup: bool = False
    strip_outer_brackets: bool = True
    auto_clean_ref_wav: bool = True
    ref_silence_threshold_db: float = -38.0
    ref_max_internal_silence_sec: float = 0.50
    ref_target_internal_silence_sec: float = 0.22
    client_sentence_split: bool = False
    auto_split_multi_sentence: bool = True
    sentence_pause_sec: float = 0.30
    strip_trailing_period: bool = False
    default_duration_scale: float = 1.05
    keep_tail: bool = False
    tail_guard_enabled: bool = True
    tail_guard_max_retries: int = 2
    tail_guard_last50_db: float = -28.0
    tail_guard_rel_db: float = 14.0


def _default_v5_pdd4_gpu() -> V5PddConfig:
    return V5PddConfig(
        gguf_path=str(GGUF_DIR / "Irodori-TTS-1.3B-PDD-4step-v5-Q8_0.gguf"),
        hf_repo="sakasegawa/Irodori-TTS-v5-Small-PDD-4step-GGUF",
        hf_filename="Irodori-TTS-1.3B-PDD-4step-v5-Q8_0.gguf",
        server_port=18082,
        device="gpu",
        no_warmup=False,
    )


def _default_v5_pdd4_cpu() -> V5PddConfig:
    return V5PddConfig(
        gguf_path=str(GGUF_DIR / "Irodori-TTS-1.3B-PDD-4step-v5-Q8_0.gguf"),
        hf_repo="sakasegawa/Irodori-TTS-v5-Small-PDD-4step-GGUF",
        hf_filename="Irodori-TTS-1.3B-PDD-4step-v5-Q8_0.gguf",
        server_port=18083,
        device="cpu",
        no_warmup=True,
    )


def _default_v5_pdd2_gpu() -> V5PddConfig:
    return V5PddConfig(
        gguf_path=str(GGUF_DIR / "Irodori-TTS-1.3B-PDD-2step-v5-Q8_0.gguf"),
        hf_repo="sakasegawa/Irodori-TTS-v5-Small-PDD-2step-GGUF",
        hf_filename="Irodori-TTS-1.3B-PDD-2step-v5-Q8_0.gguf",
        server_port=18084,
        device="gpu",
        no_warmup=False,
    )


def _default_v5_pdd2_cpu() -> V5PddConfig:
    return V5PddConfig(
        gguf_path=str(GGUF_DIR / "Irodori-TTS-1.3B-PDD-2step-v5-Q8_0.gguf"),
        hf_repo="sakasegawa/Irodori-TTS-v5-Small-PDD-2step-GGUF",
        hf_filename="Irodori-TTS-1.3B-PDD-2step-v5-Q8_0.gguf",
        server_port=18085,
        device="cpu",
        no_warmup=True,
    )


class AppConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8765
    default_engine: str = "v5-small"
    auto_unload_on_switch: bool = True
    vram_conflict_processes: list[str] = Field(
        default_factory=lambda: ["audio-server.exe", "audio.exe"]
    )
    vram_release_wait_sec: float = 0.8
    recent_projects: list[str] = Field(default_factory=list)
    v5: V5Config = Field(default_factory=V5Config)
    v5_pytorch: PyTorchConfig = Field(default_factory=PyTorchConfig)
    sref: SrefConfig = Field(default_factory=SrefConfig)
    v5_sref: V5SrefConfig = Field(default_factory=V5SrefConfig)
    v5_pdd4_gpu: V5PddConfig = Field(default_factory=_default_v5_pdd4_gpu)
    v5_pdd4_cpu: V5PddConfig = Field(default_factory=_default_v5_pdd4_cpu)
    v5_pdd2_gpu: V5PddConfig = Field(default_factory=_default_v5_pdd2_gpu)
    v5_pdd2_cpu: V5PddConfig = Field(default_factory=_default_v5_pdd2_cpu)


def ensure_runtime_dirs() -> None:
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
    for d in (
        MODELS_DIR,
        HF_CACHE_DIR,
        GGUF_DIR,
        SREF_V5_WEIGHTS_DIR,
        BIN_DIR,
        TEMP_DIR,
        TEMP_REFS_DIR,
        TEMP_VOICE_CACHE_DIR,
        TEMP_SREF_EXPORTS_DIR,
        LIBRARY_DIR,
        LIBRARY_REFS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
    for gender in ("male", "female", "other"):
        (LIBRARY_DIR / gender).mkdir(parents=True, exist_ok=True)


def load_config() -> AppConfig:
    if not CONFIG_PATH.exists():
        cfg = AppConfig()
        save_config(cfg)
        return cfg
    raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return AppConfig.model_validate(raw)


def save_config(cfg: AppConfig) -> AppConfig:
    data = cfg.model_dump(mode="json")
    tmp_path = CONFIG_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(CONFIG_PATH)
    return cfg


def update_config(patch: dict[str, Any]) -> AppConfig:
    current = load_config().model_dump(mode="json")
    for key, val in patch.items():
        if (
            key in ("v5", "v5_pytorch", "sref", "v5_sref", "v5_pdd4_gpu", "v5_pdd4_cpu", "v5_pdd2_gpu", "v5_pdd2_cpu")
            and isinstance(val, dict)
            and isinstance(current.get(key), dict)
        ):
            merged = dict(current[key])
            merged.update(val)
            if key == "sref":
                if "split_mode" in val and val["split_mode"] in _VALID_SPLIT_MODES:
                    merged["client_sentence_split"] = val["split_mode"] == "sentence"
                elif "client_sentence_split" in val and "split_mode" not in val:
                    merged["split_mode"] = "sentence" if bool(val["client_sentence_split"]) else "off"
            current[key] = merged
        else:
            current[key] = val
    updated = AppConfig.model_validate(current)
    return save_config(updated)


def record_recent_project(project_dir: str, limit: int = 10) -> list[str]:
    normalized = str(Path(project_dir).resolve())
    cfg = load_config()
    norm_lower = normalized.lower()
    items = [normalized]
    for existing in cfg.recent_projects:
        s = str(existing).strip()
        if not s:
            continue
        if s.lower() == norm_lower:
            continue
        items.append(s)
        if len(items) >= max(1, int(limit)):
            break
    cfg.recent_projects = items[: max(1, int(limit))]
    save_config(cfg)
    return list(cfg.recent_projects)
