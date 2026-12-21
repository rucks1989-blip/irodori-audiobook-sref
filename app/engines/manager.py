from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..config import load_config
from .base import EngineId, GenerateRequestData, GenerateResultData
from .pytorch_engine import PyTorchEngine
from .registry import (
    PYTORCH_MODELS,
    all_engine_specs,
    export_engine_catalog,
    export_pytorch_catalog,
    get_engine_spec,
)
from .sref_engine import SrefEngine, get_voice_conversion_status
from .v5_engine import V5Engine


class EngineManager:
    """Coordinates exclusive loading/unloading and serialized inference across engines."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._v5 = V5Engine()
        self._pytorch = PyTorchEngine()
        self._engines: dict[EngineId, V5Engine | PyTorchEngine | SrefEngine] = {
            "v5-small": self._v5,
            "v5-pytorch": self._pytorch,
            "v4.1-sref": SrefEngine("v4.1-sref"),
            "v5-sref": SrefEngine("v5-sref"),
            "v5-pdd4-gpu": SrefEngine("v5-pdd4-gpu"),
            "v5-pdd4-cpu": SrefEngine("v5-pdd4-cpu"),
            "v5-pdd2-gpu": SrefEngine("v5-pdd2-gpu"),
            "v5-pdd2-cpu": SrefEngine("v5-pdd2-cpu"),
        }

    @property
    def pytorch_engine(self) -> PyTorchEngine:
        return self._pytorch

    def _all_engines(self) -> dict[EngineId, V5Engine | PyTorchEngine | SrefEngine]:
        return dict(self._engines)

    def _get(self, engine: EngineId) -> V5Engine | PyTorchEngine | SrefEngine:
        if engine in self._engines:
            return self._engines[engine]
        raise ValueError(f"Unknown engine: {engine}")

    def status(self) -> dict[str, Any]:
        cfg = load_config()
        active: str | None = None
        engines_status: dict[str, Any] = {}

        for spec in all_engine_specs():
            eid = spec.engine_id
            eng = self._engines[eid]  # type: ignore[index]
            ok, err = eng.is_installed(cfg)
            loaded = eng.is_loaded
            if loaded and active is None:
                active = eid
            ecfg = getattr(cfg, spec.config_key)
            if spec.supports_pytorch_selector:
                pcfg = cfg.v5_pytorch
                lcfg = getattr(eng, "loaded_config", None) or {}
                eff_model = str(lcfg.get("model_id") or pcfg.model_id)
                eff_decoder = str(lcfg.get("codec_decoder") or pcfg.codec_decoder)
                model_repo = PYTORCH_MODELS.get(eff_model, {}).get("repo_id", eff_model)
                model_id = f"{model_repo} ({eff_decoder})"
                device = pcfg.model_device
                pid = getattr(eng, "active_pid", None)
                codec_decoder = eff_decoder
                decoder_choices = []
            elif spec.backend == "pytorch":
                model_id = cfg.v5.hf_repo
                device = cfg.v5.model_device
                pid = None
                codec_decoder = None
                decoder_choices = []
            else:
                model_id = getattr(ecfg, "hf_filename", "")
                device = getattr(ecfg, "device", spec.device_mode)
                pid = getattr(eng, "active_pid", None)
                codec_decoder = getattr(ecfg, "codec_decoder", None) if spec.supports_codec_decoder else None
                decoder_choices = (
                    list(getattr(eng, "supported_decoder_choices", spec.codec_decoder_choices))
                    if spec.supports_codec_decoder
                    else []
                )

            entry_status: dict[str, Any] = {
                "installed": ok,
                "install_error": err,
                "loaded": loaded,
                "pid": pid,
                "device": device,
                "uses_gpu": spec.uses_gpu,
                "codec_decoder": codec_decoder,
                "codec_decoders": decoder_choices,
                "last_error": eng.last_error,
                "model_id": model_id,
            }
            if spec.supports_pytorch_selector:
                entry_status["loaded_config"] = getattr(eng, "loaded_config", None)
                entry_status["pytorch_model"] = cfg.v5_pytorch.model_id
                entry_status["pytorch_decoder"] = cfg.v5_pytorch.codec_decoder
                entry_status["model_precision"] = cfg.v5_pytorch.model_precision
                entry_status["low_vram"] = cfg.v5_pytorch.low_vram
                entry_status["sref_prior"] = cfg.v5_pytorch.sref_prior
            engines_status[eid] = entry_status

        return {
            "active_engine": active,
            "engines": engines_status,
            "engine_catalog": export_engine_catalog(),
            "pytorch_catalog": export_pytorch_catalog(),
            "conversion": get_voice_conversion_status(),
        }

    def inspect_voice_cache(
        self,
        engine: EngineId,
        embed_path: Path,
        sha256_hint: str | None = None,
    ) -> dict[str, Any]:
        cfg = load_config()
        eng = self._get(engine)
        spec = get_engine_spec(engine)
        if not isinstance(eng, SrefEngine):
            return {
                "cached": True,
                "needs_conversion": False,
                "cache_bucket": spec.voice_cache_bucket,
                "cache_filename": None,
            }
        return eng.inspect_speaker_embed_cache(cfg, embed_path, sha256_hint)

    def unload_all(self) -> dict[str, Any]:
        with self._lock:
            for eng in self._engines.values():
                if eng.is_loaded or getattr(eng, "_proc", None) is not None:
                    eng.unload()
            time.sleep(0.5)
            return self.status()

    def generate(
        self,
        req: GenerateRequestData,
        *,
        on_status: Callable[[str], None] | None = None,
    ) -> GenerateResultData:
        with self._lock:
            cfg = load_config()
            if cfg.auto_unload_on_switch:
                unloaded_gpu = False
                unloaded_any = False
                for eid, eng in self._engines.items():
                    if eid != req.engine and (eng.is_loaded or getattr(eng, "_proc", None) is not None):
                        spec = get_engine_spec(eid)
                        eng.unload()
                        unloaded_any = True
                        if spec.uses_gpu:
                            unloaded_gpu = True
                if unloaded_any:
                    wait_sec = max(0.5, float(getattr(cfg, "vram_release_wait_sec", 0.8))) if unloaded_gpu else 0.3
                    time.sleep(wait_sec)
            engine = self._get(req.engine)
            if isinstance(engine, (SrefEngine, PyTorchEngine)):
                return engine.generate(cfg, req, on_status=on_status)
            return engine.generate(cfg, req)
