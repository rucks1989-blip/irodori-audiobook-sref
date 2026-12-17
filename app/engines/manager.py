from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..config import load_config
from .base import EngineId, GenerateRequestData, GenerateResultData
from .registry import (
    all_engine_specs,
    export_engine_catalog,
    get_engine_spec,
)
from .sref_engine import SrefEngine, get_voice_conversion_status
from .v5_engine import V5Engine


class EngineManager:
    """Coordinates exclusive loading/unloading and serialized inference across engines."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._v5 = V5Engine()
        self._engines: dict[EngineId, V5Engine | SrefEngine] = {
            "v5-small": self._v5,
            "v4.1-sref": SrefEngine("v4.1-sref"),
            "v5-sref": SrefEngine("v5-sref"),
            "v5-pdd4-gpu": SrefEngine("v5-pdd4-gpu"),
            "v5-pdd4-cpu": SrefEngine("v5-pdd4-cpu"),
            "v5-pdd2-gpu": SrefEngine("v5-pdd2-gpu"),
            "v5-pdd2-cpu": SrefEngine("v5-pdd2-cpu"),
        }

    def _all_engines(self) -> dict[EngineId, V5Engine | SrefEngine]:
        return dict(self._engines)

    def _get(self, engine: EngineId) -> V5Engine | SrefEngine:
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
            if spec.backend == "pytorch":
                model_id = cfg.v5.hf_repo
                device = cfg.v5.model_device
                pid = None
                codec_decoder = None
                decoder_choices: list[str] = []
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

            engines_status[eid] = {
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

        return {
            "active_engine": active,
            "engines": engines_status,
            "engine_catalog": export_engine_catalog(),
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
            if isinstance(engine, SrefEngine):
                return engine.generate(cfg, req, on_status=on_status)
            return engine.generate(cfg, req)
