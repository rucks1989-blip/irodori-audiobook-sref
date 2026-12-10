from __future__ import annotations

import threading
import time
from typing import Any

from ..config import load_config
from .base import EngineId, GenerateRequestData, GenerateResultData
from .sref_engine import SrefEngine
from .v5_engine import V5Engine


class EngineManager:
    """Coordinates exclusive loading/unloading and serialized inference across engines."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._v5 = V5Engine()
        self._sref = SrefEngine("v4.1-sref")
        self._v5_sref = SrefEngine("v5-sref")

    def _all_engines(self) -> dict[EngineId, V5Engine | SrefEngine]:
        return {
            "v5-small": self._v5,
            "v4.1-sref": self._sref,
            "v5-sref": self._v5_sref,
        }

    def _get(self, engine: EngineId) -> V5Engine | SrefEngine:
        engines = self._all_engines()
        if engine in engines:
            return engines[engine]
        raise ValueError(f"Unknown engine: {engine}")

    def status(self) -> dict[str, Any]:
        cfg = load_config()
        v5_ok, v5_err = self._v5.is_installed(cfg)
        sref_ok, sref_err = self._sref.is_installed(cfg)
        v5_sref_ok, v5_sref_err = self._v5_sref.is_installed(cfg)
        active = None
        for eid, eng in self._all_engines().items():
            if eng.is_loaded:
                active = eid
                break
        return {
            "active_engine": active,
            "engines": {
                "v5-small": {
                    "installed": v5_ok,
                    "install_error": v5_err,
                    "loaded": self._v5.is_loaded,
                    "last_error": self._v5.last_error,
                    "model_id": cfg.v5.hf_repo,
                },
                "v4.1-sref": {
                    "installed": sref_ok,
                    "install_error": sref_err,
                    "loaded": self._sref.is_loaded,
                    "last_error": self._sref.last_error,
                    "model_id": cfg.sref.hf_filename,
                },
                "v5-sref": {
                    "installed": v5_sref_ok,
                    "install_error": v5_sref_err,
                    "loaded": self._v5_sref.is_loaded,
                    "last_error": self._v5_sref.last_error,
                    "model_id": cfg.v5_sref.hf_filename,
                },
            },
        }

    def unload_all(self) -> dict[str, Any]:
        with self._lock:
            for eng in self._all_engines().values():
                eng.unload()
            time.sleep(0.5)
            return self.status()

    def generate(self, req: GenerateRequestData) -> GenerateResultData:
        with self._lock:
            cfg = load_config()
            if cfg.auto_unload_on_switch:
                unloaded_any = False
                for eid, eng in self._all_engines().items():
                    if eid != req.engine and eng.is_loaded:
                        eng.unload()
                        unloaded_any = True
                if unloaded_any:
                    time.sleep(0.5)
            engine = self._get(req.engine)
            return engine.generate(cfg, req)
