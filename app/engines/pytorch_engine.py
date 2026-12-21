"""Client & lifecycle manager for the isolated PyTorch (CUDA) selectable engine."""

from __future__ import annotations

import atexit
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from ..config import HF_CACHE_DIR, ROOT_DIR, AppConfig
from ..process_guard import (
    assign_child_to_kill_on_exit_job,
    register_excluded_pid,
    unregister_excluded_pid,
)
from ..sref_pytorch import ensure_sref_v5_weights, get_sref_v5_asset_status
from ..temp_store import save_temp_meta, wav_path_for
from .base import GenerateRequestData, GenerateResultData
from .registry import PYTORCH_DECODERS, PYTORCH_MODELS, PYTORCH_SREF_PRIORS

_VENDOR_IRODORI = ROOT_DIR / "vendor" / "Irodori-TTS"


def _find_free_port(host: str, preferred: int) -> int:
    for port in range(preferred, preferred + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _is_hf_file_cached(repo_id: str, filename: str) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        res = try_to_load_from_cache(
            repo_id=repo_id,
            filename=filename,
            cache_dir=str(HF_CACHE_DIR / "hub"),
        )
        return isinstance(res, str) and Path(res).is_file() and Path(res).stat().st_size > 0
    except Exception:
        return False


def resolve_pytorch_options(cfg: AppConfig, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve effective PyTorch model/decoder/precision/low_vram/sref_prior options."""
    p = params or {}
    pcfg = cfg.v5_pytorch

    model_id = str(p.get("pytorch_model") or pcfg.model_id or "v5-small").strip()
    if model_id not in PYTORCH_MODELS:
        raise ValueError(
            f"未知の PyTorch モデル ID です: {model_id!r}（対応: {', '.join(PYTORCH_MODELS)}）"
        )
    codec_decoder = str(p.get("pytorch_decoder") or pcfg.codec_decoder or "fast-24k").strip()
    if codec_decoder not in PYTORCH_DECODERS:
        raise ValueError(
            f"未知の PyTorch デコーダ ID です: {codec_decoder!r}（対応: {', '.join(PYTORCH_DECODERS)}）"
        )
    precision = str(p.get("model_precision") or pcfg.model_precision or "bf16").strip().lower()
    if precision not in ("bf16", "fp32"):
        precision = "bf16"
    low_vram_raw = p.get("low_vram")
    low_vram = bool(pcfg.low_vram) if low_vram_raw is None else bool(low_vram_raw)
    sref_prior = str(p.get("sref_prior") or pcfg.sref_prior or "p2_gmm_compat").strip()
    if sref_prior not in PYTORCH_SREF_PRIORS:
        sref_prior = "p2_gmm_compat"

    return {
        "model_id": model_id,
        "codec_decoder": codec_decoder,
        "model_device": str(pcfg.model_device or "cuda"),
        "model_precision": precision,
        "codec_device": str(pcfg.codec_device or "cuda"),
        "codec_precision": str(pcfg.codec_precision or "fp32"),
        "low_vram": low_vram,
        "pin_memory": bool(pcfg.pin_memory),
        "sref_prior": sref_prior,
    }


def pytorch_group_key_for_cast(cfg: AppConfig, cast_entry: dict[str, Any] | None) -> tuple[Any, ...]:
    params = (cast_entry or {}).get("params") if isinstance(cast_entry, dict) else {}
    try:
        opts = resolve_pytorch_options(cfg, params if isinstance(params, dict) else {})
    except Exception:
        opts = resolve_pytorch_options(cfg, {})
    return (
        opts["model_id"],
        opts["codec_decoder"],
        opts["model_precision"],
        opts["low_vram"],
    )


class PyTorchEngine:
    """Selectable PyTorch (CUDA) engine backed by an isolated resident Python worker."""

    engine_id = "v5-pytorch"

    def __init__(self) -> None:
        self._proc: subprocess.Popen[str] | None = None
        self._host: str = "127.0.0.1"
        self._port: int | None = None
        self._loaded_key: tuple[Any, ...] | None = None
        self._loaded_config: dict[str, Any] | None = None
        self._log_lines: deque[str] = deque(maxlen=150)
        self._log_thread: threading.Thread | None = None
        self._last_error: str | None = None

        self._dl_lock = threading.Lock()
        self._dl_state: dict[str, Any] = {
            "status": "idle",  # idle | downloading | completed | error
            "current_asset": None,
            "message": "",
            "error": None,
            "done": 0,
            "total": 0,
        }
        atexit.register(self.unload)

    @property
    def active_pid(self) -> int | None:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc.pid
        return None

    @property
    def is_loaded(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and self._loaded_key is not None

    @property
    def loaded_config_key(self) -> tuple[Any, ...] | None:
        return self._loaded_key

    @property
    def loaded_config(self) -> dict[str, Any] | None:
        return dict(self._loaded_config) if self._loaded_config else None

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def is_installed(self, cfg: AppConfig) -> tuple[bool, str | None]:
        if _VENDOR_IRODORI.exists() and str(_VENDOR_IRODORI) not in sys.path:
            sys.path.insert(0, str(_VENDOR_IRODORI))
        try:
            import torch
            import dacvae  # noqa: F401
            import safetensors  # noqa: F401
            import irodori_tts.inference_runtime  # noqa: F401

            if cfg.v5_pytorch.model_device.startswith("cuda") and not torch.cuda.is_available():
                return False, "PyTorch CUDA が利用できません。"
        except Exception as exc:
            return False, f"PyTorch runtime dependency missing: {exc}"
        return True, None

    def inspect_assets(self, cfg: AppConfig | None = None) -> dict[str, Any]:
        del cfg
        models_out: list[dict[str, Any]] = []
        for mid, spec in PYTORCH_MODELS.items():
            cached = _is_hf_file_cached(spec["repo_id"], "model.safetensors")
            models_out.append({**spec, "cached": cached})

        decoders_out: list[dict[str, Any]] = []
        for did, spec in PYTORCH_DECODERS.items():
            cached = _is_hf_file_cached(spec["repo_id"], "weights.pth")
            decoders_out.append({**spec, "cached": cached})

        sref_status = get_sref_v5_asset_status()
        return {
            "models": models_out,
            "decoders": decoders_out,
            "sref_v5": sref_status,
            "download": self.download_status(),
        }

    def download_status(self) -> dict[str, Any]:
        with self._dl_lock:
            return dict(self._dl_state)

    def _set_dl_state(self, **kwargs: Any) -> None:
        with self._dl_lock:
            self._dl_state.update(kwargs)

    def start_download(self, kind: str = "all", asset_id: str | None = None) -> dict[str, Any]:
        tasks: list[tuple[str, str, str]] = []
        if kind == "model":
            if not asset_id or asset_id not in PYTORCH_MODELS:
                raise ValueError(f"Unknown model asset_id: {asset_id!r}")
            tasks.append(("model", asset_id, PYTORCH_MODELS[asset_id]["repo_id"]))
        elif kind == "decoder":
            if not asset_id or asset_id not in PYTORCH_DECODERS:
                raise ValueError(f"Unknown decoder asset_id: {asset_id!r}")
            tasks.append(("decoder", asset_id, PYTORCH_DECODERS[asset_id]["repo_id"]))
        elif kind == "sref":
            tasks.append(("sref", "sref_v5", "p1atdev/Irodori-TTS-v5-Small-Sref-Demo"))
        elif kind == "all":
            tasks.append(("sref", "sref_v5", "p1atdev/Irodori-TTS-v5-Small-Sref-Demo"))
            for did, dspec in PYTORCH_DECODERS.items():
                tasks.append(("decoder", did, dspec["repo_id"]))
            for mid, mspec in PYTORCH_MODELS.items():
                tasks.append(("model", mid, mspec["repo_id"]))
        else:
            raise ValueError(f"Unknown download kind: {kind!r}")

        with self._dl_lock:
            if self._dl_state["status"] == "downloading":
                return dict(self._dl_state)
            self._dl_state = {
                "status": "downloading",
                "current_asset": tasks[0][1],
                "message": f"ダウンロード準備中 ({len(tasks)}件)...",
                "error": None,
                "done": 0,
                "total": len(tasks),
            }

        def _worker() -> None:
            os.environ["HF_HOME"] = str(HF_CACHE_DIR)
            os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
            if _VENDOR_IRODORI.exists() and str(_VENDOR_IRODORI) not in sys.path:
                sys.path.insert(0, str(_VENDOR_IRODORI))
            try:
                from huggingface_hub import hf_hub_download
                from irodori_tts.checkpoint import download_hf_checkpoint

                for idx, (tkind, tid, repo_id) in enumerate(tasks):
                    self._set_dl_state(
                        current_asset=tid,
                        message=f"取得中 ({idx + 1}/{len(tasks)}): {tid} ({repo_id})",
                        done=idx,
                    )
                    if tkind == "model":
                        download_hf_checkpoint(repo_id)
                    elif tkind == "decoder":
                        hf_hub_download(
                            repo_id=repo_id,
                            filename="weights.pth",
                            cache_dir=str(HF_CACHE_DIR / "hub"),
                        )
                    elif tkind == "sref":
                        ensure_sref_v5_weights("all", download=True)
                self._set_dl_state(
                    status="completed",
                    current_asset=None,
                    message=f"ダウンロード完了（{len(tasks)}件）。",
                    error=None,
                    done=len(tasks),
                )
            except Exception as exc:
                self._set_dl_state(
                    status="error",
                    message=f"ダウンロード失敗: {exc}",
                    error=str(exc),
                )

        threading.Thread(target=_worker, daemon=True).start()
        return self.download_status()

    def _drain_logs(self, proc: subprocess.Popen[str]) -> None:
        if proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                self._log_lines.append(line.rstrip())
        except Exception:
            pass

    def _recent_logs(self) -> str:
        return "\n".join(self._log_lines)[-1500:]

    def _worker_config_key(self, opts: dict[str, Any]) -> tuple[Any, ...]:
        return (
            opts["model_id"],
            opts["codec_decoder"],
            opts["model_device"],
            opts["model_precision"],
            opts["codec_device"],
            opts["codec_precision"],
            bool(opts["low_vram"]),
            bool(opts["pin_memory"]),
        )

    def _spawn_worker(self, cfg: AppConfig) -> None:
        host = cfg.v5_pytorch.server_host or "127.0.0.1"
        port = _find_free_port(host, int(cfg.v5_pytorch.server_port or 18090))
        env = {
            **os.environ,
            "HF_HOME": str(HF_CACHE_DIR),
            "HUGGINGFACE_HUB_CACHE": str(HF_CACHE_DIR / "hub"),
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
        }
        cmd = [
            sys.executable,
            "-m",
            "app.engines.pytorch_worker",
            "--host",
            host,
            "--port",
            str(port),
        ]
        self._log_lines.clear()
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=creationflags,
        )
        self._proc = proc
        self._host = host
        self._port = port
        register_excluded_pid(proc.pid)
        assign_child_to_kill_on_exit_job(proc.pid)

        self._log_thread = threading.Thread(target=self._drain_logs, args=(proc,), daemon=True)
        self._log_thread.start()

        health_url = f"http://{host}:{port}/health"
        deadline = time.time() + 45.0
        while time.time() < deadline:
            if proc.poll() is not None:
                logs = self._recent_logs()
                self.unload()
                msg = f"pytorch_worker exited unexpectedly (code={proc.returncode}).\n{logs}"
                self._last_error = msg
                raise RuntimeError(msg)
            try:
                resp = httpx.get(health_url, timeout=1.5)
                if resp.status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(0.25)

        logs = self._recent_logs()
        self.unload()
        msg = f"pytorch_worker timed out waiting for /health.\n{logs}"
        self._last_error = msg
        raise RuntimeError(msg)

    def ensure_loaded(
        self,
        cfg: AppConfig,
        opts: dict[str, Any],
        *,
        on_status: Callable[[str], None] | None = None,
    ) -> None:
        target_key = self._worker_config_key(opts)
        if self._proc is not None and self._proc.poll() is None and self._port is not None:
            if self._loaded_key == target_key:
                try:
                    hresp = httpx.get(f"http://{self._host}:{self._port}/health", timeout=2.0)
                    if hresp.status_code == 200 and hresp.json().get("loaded"):
                        return
                except Exception:
                    pass
            # Different model/decoder/precision/low_vram or unresponsive -> hard restart for 100% VRAM release
            if on_status is not None:
                on_status("旧 PyTorch ワーカーを終了して VRAM を解放中...")
            self.unload()
            wait_sec = max(0.5, float(getattr(cfg, "vram_release_wait_sec", 0.8)))
            time.sleep(wait_sec)

        ok, err = self.is_installed(cfg)
        if not ok:
            self._last_error = err
            raise RuntimeError(err or "PyTorch runtime is not available")

        if on_status is not None:
            on_status(
                f"PyTorch ワーカーを起動して {opts['model_id']} / {opts['codec_decoder']} をロード中..."
            )
        self._spawn_worker(cfg)
        assert self._port is not None
        load_url = f"http://{self._host}:{self._port}/load"
        payload = {
            "model_id": opts["model_id"],
            "codec_decoder": opts["codec_decoder"],
            "model_device": opts["model_device"],
            "model_precision": opts["model_precision"],
            "codec_device": opts["codec_device"],
            "codec_precision": opts["codec_precision"],
            "low_vram": bool(opts["low_vram"]),
            "pin_memory": bool(opts["pin_memory"]),
        }
        try:
            resp = httpx.post(load_url, json=payload, timeout=600.0)
        except Exception as exc:
            self._last_error = str(exc)
            self.unload()
            raise RuntimeError(f"PyTorch ワーカー /load 通信エラー: {exc}") from exc

        if resp.status_code != 200:
            detail = resp.text
            try:
                detail = resp.json().get("detail") or detail
            except Exception:
                pass
            self._last_error = detail
            self.unload()
            raise RuntimeError(f"PyTorch モデルロードに失敗しました: {detail}")

        data = resp.json()
        self._loaded_config = data.get("config") or payload
        self._loaded_key = target_key
        self._last_error = None

    def unload(self) -> None:
        proc = self._proc
        host = self._host
        port = self._port
        log_thread = self._log_thread

        self._proc = None
        self._port = None
        self._log_thread = None
        self._loaded_key = None
        self._loaded_config = None

        if proc is not None:
            pid = proc.pid
            try:
                if proc.poll() is None and port is not None:
                    try:
                        httpx.post(f"http://{host}:{port}/shutdown", timeout=1.5)
                        proc.wait(timeout=2.5)
                    except Exception:
                        pass
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        try:
                            proc.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            pass
                if proc.poll() is None and hasattr(subprocess, "CREATE_NO_WINDOW"):
                    try:
                        subprocess.run(
                            ["taskkill", "/PID", str(pid), "/T", "/F"],
                            capture_output=True,
                            text=True,
                            timeout=5,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                            check=False,
                        )
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
            except Exception:
                pass
            finally:
                try:
                    if proc.stdout is not None:
                        proc.stdout.close()
                except Exception:
                    pass
                if log_thread is not None and log_thread.is_alive():
                    try:
                        log_thread.join(timeout=1.0)
                    except Exception:
                        pass
                unregister_excluded_pid(pid)

    def generate(
        self,
        cfg: AppConfig,
        req: GenerateRequestData,
        *,
        on_status: Callable[[str], None] | None = None,
    ) -> GenerateResultData:
        text = (req.text or "").strip()
        if not text:
            raise ValueError("テストセリフを入力してください。")

        opts = resolve_pytorch_options(cfg, req.params)
        model_spec = PYTORCH_MODELS[opts["model_id"]]

        ref_wav: str | None = None
        ref_embed: str | None = None
        sref_str: str | None = None
        voice_caption: str | None = None

        if req.ref_kind == "voice_gguf":
            raise ValueError(
                ".voice.gguf は speech.cpp 専用です。"
                "PyTorch (CUDA) では .wav / .speaker.safetensors / sref: を使用してください。"
            )
        elif req.ref_kind == "wav":
            if not req.ref_path or not Path(req.ref_path).is_file():
                raise FileNotFoundError("参照WAVファイルが見つかりません。")
            ref_wav = req.ref_path
        elif req.ref_kind == "speaker_embed":
            if not req.ref_path or not Path(req.ref_path).is_file():
                raise FileNotFoundError("参照 .speaker.safetensors ファイルが見つかりません。")
            if not req.ref_path.lower().endswith(".speaker.safetensors"):
                raise ValueError(
                    "Speaker Inversion ファイルは .speaker.safetensors 拡張子である必要があります。"
                )
            ref_embed = req.ref_path
        elif req.sref and req.sref.strip():
            sref_str = req.sref.strip()
            if not sref_str.lower().startswith("sref:"):
                sref_str = f"sref:{sref_str}"
        else:
            vc = (req.voice_caption or "").strip()
            if vc and not model_spec["supports_voice_caption"]:
                raise ValueError(
                    f"{model_spec['label']} は Voice Caption に非対応です。"
                    "sref: / 参照 WAV / .speaker.safetensors を使用してください。"
                )
            voice_caption = vc or None

        if sref_str is not None:
            if on_status is not None:
                on_status("sref_v5 重みファイルを確認中...")
            ensure_sref_v5_weights(opts["sref_prior"], download=True)

        self.ensure_loaded(cfg, opts, on_status=on_status)
        assert self._port is not None

        gen_id = uuid.uuid4().hex[:14]
        out_wav = Path(req.output_path) if req.output_path else wav_path_for(gen_id)

        p = dict(req.params or {})
        if "duration_scale" not in p or p.get("duration_scale") in (None, ""):
            p["duration_scale"] = float(cfg.v5_pytorch.default_duration_scale)
        if "peak_headroom_db" not in p:
            p["peak_headroom_db"] = float(cfg.v5_pytorch.peak_headroom_db)
        if "strip_outer_brackets" not in p:
            p["strip_outer_brackets"] = bool(cfg.v5_pytorch.strip_outer_brackets)

        gen_url = f"http://{self._host}:{self._port}/generate"
        body = {
            "text": text,
            "voice_caption": voice_caption,
            "style_caption": (req.style_caption or "").strip() or None,
            "ref_wav": ref_wav,
            "ref_embed": ref_embed,
            "sref": sref_str,
            "sref_prior": opts["sref_prior"],
            "output_wav_path": str(out_wav),
            "params": p,
        }

        if on_status is not None:
            on_status(f"PyTorch 推論中 ({opts['model_id']} / {opts['codec_decoder']})...")
        try:
            resp = httpx.post(gen_url, json=body, timeout=300.0)
        except Exception as exc:
            self._last_error = str(exc)
            raise RuntimeError(f"PyTorch ワーカー /generate 通信エラー: {exc}") from exc

        if resp.status_code != 200:
            detail = resp.text
            try:
                detail = resp.json().get("detail") or detail
            except Exception:
                pass
            self._last_error = detail
            if resp.status_code == 404:
                raise FileNotFoundError(detail)
            if resp.status_code < 500:
                raise ValueError(detail)
            raise RuntimeError(detail)

        data = resp.json()
        sample_rate = int(data["sample_rate"])
        duration_sec = float(data["duration_sec"])
        elapsed_sec = float(data["elapsed_sec"])
        used_params = dict(data.get("used_params") or {})
        model_display = f"{model_spec['repo_id']} ({opts['codec_decoder']})"

        if not req.output_path:
            save_temp_meta(
                gen_id,
                {
                    "engine": self.engine_id,
                    "model_id": model_display,
                    "text": text,
                    "voice_caption": voice_caption,
                    "style_caption": (req.style_caption or "").strip() or None,
                    "sref": sref_str,
                    "ref_kind": req.ref_kind,
                    "ref_filename": req.ref_filename,
                    "ref_source": req.ref_source,
                    "ref_library_id": req.ref_library_id,
                    "ref_sha256": req.ref_sha256,
                    "ref_temp_path": req.ref_path,
                    "params": used_params,
                    "sample_rate": sample_rate,
                    "duration_sec": round(duration_sec, 3),
                    "elapsed_sec": round(elapsed_sec, 3),
                },
            )

        return GenerateResultData(
            generation_id=gen_id,
            engine=self.engine_id,
            model_id=model_display,
            wav_path=str(out_wav),
            sample_rate=sample_rate,
            duration_sec=round(duration_sec, 3),
            elapsed_sec=round(elapsed_sec, 3),
            used_params=used_params,
        )
