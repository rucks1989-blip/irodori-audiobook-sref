from __future__ import annotations

import atexit
import hashlib
import io
import random
import shutil
import socket
import subprocess
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import soundfile as sf

from ..config import (
    TEMP_VOICE_CACHE_DIR,
    AppConfig,
    SrefConfig,
    V5PddConfig,
    V5SrefConfig,
    resolve_app_path,
)
from ..process_guard import (
    assign_child_to_kill_on_exit_job,
    register_excluded_pid,
    unregister_excluded_pid,
)
from ..ref_store import (
    expected_generation_for_engine,
    inspect_voice_gguf,
    normalize_model_generation,
    read_speaker_sidecar_meta,
)
from ..sref_preprocess import (
    apply_peak_headroom,
    clean_ref_wav_bytes,
    has_scope_tags,
    inspect_tail_cutoff,
    join_sentence_wavs,
    split_japanese_sentences,
    split_long_japanese_text,
    strip_outer_brackets,
    strip_trailing_japanese_period,
)
from ..temp_store import save_temp_meta, wav_path_for
from .base import EngineId, GenerateRequestData, GenerateResultData
from .registry import EngineSpec, VALID_CODEC_DECODERS, get_engine_spec


SREF_MAX_WAV_BYTES = 25 * 1024 * 1024
SREF_V4_MAX_WAV_SECONDS = 30.0
SREF_V5_MAX_WAV_SECONDS = 120.0

_VOICE_CONVERT_LOCK = threading.Lock()
_CONVERSION_STATE_LOCK = threading.Lock()
_CONVERSION_STATE: dict[str, Any] = {
    "active": False,
    "engine": None,
    "cache_bucket": None,
    "filename": None,
    "started_at": None,
}


def get_voice_conversion_status() -> dict[str, Any]:
    """Return a snapshot of the active `.speaker.safetensors` conversion state."""
    with _CONVERSION_STATE_LOCK:
        return dict(_CONVERSION_STATE)


def _set_voice_conversion_status(
    *,
    active: bool,
    engine: str | None = None,
    cache_bucket: str | None = None,
    filename: str | None = None,
) -> None:
    with _CONVERSION_STATE_LOCK:
        _CONVERSION_STATE["active"] = bool(active)
        _CONVERSION_STATE["engine"] = engine if active else None
        _CONVERSION_STATE["cache_bucket"] = cache_bucket if active else None
        _CONVERSION_STATE["filename"] = filename if active else None
        _CONVERSION_STATE["started_at"] = (
            datetime.now(timezone.utc).astimezone().isoformat() if active else None
        )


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


class SrefEngine:
    """speech.cpp-backed Irodori-TTS engine (v4.1-Sref / v5-Sref / v5-PDD4 / v5-PDD2)."""

    def __init__(self, engine_id: EngineId = "v4.1-sref") -> None:
        self.engine_id: EngineId = engine_id
        self._spec: EngineSpec = get_engine_spec(engine_id)
        self._is_v5 = self._spec.generation == "v5"
        self._proc: subprocess.Popen[str] | None = None
        self._port: int | None = None
        self._host: str = "127.0.0.1"
        self._log_lines: deque[str] = deque(maxlen=120)
        self._log_thread: threading.Thread | None = None
        self._supported_options: set[str] = set()
        self._supported_decoder_choices: list[str] = list(self._spec.codec_decoder_choices)
        self._registered_voices: set[str] = set()
        self._ref_clean_cache: dict[tuple[str, int, int, float, float, float], tuple[bytes, str, float]] = {}
        self._last_error: str | None = None
        atexit.register(self.unload)

    def _ecfg(self, cfg: AppConfig) -> SrefConfig | V5SrefConfig | V5PddConfig:
        return getattr(cfg, self._spec.config_key)

    def _speech_bin(self, cfg: AppConfig) -> Path:
        ecfg = self._ecfg(cfg)
        return resolve_app_path(ecfg.speech_bin or cfg.sref.speech_bin)

    def _gguf_path(self, cfg: AppConfig) -> Path:
        ecfg = self._ecfg(cfg)
        return resolve_app_path(ecfg.gguf_path)

    def _max_wav_seconds(self) -> float:
        return self._spec.max_wav_seconds

    def _display_name(self) -> str:
        return self._spec.label

    @property
    def active_pid(self) -> int | None:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc.pid
        return None

    @property
    def supported_decoder_choices(self) -> list[str]:
        return list(self._supported_decoder_choices)

    @property
    def is_loaded(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def is_installed(self, cfg: AppConfig) -> tuple[bool, str | None]:
        speech_bin = self._speech_bin(cfg)
        gguf_path = self._gguf_path(cfg)
        if not speech_bin.is_file():
            return False, f"speech.exe not found at {speech_bin}"
        if not gguf_path.is_file():
            return False, f"GGUF model not found at {gguf_path}"
        return True, None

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

    def ensure_loaded(self, cfg: AppConfig) -> None:
        if self._proc is not None:
            if self._proc.poll() is None and self._port is not None:
                try:
                    hresp = httpx.get(
                        f"http://{self._host}:{self._port}/health", timeout=2.0
                    )
                    if hresp.status_code == 200:
                        return
                except Exception:
                    pass
            # Stale, crashed, or unresponsive process: clean up before relaunching
            self.unload()
        ok, err = self.is_installed(cfg)
        if not ok:
            self._last_error = err
            raise RuntimeError(err or "speech.cpp or GGUF is not installed")

        ecfg = self._ecfg(cfg)
        speech_bin = self._speech_bin(cfg)
        gguf_path = self._gguf_path(cfg)
        host = ecfg.server_host
        port = _find_free_port(host, ecfg.server_port)

        cmd = [
            str(speech_bin),
            "serve",
            str(gguf_path),
            "--host",
            host,
            "--port",
            str(port),
        ]
        device = str(getattr(ecfg, "device", "") or self._spec.device_mode or "auto").strip()
        if device and device != "auto":
            cmd.extend(["--device", device])
        if getattr(ecfg, "no_warmup", False):
            cmd.append("--no-warmup")
        if self._spec.supports_codec_decoder:
            default_decoder = str(
                getattr(ecfg, "codec_decoder", None)
                or self._spec.default_codec_decoder
                or "w384-48k"
            ).strip()
            cmd.extend(["--codec-decoder", default_decoder])

        self._log_lines.clear()
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            cmd,
            cwd=str(speech_bin.parent),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
        self._proc = proc
        self._host = host
        self._port = port
        register_excluded_pid(proc.pid)
        assign_child_to_kill_on_exit_job(proc.pid)

        self._log_thread = threading.Thread(
            target=self._drain_logs, args=(proc,), daemon=True
        )
        self._log_thread.start()

        health_url = f"http://{host}:{port}/health"
        models_url = f"http://{host}:{port}/v1/models"
        deadline = time.time() + 120.0
        ready = False
        while time.time() < deadline:
            if proc.poll() is not None:
                logs = self._recent_logs()
                self.unload()
                msg = f"speech serve exited unexpectedly (code={proc.returncode}).\n{logs}"
                self._last_error = msg
                raise RuntimeError(msg)
            try:
                resp = httpx.get(health_url, timeout=1.5)
                if resp.status_code == 200:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.4)

        if not ready:
            logs = self._recent_logs()
            self.unload()
            msg = f"speech serve timed out waiting for /health.\n{logs}"
            self._last_error = msg
            raise RuntimeError(msg)

        # Inspect supported options on /v1/models
        self._supported_options = set()
        discovered_decoders: list[str] = []
        try:
            mresp = httpx.get(models_url, timeout=3.0)
            if mresp.status_code == 200:
                mdata = mresp.json()
                for item in mdata.get("data", []):
                    speech_meta = item.get("speech") or {}
                    opts = speech_meta.get("options") or []
                    for opt in opts:
                        if isinstance(opt, str):
                            self._supported_options.add(opt)
                        elif isinstance(opt, dict) and "name" in opt:
                            opt_name = opt["name"]
                            self._supported_options.add(opt_name)
                            if opt_name == "codec_decoder":
                                raw_choices = opt.get("choices") or opt.get("values") or opt.get("enum") or []
                                if isinstance(raw_choices, list):
                                    for c in raw_choices:
                                        cs = str(c).strip()
                                        if cs and cs not in discovered_decoders:
                                            discovered_decoders.append(cs)
        except Exception:
            pass
        if discovered_decoders:
            self._supported_decoder_choices = discovered_decoders

        self._last_error = None

    def unload(self) -> None:
        proc = self._proc
        log_thread = self._log_thread
        self._proc = None
        self._port = None
        self._log_thread = None
        self._registered_voices.clear()
        if proc is not None:
            pid = proc.pid
            try:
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
            time.sleep(0.5)

    def _validate_wav_for_sref(self, wav_path: str) -> tuple[bytes, float]:
        path = Path(wav_path)
        if not path.is_file():
            raise FileNotFoundError("参照WAVファイルが見つかりません。")
        size_bytes = path.stat().st_size
        if size_bytes > SREF_MAX_WAV_BYTES:
            mb = size_bytes / (1024 * 1024)
            raise ValueError(
                f"WAVファイルサイズ（{mb:.1f}MB）が speech.cpp の上限（25MB）を超えています。"
                "v5-Small モードに切り替えるか、25MB以内のWAVを使用してください。"
            )
        info = sf.info(str(path))
        duration_sec = float(info.frames) / float(info.samplerate) if info.samplerate > 0 else 0.0
        if duration_sec <= 0:
            raise ValueError("WAVファイルに有効な音声データが含まれていません。")
        max_sec = self._max_wav_seconds()
        if duration_sec > max_sec:
            raise ValueError(
                f"WAVの長さ（{duration_sec:.1f}秒）が {self._display_name()} の上限（{int(max_sec)}秒）を超えています。"
                f"v5-Small モードに切り替えるか、{int(max_sec)}秒以内のWAVを使用してください。"
            )
        return path.read_bytes(), duration_sec

    def _prepare_wav_for_sref(
        self, cfg: AppConfig, wav_path: str, sha256_hint: str | None
    ) -> tuple[bytes | None, str]:
        path = Path(wav_path)
        if not path.is_file():
            raise FileNotFoundError("参照WAVファイルが見つかりません。")

        ecfg = self._ecfg(cfg)
        max_sec = self._max_wav_seconds()
        if ecfg.auto_clean_ref_wav:
            st = path.stat()
            cache_key = (
                str(path.resolve()),
                int(st.st_mtime_ns),
                int(st.st_size),
                float(ecfg.ref_silence_threshold_db),
                float(ecfg.ref_max_internal_silence_sec),
                float(ecfg.ref_target_internal_silence_sec),
            )
            cached = self._ref_clean_cache.get(cache_key)
            if cached is None:
                cleaned_bytes, stats = clean_ref_wav_bytes(
                    path,
                    threshold_db=ecfg.ref_silence_threshold_db,
                    max_internal_silence_sec=ecfg.ref_max_internal_silence_sec,
                    target_internal_silence_sec=ecfg.ref_target_internal_silence_sec,
                )
                cleaned_dur = float(stats.get("cleaned_duration_sec") or 0.0)
                if len(cleaned_bytes) > SREF_MAX_WAV_BYTES:
                    mb = len(cleaned_bytes) / (1024 * 1024)
                    raise ValueError(
                        f"WAVファイルサイズ（{mb:.1f}MB）が speech.cpp の上限（25MB）を超えています。"
                        "v5-Small モードに切り替えるか、25MB以内のWAVを使用してください。"
                    )
                if cleaned_dur <= 0:
                    raise ValueError("WAVファイルに有効な音声データが含まれていません。")
                if cleaned_dur > max_sec:
                    raise ValueError(
                        f"WAVの長さ（{cleaned_dur:.1f}秒）が {self._display_name()} の上限（{int(max_sec)}秒）を超えています。"
                        f"v5-Small モードに切り替えるか、{int(max_sec)}秒以内のWAVを使用してください。"
                    )
                digest = str(stats["sha256"])
                if len(self._ref_clean_cache) >= 64:
                    self._ref_clean_cache.clear()
                self._ref_clean_cache[cache_key] = (cleaned_bytes, digest, cleaned_dur)
            else:
                cleaned_bytes, digest, _ = cached

            voice_name = f"ref_{digest[:16]}"
            if voice_name in self._registered_voices:
                return None, digest
            return cleaned_bytes, digest

        if sha256_hint:
            candidate_voice = f"ref_{sha256_hint[:16]}"
            if candidate_voice in self._registered_voices:
                return None, sha256_hint
        raw_bytes, _ = self._validate_wav_for_sref(wav_path)
        digest = sha256_hint or hashlib.sha256(raw_bytes).hexdigest()
        return raw_bytes, digest

    def _ensure_wav_voice_registered(
        self, wav_path: str, wav_bytes: bytes, sha256_hint: str | None
    ) -> str:
        assert self._port is not None
        digest = sha256_hint or hashlib.sha256(wav_bytes).hexdigest()
        voice_name = f"ref_{digest[:16]}"
        if voice_name in self._registered_voices:
            return voice_name

        url = f"http://{self._host}:{self._port}/speech/voices"
        resp = httpx.post(
            url,
            data={"task": "synthesis", "name": voice_name},
            files={"file": (Path(wav_path).name, wav_bytes, "audio/wav")},
            timeout=60.0,
        )
        if resp.status_code != 200:
            detail = resp.text
            try:
                err_json = resp.json()
                detail = err_json.get("error", {}).get("message") or detail
            except Exception:
                pass
            if "already a voice" in detail.lower():
                self._registered_voices.add(voice_name)
                return voice_name
            if resp.status_code < 500:
                raise ValueError(f"speech.cpp へのリファレンスWAV登録に失敗しました: {detail}")
            raise RuntimeError(f"speech.cpp error ({resp.status_code}): {detail}")

        self._registered_voices.add(voice_name)
        return voice_name

    def _model_cache_fingerprint(self, gguf_path: Path, speech_bin: Path | None = None) -> str:
        st = gguf_path.stat()
        parts = [f"{gguf_path.name}:{st.st_size}:{st.st_mtime_ns}"]
        if speech_bin is not None:
            try:
                bst = speech_bin.stat()
                parts.append(f"{speech_bin.parent.name}/{speech_bin.name}:{bst.st_size}:{bst.st_mtime_ns}")
            except OSError:
                parts.append(f"{speech_bin.parent.name}/{speech_bin.name}")
        raw = "|".join(parts).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:12]

    def _voice_cache_path(
        self, gguf_path: Path, embed_sha256: str, speech_bin: Path | None = None
    ) -> Path:
        TEMP_VOICE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        fp = self._model_cache_fingerprint(gguf_path, speech_bin)
        bucket = self._spec.voice_cache_bucket
        return TEMP_VOICE_CACHE_DIR / f"{bucket}_{fp}_{embed_sha256[:24]}.voice.gguf"

    def _voice_gguf_matches_engine(self, info: dict[str, Any]) -> bool:
        if info.get("voice_source") != "embedding":
            return False
        bucket = self._spec.voice_cache_bucket
        vm = str(info.get("voice_model") or "").strip().lower()
        gen = str(info.get("model_generation") or "").strip().lower()
        if bucket == "v5-pdd4":
            if vm and "pdd-4step" not in vm and "pdd4" not in vm:
                return False
            return not gen or gen == "v5"
        if bucket == "v5-pdd2":
            if vm and "pdd-2step" not in vm and "pdd2" not in vm:
                return False
            return not gen or gen == "v5"
        if bucket == "v5-sref":
            if vm and "pdd" in vm:
                return False
            return not gen or gen == "v5"
        if bucket == "v4.1-sref":
            if vm and "pdd" in vm:
                return False
            return not gen or gen == "v4.1"
        return True

    def inspect_speaker_embed_cache(
        self, cfg: AppConfig, embed_path: Path, sha256_hint: str | None = None
    ) -> dict[str, Any]:
        """Inspect whether a valid model-specific `.voice.gguf` cache entry exists."""
        bucket = self._spec.voice_cache_bucket
        speech_bin = self._speech_bin(cfg)
        gguf_path = self._gguf_path(cfg)
        if not gguf_path.is_file() or not embed_path.is_file():
            return {
                "cached": False,
                "needs_conversion": True,
                "cache_bucket": bucket,
                "cache_filename": None,
            }
        embed_sha256 = sha256_hint or hashlib.sha256(embed_path.read_bytes()).hexdigest()
        cache_path = self._voice_cache_path(gguf_path, embed_sha256, speech_bin)
        if not (cache_path.is_file() and cache_path.stat().st_size >= 24):
            return {
                "cached": False,
                "needs_conversion": True,
                "cache_bucket": bucket,
                "cache_filename": cache_path.name,
            }
        try:
            info = inspect_voice_gguf(cache_path)
            valid = self._voice_gguf_matches_engine(info)
        except Exception:
            valid = False
        return {
            "cached": valid,
            "needs_conversion": not valid,
            "cache_bucket": bucket,
            "cache_filename": cache_path.name,
        }

    def _format_voice_convert_error(self, detail: str, embed_path: Path) -> str:
        raw = (detail or "").strip()
        lower = raw.lower()
        sidecar = read_speaker_sidecar_meta(embed_path)
        sidecar_gen = (
            normalize_model_generation(sidecar.get("model_generation"))
            if sidecar and sidecar.get("model_generation")
            else None
        )
        expected_gen = expected_generation_for_engine(self.engine_id)
        gen_note = ""
        if sidecar_gen and expected_gen and sidecar_gen != expected_gen:
            gen_note = f"（メタ情報: {sidecar_gen} 系用 / 選択中: {self._display_name()}）"

        if "values a token" in lower or "speaker condition" in lower:
            return (
                f".speaker.safetensors の埋め込み次元が現在のモデル（{self._display_name()}）と一致しません{gen_note}。"
                f"対応世代の .speaker.safetensors を使用してください。（詳細: {raw}）"
            )
        if "not float32" in lower:
            return (
                ".speaker.safetensors の 'speaker_embedding' は float32 (F32) 形式である必要があります。"
                f"（詳細: {raw}）"
            )
        if "no tensor speaker_embedding" in lower or "not a speaker-inversion embedding" in lower:
            return (
                f".speaker.safetensors の形式が不正です（'speaker_embedding' テンソルを確認してください）。"
                f"（詳細: {raw}）"
            )
        return (
            f"{self._display_name()} 向けの .speaker.safetensors → .voice.gguf 変換に失敗しました{gen_note}: "
            f"{raw or 'unknown error'}"
        )

    def _convert_speaker_embed_to_voice_gguf(
        self,
        cfg: AppConfig,
        embed_path: str,
        sha256_hint: str | None,
        *,
        display_name: str | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> tuple[bytes, str, bool, Path]:
        src = Path(embed_path)
        if not src.is_file():
            raise FileNotFoundError(f"参照 .speaker.safetensors ファイルが見つかりません: {src}")
        ok, err = self.is_installed(cfg)
        if not ok:
            raise RuntimeError(err or "speech.cpp or GGUF is not installed")

        speech_bin = self._speech_bin(cfg)
        gguf_path = self._gguf_path(cfg)
        embed_sha256 = sha256_hint or hashlib.sha256(src.read_bytes()).hexdigest()
        cache_path = self._voice_cache_path(gguf_path, embed_sha256, speech_bin)
        label = display_name or src.name

        with _VOICE_CONVERT_LOCK:
            if cache_path.is_file() and cache_path.stat().st_size >= 24:
                cached = cache_path.read_bytes()
                cache_valid = False
                if cached[:4] == b"GGUF":
                    try:
                        info = inspect_voice_gguf(cache_path)
                        cache_valid = self._voice_gguf_matches_engine(info)
                    except Exception:
                        cache_valid = False
                if cache_valid:
                    print(
                        f"[voice-convert] {self.engine_id}: cache hit ({cache_path.name})",
                        flush=True,
                    )
                    return cached, embed_sha256, True, cache_path
                print(
                    f"[voice-convert] {self.engine_id}: invalidating stale/mismatched cache ({cache_path.name})",
                    flush=True,
                )
                cache_path.unlink(missing_ok=True)

            staged_input: Path | None = None
            tmp_out = TEMP_VOICE_CACHE_DIR / f".{cache_path.stem}.{uuid.uuid4().hex[:8]}.tmp.gguf"
            t_conv = time.perf_counter()
            _set_voice_conversion_status(
                active=True,
                engine=self.engine_id,
                cache_bucket=self._spec.voice_cache_bucket,
                filename=label,
            )
            if on_status is not None:
                try:
                    on_status(
                        f"{label} を {self._display_name()} 用 .voice.gguf へ初回変換中..."
                    )
                except Exception:
                    pass
            print(
                f"[voice-convert] {self.engine_id}: converting {label} -> {cache_path.name} (cpu)...",
                flush=True,
            )
            try:
                input_for_cli = src
                if not src.name.endswith(".speaker.safetensors"):
                    staged_input = TEMP_VOICE_CACHE_DIR / f".stage_{uuid.uuid4().hex[:10]}.speaker.safetensors"
                    shutil.copy2(src, staged_input)
                    input_for_cli = staged_input

                cmd = [
                    str(speech_bin),
                    "voice",
                    str(gguf_path),
                    str(input_for_cli),
                    str(tmp_out),
                    "--device",
                    "cpu",
                ]
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                res = subprocess.run(
                    cmd,
                    cwd=str(speech_bin.parent),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=60,
                    creationflags=creationflags,
                    check=False,
                )
                if res.returncode != 0 or not tmp_out.is_file() or tmp_out.stat().st_size < 24:
                    detail = (res.stderr or res.stdout or f"exit={res.returncode}").strip()
                    raise ValueError(self._format_voice_convert_error(detail, src))

                gguf_bytes = tmp_out.read_bytes()
                if gguf_bytes[:4] != b"GGUF":
                    raise ValueError(
                        self._format_voice_convert_error("出力ファイルが有効な GGUF ではありません。", src)
                    )
                info = inspect_voice_gguf(tmp_out)
                if not self._voice_gguf_matches_engine(info):
                    raise ValueError(
                        self._format_voice_convert_error(
                            f"生成された .voice.gguf のモデル情報（{info.get('voice_model')}）が対象エンジンと一致しません。",
                            src,
                        )
                    )
                if len(gguf_bytes) > SREF_MAX_WAV_BYTES:
                    mb = len(gguf_bytes) / (1024 * 1024)
                    raise ValueError(
                        f"変換後の .voice.gguf サイズ（{mb:.1f}MB）が speech.cpp の上限（25MB）を超えています。"
                    )
                tmp_out.replace(cache_path)
                elapsed_conv = time.perf_counter() - t_conv
                print(
                    f"[voice-convert] {self.engine_id}: converted {label} in {elapsed_conv:.2f}s ({len(gguf_bytes)} bytes)",
                    flush=True,
                )
                return gguf_bytes, embed_sha256, False, cache_path
            finally:
                _set_voice_conversion_status(active=False)
                tmp_out.unlink(missing_ok=True)
                if staged_input is not None:
                    staged_input.unlink(missing_ok=True)

    def _prepare_voice_gguf_for_sref(
        self,
        cfg: AppConfig,
        req: GenerateRequestData,
        *,
        on_status: Callable[[str], None] | None = None,
    ) -> tuple[bytes | None, str, str, bool | None]:
        if req.ref_kind == "speaker_embed":
            if not req.ref_path:
                raise FileNotFoundError("参照 .speaker.safetensors ファイルが見つかりません。")
            src = Path(req.ref_path)
            if not src.is_file():
                raise FileNotFoundError(f"参照 .speaker.safetensors ファイルが見つかりません: {src}")
            speech_bin = self._speech_bin(cfg)
            gguf_path = self._gguf_path(cfg)
            if req.ref_sha256 and gguf_path.is_file():
                voice_name = f"emb_{req.ref_sha256[:16]}"
                cache_path = self._voice_cache_path(gguf_path, req.ref_sha256, speech_bin)
                if (
                    voice_name in self._registered_voices
                    and cache_path.is_file()
                    and cache_path.stat().st_size >= 24
                ):
                    return None, voice_name, req.ref_sha256, True
            gguf_bytes, digest, cache_hit, _ = self._convert_speaker_embed_to_voice_gguf(
                cfg,
                req.ref_path,
                req.ref_sha256,
                display_name=req.ref_filename or src.name,
                on_status=on_status,
            )
            voice_name = f"emb_{digest[:16]}"
            if voice_name in self._registered_voices:
                return None, voice_name, digest, cache_hit
            return gguf_bytes, voice_name, digest, cache_hit

        if req.ref_kind == "voice_gguf":
            if not req.ref_path:
                raise FileNotFoundError("参照 .voice.gguf ファイルが見つかりません。")
            path = Path(req.ref_path)
            if not path.is_file():
                raise FileNotFoundError(f"参照 .voice.gguf ファイルが見つかりません: {path}")
            inspect_voice_gguf(path)
            size_bytes = path.stat().st_size
            if size_bytes > SREF_MAX_WAV_BYTES:
                mb = size_bytes / (1024 * 1024)
                raise ValueError(
                    f".voice.gguf ファイルサイズ（{mb:.1f}MB）が speech.cpp の上限（25MB）を超えています。"
                )
            if req.ref_sha256:
                voice_name = f"vgg_{req.ref_sha256[:16]}"
                if voice_name in self._registered_voices:
                    return None, voice_name, req.ref_sha256, None
            raw_bytes = path.read_bytes()
            digest = req.ref_sha256 or hashlib.sha256(raw_bytes).hexdigest()
            voice_name = f"vgg_{digest[:16]}"
            if voice_name in self._registered_voices:
                return None, voice_name, digest, None
            return raw_bytes, voice_name, digest, None

        raise ValueError(f"Unsupported ref_kind for voice GGUF preparation: {req.ref_kind}")

    def _ensure_voice_gguf_registered(
        self, voice_name: str, gguf_bytes: bytes, source_filename: str
    ) -> str:
        assert self._port is not None
        if voice_name in self._registered_voices:
            return voice_name

        url = f"http://{self._host}:{self._port}/speech/voices"
        resp = httpx.post(
            url,
            data={"task": "synthesis", "name": voice_name},
            files={"file": (source_filename, gguf_bytes, "application/octet-stream")},
            timeout=60.0,
        )
        if resp.status_code != 200:
            detail = resp.text
            try:
                err_json = resp.json()
                detail = err_json.get("error", {}).get("message") or detail
            except Exception:
                pass
            lower = detail.lower()
            if "already a voice" in lower:
                self._registered_voices.add(voice_name)
                return voice_name
            if "was made of an embedding for the model" in lower or "was made with the codec" in lower:
                raise ValueError(
                    f"この .voice.gguf は別世代/別モデル向けに作成されているため {self._display_name()} では使用できません。"
                    f"元の .speaker.safetensors を指定するか、対応モデルへ切り替えてください。（詳細: {detail}）"
                )
            if resp.status_code < 500:
                raise ValueError(f"speech.cpp への話者ファイル登録に失敗しました: {detail}")
            raise RuntimeError(f"speech.cpp error ({resp.status_code}): {detail}")

        self._registered_voices.add(voice_name)
        return voice_name

    @staticmethod
    def _draw_distinct_seed(exclude: set[int]) -> int:
        rng = random.SystemRandom()
        for _ in range(32):
            candidate = rng.randint(1, (1 << 53) - 1)
            if candidate not in exclude:
                return candidate
        return rng.randint(1, (1 << 53) - 1)

    def _run_pieces_once(
        self,
        cfg: AppConfig,
        req: GenerateRequestData,
        *,
        pieces: list[str],
        duration_scale: float,
        seed: int | None,
        keep_tail: bool,
        base_payload: dict[str, Any],
        ref_wav_bytes: bytes | None,
        ref_effective_sha: str | None,
        ref_voice_bytes: bytes | None = None,
        ref_voice_name: str | None = None,
        attempt_idx: int,
        strategy: str,
    ) -> dict[str, Any]:
        assert self._port is not None
        ecfg = self._ecfg(cfg)
        piece_wavs: list[bytes] = []
        effective_seed: int | None = int(seed) if seed is not None else None

        for piece_idx, piece_text in enumerate(pieces):
            piece_payload = dict(base_payload)
            piece_payload["input"] = piece_text
            if not self._supported_options or "duration_scale" in self._supported_options:
                piece_payload["duration_scale"] = float(duration_scale)
            if keep_tail and (not self._supported_options or "keep_tail" in self._supported_options):
                piece_payload["keep_tail"] = True
            if effective_seed is not None and (
                not self._supported_options or "seed" in self._supported_options
            ):
                piece_payload["seed"] = int(effective_seed)

            resp: httpx.Response | None = None
            need_relaunch = False
            for attempt in range(2):
                if attempt > 0 and need_relaunch:
                    self.unload()
                    self.ensure_loaded(cfg)
                    need_relaunch = False
                if req.ref_kind == "wav":
                    assert req.ref_path is not None and ref_effective_sha is not None
                    voice_name = f"ref_{ref_effective_sha[:16]}"
                    if voice_name in self._registered_voices:
                        piece_payload["voice"] = voice_name
                    else:
                        if ref_wav_bytes is None:
                            ref_wav_bytes, ref_effective_sha = self._prepare_wav_for_sref(
                                cfg, req.ref_path, req.ref_sha256
                            )
                        assert ref_wav_bytes is not None
                        piece_payload["voice"] = self._ensure_wav_voice_registered(
                            req.ref_path, ref_wav_bytes, ref_effective_sha
                        )
                elif req.ref_kind in ("speaker_embed", "voice_gguf"):
                    assert ref_voice_name is not None
                    if ref_voice_name in self._registered_voices:
                        piece_payload["voice"] = ref_voice_name
                    else:
                        if ref_voice_bytes is None:
                            ref_voice_bytes, ref_voice_name, ref_effective_sha, _ = (
                                self._prepare_voice_gguf_for_sref(cfg, req)
                            )
                        assert ref_voice_bytes is not None
                        if req.ref_filename:
                            raw_stem = req.ref_filename
                            lower_stem = raw_stem.lower()
                            for suf in (".speaker.safetensors", ".voice.gguf", ".safetensors", ".gguf"):
                                if lower_stem.endswith(suf):
                                    raw_stem = raw_stem[: -len(suf)]
                                    break
                            src_label = f"{raw_stem}.voice.gguf"
                        elif req.ref_path:
                            raw_stem = Path(req.ref_path).name
                            lower_stem = raw_stem.lower()
                            for suf in (".speaker.safetensors", ".voice.gguf", ".safetensors", ".gguf"):
                                if lower_stem.endswith(suf):
                                    raw_stem = raw_stem[: -len(suf)]
                                    break
                            src_label = f"{raw_stem}.voice.gguf"
                        else:
                            src_label = f"{ref_voice_name}.voice.gguf"
                        piece_payload["voice"] = self._ensure_voice_gguf_registered(
                            ref_voice_name, ref_voice_bytes, src_label
                        )
                url = f"http://{self._host}:{self._port}/v1/audio/speech"
                try:
                    resp = httpx.post(url, json=piece_payload, timeout=300.0)
                    if resp.status_code >= 500 and attempt == 0:
                        need_relaunch = True
                        continue
                    if (
                        attempt == 0
                        and req.ref_kind in ("wav", "speaker_embed", "voice_gguf")
                        and resp.status_code in (400, 404)
                    ):
                        detail = resp.text
                        try:
                            detail = resp.json().get("error", {}).get("message") or detail
                        except Exception:
                            pass
                        lower = detail.lower()
                        if "voice" in lower or "not found" in lower or "unknown" in lower:
                            failed_voice = piece_payload.get("voice")
                            if failed_voice:
                                self._registered_voices.discard(str(failed_voice))
                            need_relaunch = False
                            continue
                    break
                except httpx.RequestError as exc:
                    if attempt == 0:
                        need_relaunch = True
                        continue
                    logs = self._recent_logs()
                    self.unload()
                    msg = f"speech.cpp connection error: {exc}"
                    if logs:
                        msg += f"\n{logs}"
                    self._last_error = msg
                    raise RuntimeError(msg) from exc

            assert resp is not None
            if resp.status_code != 200:
                detail = resp.text
                try:
                    err_json = resp.json()
                    detail = err_json.get("error", {}).get("message") or detail
                except Exception:
                    pass
                if resp.status_code >= 500 or (self._proc is not None and self._proc.poll() is not None):
                    logs = self._recent_logs()
                    self.unload()
                    if logs:
                        detail = f"{detail}\n{logs}"
                self._last_error = f"speech.cpp error ({resp.status_code}): {detail}"
                if 400 <= resp.status_code < 500:
                    raise ValueError(self._last_error)
                raise RuntimeError(self._last_error)

            chunk_bytes = resp.content
            if len(chunk_bytes) < 44 or chunk_bytes[:4] != b"RIFF" or chunk_bytes[8:12] != b"WAVE":
                raise RuntimeError("speech.cpp returned invalid WAV data.")
            piece_wavs.append(chunk_bytes)

            if piece_idx == 0 and effective_seed is None:
                resp_seed = resp.headers.get("X-Speech-Seed")
                if resp_seed:
                    try:
                        effective_seed = int(resp_seed)
                    except ValueError:
                        pass

        if len(piece_wavs) > 1:
            wav_bytes = join_sentence_wavs(
                piece_wavs,
                pause_sec=ecfg.sentence_pause_sec,
            )
        else:
            wav_bytes = piece_wavs[0]

        if self._spec.supports_codec_decoder:
            wav_bytes = apply_peak_headroom(wav_bytes, max_peak_db=-1.0)

        data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        if data.size == 0:
            raise RuntimeError("speech.cpp returned empty audio.")
        rms = float(np.sqrt(np.mean(np.square(data))))
        if rms <= 1e-6:
            raise RuntimeError("speech.cpp returned silent audio.")

        tail_info = inspect_tail_cutoff(
            data,
            int(sr),
            last50_thresh_db=float(getattr(ecfg, "tail_guard_last50_db", -28.0)),
            rel_thresh_db=float(getattr(ecfg, "tail_guard_rel_db", 14.0)),
        )
        return {
            "wav_bytes": wav_bytes,
            "data": data,
            "sr": int(sr),
            "seed": effective_seed,
            "duration_scale": float(duration_scale),
            "sentence_count": len(piece_wavs),
            "tail_info": tail_info,
            "attempt_idx": attempt_idx,
            "strategy": strategy,
            "ref_wav_bytes": ref_wav_bytes,
            "ref_effective_sha": ref_effective_sha,
            "ref_voice_bytes": ref_voice_bytes,
            "ref_voice_name": ref_voice_name,
        }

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

        ref_wav_bytes: bytes | None = None
        ref_effective_sha: str | None = None
        ref_voice_bytes: bytes | None = None
        ref_voice_name: str | None = None
        voice_gguf_cache_hit: bool | None = None
        sref: str | None = None
        voice_caption: str | None = None
        if req.ref_kind == "wav":
            if not req.ref_path:
                raise FileNotFoundError("参照WAVファイルが見つかりません。")
            ref_wav_bytes, ref_effective_sha = self._prepare_wav_for_sref(
                cfg, req.ref_path, req.ref_sha256
            )
        elif req.ref_kind in ("speaker_embed", "voice_gguf"):
            (
                ref_voice_bytes,
                ref_voice_name,
                ref_effective_sha,
                voice_gguf_cache_hit,
            ) = self._prepare_voice_gguf_for_sref(cfg, req, on_status=on_status)
        elif self._spec.supports_sref:
            sref = (req.sref or "").strip()
            if not sref:
                raise ValueError("sref シードまたはブレンドを指定してください（例: sref:12345）。")
            if not sref.startswith("sref:"):
                sref = f"sref:{sref}"
        elif self._spec.supports_voice_caption:
            voice_caption = (req.voice_caption or "").strip() or None
            if not voice_caption:
                raise ValueError(
                    f"{self._display_name()} では参照音声（.wav / .speaker.safetensors / .voice.gguf / 声ライブラリ）または Voice Caption（言葉での声指定）を指定してください。"
                )
        else:
            raise ValueError(
                f"{self._display_name()} では参照音声（.wav / .speaker.safetensors / .voice.gguf）を指定してください。"
            )

        self.ensure_loaded(cfg)
        assert self._port is not None

        ecfg = self._ecfg(cfg)
        proc_text = strip_outer_brackets(text) if ecfg.strip_outer_brackets else text
        if not proc_text:
            proc_text = text

        p = req.params or {}
        split_candidates = split_japanese_sentences(proc_text) or [proc_text]
        scope_tagged = has_scope_tags(proc_text)
        long_dialogue_split = False
        effective_split_mode = "off"

        if self._is_v5:
            auto_split_multi = bool(
                getattr(ecfg, "auto_split_multi_sentence", True)
                and not ecfg.client_sentence_split
                and len(split_candidates) >= 2
                and not scope_tagged
            )
            use_split = bool(ecfg.client_sentence_split or auto_split_multi)
            initial_pieces = list(split_candidates) if use_split else [proc_text]
        else:
            auto_split_multi = False
            req_split_mode = p.get("split_mode")
            if req_split_mode in ("off", "sentence", "long_110"):
                effective_split_mode = str(req_split_mode)
            elif "client_sentence_split" in p and p.get("client_sentence_split") is not None:
                effective_split_mode = "sentence" if bool(p.get("client_sentence_split")) else "off"
            else:
                cfg_mode = getattr(ecfg, "split_mode", None)
                if cfg_mode in ("off", "sentence", "long_110"):
                    effective_split_mode = str(cfg_mode)
                else:
                    effective_split_mode = "sentence" if bool(ecfg.client_sentence_split) else "off"

            if effective_split_mode == "sentence":
                initial_pieces = list(split_candidates)
                use_split = True
            elif effective_split_mode == "long_110":
                long_pieces, long_dialogue_split = split_long_japanese_text(
                    proc_text,
                    line_type=req.line_type,
                    max_chars=110,
                    dialogue_emergency_chars=120,
                )
                initial_pieces = long_pieces or [proc_text]
                use_split = len(initial_pieces) > 1
            else:
                initial_pieces = [proc_text]
                use_split = False

        split_candidates_proc = list(split_candidates)

        if ecfg.strip_trailing_period:
            initial_pieces = [strip_trailing_japanese_period(s) for s in initial_pieces]
            split_candidates_proc = [strip_trailing_japanese_period(s) for s in split_candidates_proc]

        instructions = (req.style_caption or "").strip() or None

        base_payload: dict[str, Any] = {
            "input": initial_pieces[0],
            "voice": sref or ("none" if voice_caption else ""),
            "response_format": "wav",
        }
        if voice_caption:
            base_payload["voice_caption"] = voice_caption
        if instructions:
            base_payload["instructions"] = instructions

        optional_map: dict[str, tuple[str, Any]] = {
            "seed": ("seed", int),
            "duration_scale": ("duration_scale", float),
        }
        if self._spec.supports_steps:
            optional_map["num_steps"] = ("steps", int)
            optional_map["steps"] = ("steps", int)
        if self._spec.supports_cfg:
            optional_map["cfg_scale_text"] = ("cfg_scale_text", float)
            optional_map["cfg_scale_speaker"] = ("cfg_scale_speaker", float)
            if self._is_v5:
                optional_map["cfg_scale_tag"] = ("cfg_scale_tag", float)
                if voice_caption:
                    optional_map["cfg_scale_voice"] = ("cfg_scale_voice_caption", float)
                    optional_map["cfg_scale_voice_caption"] = ("cfg_scale_voice_caption", float)
            if instructions:
                optional_map["cfg_scale_style"] = ("cfg_scale_instructions", float)
                optional_map["cfg_scale_instructions"] = ("cfg_scale_instructions", float)

        used_params: dict[str, Any] = {}
        for src_key, (dst_key, caster) in optional_map.items():
            val = p.get(src_key)
            if val is None or str(val).strip() == "":
                continue
            casted = caster(val)
            if dst_key == "seed" and casted < 0:
                raise ValueError("seed は 0 以上の整数を指定してください。")
            if dst_key == "steps" and casted < 1:
                raise ValueError("steps は 1 以上の整数を指定してください。")
            if dst_key == "duration_scale" and casted <= 0:
                raise ValueError("duration_scale は 0 より大きい値を指定してください。")
            # Only forward if supported or if /v1/models didn't enumerate options
            if not self._supported_options or dst_key in self._supported_options:
                base_payload[dst_key] = casted
            used_params[dst_key] = casted

        if "duration_scale" not in used_params:
            default_dur = round(
                max(0.5, min(2.0, float(getattr(ecfg, "default_duration_scale", 1.05)))),
                3,
            )
            used_params["duration_scale"] = default_dur

        if self._spec.supports_codec_decoder:
            requested_decoder = str(
                p.get("codec_decoder")
                or getattr(ecfg, "codec_decoder", None)
                or self._spec.default_codec_decoder
                or "w384-48k"
            ).strip()
            allowed_decoders = self._supported_decoder_choices or list(VALID_CODEC_DECODERS)
            if requested_decoder not in allowed_decoders:
                raise ValueError(
                    f"未対応の codec_decoder です: {requested_decoder}（対応: {', '.join(allowed_decoders)}）"
                )
            if not self._supported_options or "codec_decoder" in self._supported_options:
                base_payload["codec_decoder"] = requested_decoder
            used_params["codec_decoder"] = requested_decoder

        voice_stable_requested = bool(p.get("voice_stable", False))
        voice_stable_applied = False
        if (
            self._spec.supports_voice_stable
            and voice_stable_requested
            and (not self._supported_options or "voice_stable" in self._supported_options)
        ):
            base_payload["voice_stable"] = True
            voice_stable_applied = True
        used_params["voice_stable"] = voice_stable_applied

        keep_tail = (
            bool(p["keep_tail"])
            if "keep_tail" in p and p["keep_tail"] is not None
            else bool(getattr(ecfg, "keep_tail", False))
        )
        guard_enabled = (
            bool(p["tail_guard_enabled"])
            if "tail_guard_enabled" in p and p["tail_guard_enabled"] is not None
            else bool(getattr(ecfg, "tail_guard_enabled", True))
        )
        max_retries = (
            max(0, min(2, int(getattr(ecfg, "tail_guard_max_retries", 2))))
            if guard_enabled
            else 0
        )

        init_dur = float(used_params["duration_scale"])
        init_seed: int | None = int(used_params["seed"]) if "seed" in used_params else None

        t0 = time.perf_counter()
        attempt0 = self._run_pieces_once(
            cfg,
            req,
            pieces=initial_pieces,
            duration_scale=init_dur,
            seed=init_seed,
            keep_tail=keep_tail,
            base_payload=base_payload,
            ref_wav_bytes=ref_wav_bytes,
            ref_effective_sha=ref_effective_sha,
            ref_voice_bytes=ref_voice_bytes,
            ref_voice_name=ref_voice_name,
            attempt_idx=0,
            strategy="initial",
        )
        ref_wav_bytes = attempt0.get("ref_wav_bytes", ref_wav_bytes)
        ref_effective_sha = attempt0.get("ref_effective_sha", ref_effective_sha)
        ref_voice_bytes = attempt0.get("ref_voice_bytes", ref_voice_bytes)
        ref_voice_name = attempt0.get("ref_voice_name", ref_voice_name)

        best = attempt0
        used_seeds: set[int] = set()
        if attempt0["seed"] is not None:
            used_seeds.add(int(attempt0["seed"]))
        retries_done = 0
        retry_strategies: list[str] = []

        if best["tail_info"]["is_tail_cut"] and max_retries >= 1:
            r1_seed = self._draw_distinct_seed(used_seeds)
            used_seeds.add(r1_seed)
            if init_dur < 1.05:
                r1_dur = 1.05
            elif init_dur <= 1.07:
                r1_dur = round(min(1.07, init_dur + 0.02), 3)
            else:
                r1_dur = init_dur
            a1 = self._run_pieces_once(
                cfg,
                req,
                pieces=initial_pieces,
                duration_scale=r1_dur,
                seed=r1_seed,
                keep_tail=keep_tail,
                base_payload=base_payload,
                ref_wav_bytes=ref_wav_bytes,
                ref_effective_sha=ref_effective_sha,
                ref_voice_bytes=ref_voice_bytes,
                ref_voice_name=ref_voice_name,
                attempt_idx=1,
                strategy="new_seed",
            )
            retries_done += 1
            retry_strategies.append("new_seed")
            if a1["seed"] is not None:
                used_seeds.add(int(a1["seed"]))
            if a1["tail_info"]["last_50ms_db"] < best["tail_info"]["last_50ms_db"]:
                best = a1

        if best["tail_info"]["is_tail_cut"] and max_retries >= 2:
            r2_seed = self._draw_distinct_seed(used_seeds)
            used_seeds.add(r2_seed)
            can_split_fallback = (
                not use_split
                and len(split_candidates_proc) >= 2
                and not scope_tagged
                and not (
                    not self._is_v5
                    and effective_split_mode == "long_110"
                    and str(req.line_type or "").strip().lower() == "dialogue"
                )
            )
            r2_pieces = split_candidates_proc if can_split_fallback else initial_pieces
            r2_strategy = "split_fallback" if can_split_fallback else "new_seed_2"
            r2_dur = max(1.05, min(1.07, init_dur)) if init_dur <= 1.07 else init_dur
            a2 = self._run_pieces_once(
                cfg,
                req,
                pieces=r2_pieces,
                duration_scale=r2_dur,
                seed=r2_seed,
                keep_tail=keep_tail,
                base_payload=base_payload,
                ref_wav_bytes=ref_wav_bytes,
                ref_effective_sha=ref_effective_sha,
                ref_voice_bytes=ref_voice_bytes,
                ref_voice_name=ref_voice_name,
                attempt_idx=2,
                strategy=r2_strategy,
            )
            retries_done += 1
            retry_strategies.append(r2_strategy)
            if a2["tail_info"]["last_50ms_db"] < best["tail_info"]["last_50ms_db"]:
                best = a2

        elapsed = time.perf_counter() - t0
        wav_bytes = best["wav_bytes"]
        data = best["data"]
        sr = int(best["sr"])

        if best["seed"] is not None:
            used_params["seed"] = int(best["seed"])
        used_params["duration_scale"] = best["duration_scale"]
        used_params["keep_tail"] = keep_tail
        used_params["strip_outer_brackets"] = bool(ecfg.strip_outer_brackets)
        used_params["auto_clean_ref_wav"] = bool(ecfg.auto_clean_ref_wav)
        used_params["sentence_count"] = best["sentence_count"]
        used_params["auto_split_applied"] = bool(auto_split_multi)
        if not self._is_v5:
            used_params["split_mode"] = effective_split_mode
            used_params["long_dialogue_split"] = bool(long_dialogue_split)
            if long_dialogue_split:
                used_params["long_dialogue_char_count"] = len(proc_text)
        if best["sentence_count"] > 1:
            used_params["sentence_pause_sec"] = float(ecfg.sentence_pause_sec)
        used_params["tail_guard_enabled"] = guard_enabled
        used_params["tail_last_50ms_db"] = best["tail_info"]["last_50ms_db"]
        used_params["tail_utterance_median_db"] = best["tail_info"]["utterance_median_db"]
        used_params["tail_trailing_silence_sec"] = best["tail_info"]["trailing_silence_sec"]
        used_params["tail_retry_count"] = retries_done
        used_params["tail_retry_strategies"] = retry_strategies
        used_params["tail_retry_adopted_attempt"] = best["attempt_idx"]
        used_params["tail_cut_suspect"] = bool(best["tail_info"]["is_tail_cut"])
        if req.ref_kind == "speaker_embed" and voice_gguf_cache_hit is not None:
            used_params["voice_gguf_cache_hit"] = bool(voice_gguf_cache_hit)
        if req.ref_kind in ("speaker_embed", "voice_gguf") and ref_voice_name:
            used_params["voice_name"] = ref_voice_name

        gen_id = uuid.uuid4().hex[:14]
        target_path = Path(req.output_path) if req.output_path else None
        if target_path is not None:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_wav = target_path.with_name(
                f".{target_path.stem}.{uuid.uuid4().hex[:8]}.tmp.wav"
            )
            tmp_wav.write_bytes(wav_bytes)
            tmp_wav.replace(target_path)
            out_wav = target_path
        else:
            out_wav = wav_path_for(gen_id)
            out_wav.write_bytes(wav_bytes)
        duration_sec = float(len(data)) / float(sr) if sr > 0 else 0.0
        used_params["device"] = str(getattr(ecfg, "device", None) or self._spec.device_mode)
        used_params["rtfx"] = round(duration_sec / elapsed, 2) if elapsed > 0 else 0.0

        model_name = self._gguf_path(cfg).name
        if target_path is None:
            save_temp_meta(
                gen_id,
                {
                    "engine": self.engine_id,
                    "model_id": model_name,
                    "text": text,
                    "voice_caption": voice_caption,
                    "style_caption": instructions,
                    "sref": sref,
                    "ref_kind": req.ref_kind,
                    "ref_filename": req.ref_filename,
                    "ref_source": req.ref_source,
                    "ref_library_id": req.ref_library_id,
                    "ref_sha256": ref_effective_sha or req.ref_sha256,
                    "ref_temp_path": req.ref_path,
                    "params": used_params,
                    "sample_rate": int(sr),
                    "duration_sec": round(duration_sec, 3),
                    "elapsed_sec": round(elapsed, 3),
                },
            )
        return GenerateResultData(
            generation_id=gen_id,
            engine=self.engine_id,
            model_id=model_name,
            wav_path=str(out_wav),
            sample_rate=int(sr),
            duration_sec=round(duration_sec, 3),
            elapsed_sec=round(elapsed, 3),
            used_params=used_params,
        )
