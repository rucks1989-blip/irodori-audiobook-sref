from __future__ import annotations

import gc
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from ..config import HF_CACHE_DIR, ROOT_DIR, AppConfig
from ..temp_store import save_temp_meta, wav_path_for
from .base import GenerateRequestData, GenerateResultData

_VENDOR_IRODORI = ROOT_DIR / "vendor" / "Irodori-TTS"


def _ensure_irodori_on_path() -> None:
    if _VENDOR_IRODORI.exists() and str(_VENDOR_IRODORI) not in sys.path:
        sys.path.insert(0, str(_VENDOR_IRODORI))


class V5Engine:
    """Aratako/Irodori-TTS v5-Small (PyTorch BF16) real inference engine."""

    engine_id = "v5-small"

    def __init__(self) -> None:
        self._runtime: Any = None
        self._checkpoint_path: str | None = None
        self._last_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._runtime is not None

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def is_installed(self, cfg: AppConfig) -> tuple[bool, str | None]:
        _ensure_irodori_on_path()
        try:
            import torch  # noqa: F401
            import irodori_tts.inference_runtime  # noqa: F401
        except Exception as exc:
            return False, f"v5 runtime dependency missing: {exc}"
        return True, None

    def ensure_loaded(self, cfg: AppConfig) -> None:
        if self._runtime is not None:
            return
        os.environ["HF_HOME"] = str(HF_CACHE_DIR)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
        _ensure_irodori_on_path()

        try:
            import torch
            from irodori_tts.inference_runtime import (
                InferenceRuntime,
                RuntimeKey,
                download_hf_checkpoint,
            )

            if cfg.v5.model_device.startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError("CUDA is not available in PyTorch, cannot run v5-small on CUDA.")

            ckpt_path = download_hf_checkpoint(cfg.v5.hf_repo)
            key = RuntimeKey(
                checkpoint=ckpt_path,
                model_device=cfg.v5.model_device,
                codec_repo=cfg.v5.codec_repo,
                model_precision=cfg.v5.model_precision,
                codec_device=cfg.v5.codec_device,
                codec_precision=cfg.v5.codec_precision,
            )
            self._runtime = InferenceRuntime.from_key(key)
            self._checkpoint_path = ckpt_path
            self._last_error = None
        except Exception as exc:
            self._last_error = str(exc)
            raise

    def unload(self) -> None:
        if self._runtime is not None:
            try:
                self._runtime.unload()
            except Exception:
                pass
            self._runtime = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass

    def generate(self, cfg: AppConfig, req: GenerateRequestData) -> GenerateResultData:
        text = (req.text or "").strip()
        if not text:
            raise ValueError("テストセリフを入力してください。")

        ref_wav: str | None = None
        ref_embed: str | None = None
        if req.ref_kind == "wav":
            if not req.ref_path or not Path(req.ref_path).is_file():
                raise FileNotFoundError("参照WAVファイルが見つかりません。")
            ref_wav = req.ref_path
            voice_caption = None
        elif req.ref_kind == "speaker_embed":
            if not req.ref_path or not Path(req.ref_path).is_file():
                raise FileNotFoundError("参照 .speaker.safetensors ファイルが見つかりません。")
            if not req.ref_path.lower().endswith(".speaker.safetensors"):
                raise ValueError("Speaker Inversion ファイルは .speaker.safetensors 拡張子である必要があります。")
            ref_embed = req.ref_path
            voice_caption = None
        elif req.ref_kind == "voice_gguf":
            raise ValueError(
                ".voice.gguf は v5-Sref / v4.1-Sref (speech.cpp) 専用です。"
                "v5-Small (PyTorch) では .speaker.safetensors または .wav を使用してください。"
            )
        else:
            voice_caption = (req.voice_caption or "").strip() or None

        self.ensure_loaded(cfg)
        _ensure_irodori_on_path()
        import torch
        from irodori_tts.inference_runtime import SamplingRequest, save_wav

        if ref_embed is not None:
            from irodori_tts.speaker_inversion import (
                load_speaker_inversion_payload,
                normalize_speaker_embedding_tensor,
            )

            expected_dim = int(self._runtime.model_cfg.speaker_dim)
            actual_shape: Any = "不明"
            actual_dim: Any = "不明"
            payload: dict[str, Any] | None = None
            emb: Any = None
            try:
                payload = load_speaker_inversion_payload(ref_embed)
                emb = payload["speaker_embedding"]
                actual_shape = tuple(emb.shape)
                if emb.ndim >= 1:
                    actual_dim = int(emb.shape[-1])
                normalize_speaker_embedding_tensor(emb, speaker_dim=expected_dim)
            except Exception as exc:
                raise ValueError(
                    f".speaker.safetensors の形式または次元が現在のモデル（v5-Small）と一致しません"
                    f"（ファイル側: shape={actual_shape}, dim={actual_dim} / "
                    f"v5-Small 要求: dim={expected_dim}）。"
                    f"別世代モデル（例: v4系）で作成されたファイルの可能性があります。"
                    f"v5-Small 対応の .speaker.safetensors を使用してください。（詳細: {exc}）"
                ) from exc
            finally:
                del payload, emb

        style_caption = (req.style_caption or "").strip() or None
        p = req.params or {}

        seed_val = p.get("seed")
        if seed_val is not None and str(seed_val).strip() != "":
            seed_int = int(seed_val)
        else:
            seed_int = None

        num_steps = int(p.get("num_steps", 40))
        cfg_scale_text = float(p.get("cfg_scale_text", 3.0))
        cfg_scale_voice = float(p.get("cfg_scale_voice", 3.0))
        cfg_scale_speaker = float(p.get("cfg_scale_speaker", 5.0))
        cfg_scale_style = float(p.get("cfg_scale_style", 5.0))
        cfg_scale_tag = float(p.get("cfg_scale_tag", 2.0))
        duration_scale = float(p.get("duration_scale", 1.0))

        sampling_req = SamplingRequest(
            text=text,
            voice_caption=voice_caption,
            style_caption=style_caption,
            ref_wav=ref_wav,
            ref_embed=ref_embed,
            seed=seed_int,
            num_steps=num_steps,
            cfg_scale_text=cfg_scale_text,
            cfg_scale_speaker=cfg_scale_speaker,
            cfg_scale_voice=cfg_scale_voice,
            cfg_scale_style=cfg_scale_style,
            cfg_scale_tag=cfg_scale_tag,
            duration_scale=duration_scale,
        )

        gen_id = uuid.uuid4().hex[:14]
        target_path = Path(req.output_path) if req.output_path else None
        tmp_out_wav: Path | None = None
        result: Any = None
        sample_rate = 0
        used_seed = seed_int
        t0 = time.perf_counter()

        try:
            try:
                with torch.inference_mode():
                    result = self._runtime.synthesize(sampling_req)
            except ValueError as exc:
                self._last_error = str(exc)
                raise ValueError(f"v5-small 推論パラメータ/参照エラー: {exc}") from exc
            except Exception as exc:
                self._last_error = str(exc)
                raise

            sample_rate = int(result.sample_rate)
            res_seed = getattr(result, "used_seed", None)
            if res_seed is not None:
                used_seed = res_seed

            if target_path is not None:
                target_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_out_wav = target_path.with_name(
                    f".{target_path.stem}.{uuid.uuid4().hex[:8]}.tmp.wav"
                )
                save_wav(tmp_out_wav, result.audio, sample_rate)
                out_wav = tmp_out_wav
            else:
                out_wav = wav_path_for(gen_id)
                save_wav(out_wav, result.audio, sample_rate)
        finally:
            if result is not None:
                del result
            del sampling_req
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

        elapsed = time.perf_counter() - t0

        try:
            info = sf.info(str(out_wav))
            duration_sec = float(info.frames) / float(info.samplerate) if info.samplerate > 0 else 0.0
            wav_data, _ = sf.read(str(out_wav), dtype="float32")
            if wav_data.size == 0 or float(np.sqrt(np.mean(np.square(wav_data)))) <= 1e-6:
                raise RuntimeError("v5-small generated empty or silent audio.")
            if target_path is not None:
                out_wav.replace(target_path)
                out_wav = target_path
        except Exception:
            if tmp_out_wav is not None:
                tmp_out_wav.unlink(missing_ok=True)
            raise

        used_params = {
            "seed": used_seed,
            "num_steps": num_steps,
            "cfg_scale_text": cfg_scale_text,
            "cfg_scale_voice": cfg_scale_voice,
            "cfg_scale_style": cfg_scale_style,
            "cfg_scale_tag": cfg_scale_tag,
            "duration_scale": duration_scale,
            "precision": cfg.v5.model_precision,
        }
        if ref_wav is not None or ref_embed is not None:
            used_params["cfg_scale_speaker"] = cfg_scale_speaker

        if target_path is None:
            save_temp_meta(
                gen_id,
                {
                    "engine": self.engine_id,
                    "model_id": cfg.v5.hf_repo,
                    "text": text,
                    "voice_caption": voice_caption,
                    "style_caption": style_caption,
                    "sref": None,
                    "ref_kind": req.ref_kind,
                    "ref_filename": req.ref_filename,
                    "ref_source": req.ref_source,
                    "ref_library_id": req.ref_library_id,
                    "ref_sha256": req.ref_sha256,
                    "ref_temp_path": req.ref_path,
                    "params": used_params,
                    "sample_rate": sample_rate,
                    "duration_sec": round(duration_sec, 3),
                    "elapsed_sec": round(elapsed, 3),
                },
            )
        return GenerateResultData(
            generation_id=gen_id,
            engine=self.engine_id,
            model_id=cfg.v5.hf_repo,
            wav_path=str(out_wav),
            sample_rate=sample_rate,
            duration_sec=round(duration_sec, 3),
            elapsed_sec=round(elapsed, 3),
            used_params=used_params,
        )
