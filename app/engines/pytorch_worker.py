"""Isolated resident Python HTTP worker for selectable PyTorch (CUDA) Irodori-TTS models.

Runs in its own OS process so terminating the worker guarantees 100% VRAM release
under Windows WDDM and complete isolation of PDD monkey-patches from RF / MeanFlow.
"""

from __future__ import annotations

import argparse
import gc
import io
import math
import os
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..config import HF_CACHE_DIR, ROOT_DIR, SREF_V5_WEIGHTS_DIR
from ..sref_preprocess import apply_peak_headroom, strip_outer_brackets
from ..sref_pytorch import resolve_sref_embedding, save_speaker_embedding_file
from .registry import PYTORCH_DECODERS, PYTORCH_MODELS

# Set HuggingFace cache env vars before any huggingface_hub / irodori_tts imports.
os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")

_VENDOR_IRODORI = ROOT_DIR / "vendor" / "Irodori-TTS"
if _VENDOR_IRODORI.exists() and str(_VENDOR_IRODORI) not in sys.path:
    sys.path.insert(0, str(_VENDOR_IRODORI))


def _ensure_irodori_on_path() -> None:
    if _VENDOR_IRODORI.exists() and str(_VENDOR_IRODORI) not in sys.path:
        sys.path.insert(0, str(_VENDOR_IRODORI))


def _vram_stats() -> dict[str, float | None]:
    try:
        import torch

        if torch.cuda.is_available():
            return {
                "allocated_mb": round(torch.cuda.memory_allocated() / (1024 * 1024), 1),
                "reserved_mb": round(torch.cuda.memory_reserved() / (1024 * 1024), 1),
                "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
            }
    except Exception:
        pass
    return {"allocated_mb": None, "reserved_mb": None, "peak_allocated_mb": None}


def _to_dbfs(peak: float) -> float | None:
    if peak <= 1e-9 or not math.isfinite(peak):
        return None
    return round(20.0 * math.log10(peak), 2)


def write_audio_with_peak_headroom(
    audio_tensor: Any,
    sample_rate: int,
    output_path: Path,
    *,
    peak_headroom_db: float | None = -1.0,
) -> dict[str, Any]:
    """Apply proportional peak headroom on float32 waveform BEFORE PCM_16 quantization."""
    arr = audio_tensor.detach().to(device="cpu").float().numpy()
    if arr.ndim == 2:
        # (channels, samples) -> (samples, channels)
        if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1]:
            arr = arr.T
    elif arr.ndim == 1:
        arr = arr[:, None]
    else:
        raise ValueError(f"Unexpected audio tensor shape: {tuple(arr.shape)}")

    if arr.size == 0 or int(sample_rate) <= 0:
        raise RuntimeError("Generated audio buffer is empty.")
    if not np.all(np.isfinite(arr)):
        raise RuntimeError("Generated audio contains NaN or Inf values.")

    peak_before = float(np.max(np.abs(arr)))
    rms = float(np.sqrt(np.mean(np.square(arr))))
    if rms <= 1e-6:
        raise RuntimeError("PyTorch engine generated empty or silent audio.")

    if peak_headroom_db is not None:
        raw_buf = io.BytesIO()
        sf.write(raw_buf, arr, int(sample_rate), subtype="FLOAT", format="WAV")
        protected_bytes = apply_peak_headroom(
            raw_buf.getvalue(), max_peak_db=float(peak_headroom_db)
        )
        protected_arr, sr_out = sf.read(
            io.BytesIO(protected_bytes), dtype="float32", always_2d=True
        )
    else:
        protected_arr, sr_out = arr, int(sample_rate)

    peak_after = float(np.max(np.abs(protected_arr)))
    attenuated = peak_after < peak_before - 1e-5
    pcm_arr = np.clip(protected_arr, -1.0, 1.0)
    if pcm_arr.ndim == 2 and pcm_arr.shape[1] == 1:
        pcm_arr = pcm_arr[:, 0]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.stem}.{uuid.uuid4().hex[:8]}.tmp.wav")
    try:
        sf.write(str(tmp_path), pcm_arr, int(sr_out), subtype="PCM_16", format="WAV")
        tmp_path.replace(output_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    duration_sec = float(pcm_arr.shape[0]) / float(sr_out)
    return {
        "sample_rate": int(sr_out),
        "duration_sec": round(duration_sec, 3),
        "peak_before_db": _to_dbfs(peak_before),
        "peak_after_db": _to_dbfs(peak_after),
        "peak_attenuated": bool(attenuated),
        "peak_headroom_db": peak_headroom_db,
    }


def _pdd_schedule(steps: int, torch_mod: Any) -> Any:
    """Cosine time grid used in DeNA PDD training, from noise (t=1) to data (t=0)."""
    grid = torch_mod.cos(torch_mod.arange(129, dtype=torch_mod.float64) * math.pi / 256)
    grid[0], grid[-1] = 1.0, 0.0
    return grid.float()[:: 128 // int(steps)]


class _WorkerState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.runtime: Any = None
        self.loaded_config: dict[str, Any] | None = None
        self.orig_dit_cls: Any = None
        self.orig_sample_fn: Any = None
        self.patched_kind: str | None = None

    def _restore_patches(self) -> None:
        if self.patched_kind is None:
            return
        try:
            _ensure_irodori_on_path()
            import irodori_tts.checkpoint as ckpt_mod
            import irodori_tts.generation as gen_mod

            if self.orig_dit_cls is not None:
                ckpt_mod.TextToLatentRFDiT = self.orig_dit_cls
            if self.orig_sample_fn is not None:
                gen_mod.sample_euler_rf_cfg = self.orig_sample_fn
        except Exception:
            pass
        self.patched_kind = None

    def _apply_pdd_patch_if_needed(self, model_kind: str) -> None:
        self._restore_patches()
        if model_kind not in ("pdd4", "pdd2"):
            return
        steps = 4 if model_kind == "pdd4" else 2
        _ensure_irodori_on_path()
        import irodori_tts.checkpoint as ckpt_mod
        import irodori_tts.generation as gen_mod
        import torch

        if self.orig_dit_cls is None:
            self.orig_dit_cls = ckpt_mod.TextToLatentRFDiT
        if self.orig_sample_fn is None:
            self.orig_sample_fn = gen_mod.sample_euler_rf_cfg

        base_cls = self.orig_dit_cls

        class PDDModel(base_cls):  # type: ignore[valid-type, misc]
            """Holds one velocity head per sampling step in the output layer."""

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                out = self.out_proj
                self.out_proj = torch.nn.Linear(out.in_features, steps * out.out_features)

        @torch.inference_mode()
        def sample_pdd(
            model: Any,
            conditions: Any,
            latent_mask: Any,
            *,
            initial_noise: Any,
            use_context_kv_cache: bool = True,
            step_callback: Any = None,
            **_: Any,
        ) -> Any:
            x = initial_noise.float()
            context = model.project_context(conditions) if use_context_kv_cache else None
            times = _pdd_schedule(steps, torch).to(x.device)
            if step_callback is not None:
                step_callback(0, steps)
            for i in range(steps):
                t = times[i].expand(x.shape[0]).to(model.dtype)
                out = model.velocity(
                    x.to(model.dtype), t, conditions, latent_mask, context_kv=context
                )
                velocity = out.reshape(*x.shape[:2], steps, x.shape[2])[:, :, i].float()
                x = x + (times[i + 1] - times[i]) * velocity
                if step_callback is not None:
                    step_callback(i + 1, steps)
            return x.to(model.dtype)

        ckpt_mod.TextToLatentRFDiT = PDDModel
        gen_mod.sample_euler_rf_cfg = sample_pdd
        self.patched_kind = model_kind

    def unload(self) -> None:
        if self.runtime is not None:
            try:
                self.runtime.unload()
            except Exception:
                pass
            self.runtime = None
        self.loaded_config = None
        self._restore_patches()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass

    def load(self, req: LoadBody) -> dict[str, Any]:
        model_spec = PYTORCH_MODELS.get(req.model_id)
        if model_spec is None:
            raise ValueError(f"Unknown PyTorch model_id: {req.model_id!r}")
        decoder_spec = PYTORCH_DECODERS.get(req.codec_decoder)
        if decoder_spec is None:
            raise ValueError(f"Unknown PyTorch codec_decoder: {req.codec_decoder!r}")

        target_cfg = {
            "model_id": req.model_id,
            "model_repo": model_spec["repo_id"],
            "model_kind": model_spec["kind"],
            "codec_decoder": req.codec_decoder,
            "codec_repo": decoder_spec["repo_id"],
            "model_device": req.model_device,
            "model_precision": req.model_precision,
            "codec_device": req.codec_device,
            "codec_precision": req.codec_precision,
            "low_vram": bool(req.low_vram),
            "pin_memory": bool(req.pin_memory),
        }
        if self.runtime is not None and self.loaded_config == target_cfg:
            return {"ok": True, "reused": True, "config": target_cfg, "vram": _vram_stats()}

        self.unload()
        _ensure_irodori_on_path()
        import torch
        from irodori_tts.inference_runtime import (
            InferenceRuntime,
            RuntimeKey,
            download_hf_checkpoint,
        )

        if req.model_device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available in PyTorch.")
        eff_precision = req.model_precision
        if req.model_device.startswith("cuda") and eff_precision == "bf16":
            if not torch.cuda.is_bf16_supported():
                eff_precision = "fp32"
        target_cfg["model_precision"] = eff_precision

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        self._apply_pdd_patch_if_needed(model_spec["kind"])
        ckpt_path = download_hf_checkpoint(model_spec["repo_id"])
        key = RuntimeKey(
            checkpoint=ckpt_path,
            model_device=req.model_device,
            codec_repo=decoder_spec["repo_id"],
            model_precision=eff_precision,
            codec_device=req.codec_device,
            codec_precision=req.codec_precision,
            low_vram=bool(req.low_vram),
            pin_memory=bool(req.pin_memory),
        )
        self.runtime = InferenceRuntime.from_key(key)
        self.loaded_config = target_cfg
        load_sec = round(time.perf_counter() - t0, 3)
        print(
            f"[pytorch-worker] loaded model={req.model_id} decoder={req.codec_decoder} "
            f"precision={eff_precision} low_vram={req.low_vram} in {load_sec:.2f}s",
            flush=True,
        )
        return {
            "ok": True,
            "reused": False,
            "load_sec": load_sec,
            "config": target_cfg,
            "vram": _vram_stats(),
        }


class LoadBody(BaseModel):
    model_id: str = "v5-small"
    codec_decoder: str = "fast-24k"
    model_device: str = "cuda"
    model_precision: str = "bf16"
    codec_device: str = "cuda"
    codec_precision: str = "fp32"
    low_vram: bool = False
    pin_memory: bool = True


class GenerateBody(BaseModel):
    text: str
    voice_caption: str | None = None
    style_caption: str | None = None
    ref_wav: str | None = None
    ref_embed: str | None = None
    sref: str | None = None
    sref_prior: str = "p2_gmm_compat"
    output_wav_path: str
    params: dict[str, Any] = Field(default_factory=dict)


state = _WorkerState()
app = FastAPI(title="koe-seed-pytorch-worker")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "pid": os.getpid(),
        "loaded": state.runtime is not None,
        "config": state.loaded_config,
        "vram": _vram_stats(),
    }


@app.post("/load")
def load_model(body: LoadBody) -> dict[str, Any]:
    with state.lock:
        try:
            return state.load(body)
        except Exception as exc:
            state.unload()
            raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/generate")
def generate_audio(body: GenerateBody) -> dict[str, Any]:
    with state.lock:
        if state.runtime is None or state.loaded_config is None:
            raise HTTPException(status_code=400, detail="Worker model is not loaded.")

        model_id = state.loaded_config["model_id"]
        model_spec = PYTORCH_MODELS[model_id]
        model_kind = model_spec["kind"]

        p = body.params or {}
        text = (body.text or "").strip()
        if p.get("strip_outer_brackets", False):
            text = strip_outer_brackets(text)
        if not text:
            raise HTTPException(status_code=400, detail="テストセリフを入力してください。")

        ref_wav: str | None = None
        ref_embed: str | None = None
        voice_caption: str | None = None
        tmp_sref_path: Path | None = None
        sref_meta: dict[str, Any] | None = None

        if body.ref_wav:
            if not Path(body.ref_wav).is_file():
                raise HTTPException(status_code=404, detail="参照WAVファイルが見つかりません。")
            ref_wav = body.ref_wav
        elif body.ref_embed:
            if not Path(body.ref_embed).is_file():
                raise HTTPException(
                    status_code=404, detail="参照 .speaker.safetensors ファイルが見つかりません。"
                )
            ref_embed = body.ref_embed
        elif body.sref and body.sref.strip():
            try:
                tokens, sref_meta = resolve_sref_embedding(
                    body.sref,
                    prior_mode=body.sref_prior,
                    download=False,
                    weights_dir=SREF_V5_WEIGHTS_DIR,
                )
                tmp_dir = Path(tempfile.gettempdir()) / "koe_seed_sref_tmp"
                tmp_dir.mkdir(parents=True, exist_ok=True)
                tmp_sref_path = tmp_dir / f"sref_{uuid.uuid4().hex[:12]}.speaker.safetensors"
                save_speaker_embedding_file(tokens, tmp_sref_path, write_sidecar=False)
                ref_embed = str(tmp_sref_path)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        else:
            vc = (body.voice_caption or "").strip()
            if vc and not model_spec["supports_voice_caption"]:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"{model_spec['label']} は Voice Caption に非対応です。"
                        "sref: / 参照 WAV / .speaker.safetensors を使用してください。"
                    ),
                )
            voice_caption = vc or None

        style_caption = (body.style_caption or "").strip() or None

        seed_val = p.get("seed")
        seed_int = int(seed_val) if seed_val is not None and str(seed_val).strip() != "" else None
        duration_scale = float(p.get("duration_scale", 1.0))
        peak_raw = p.get("peak_headroom_db", -1.0)
        peak_headroom_db = None if peak_raw is None else float(peak_raw)

        _ensure_irodori_on_path()
        import torch
        from irodori_tts.inference_runtime import SamplingRequest

        req_kwargs: dict[str, Any] = {
            "text": text,
            "voice_caption": voice_caption,
            "style_caption": style_caption,
            "ref_wav": ref_wav,
            "ref_embed": ref_embed,
            "seed": seed_int,
            "duration_scale": duration_scale,
        }

        used_steps: int
        if model_kind == "rf":
            used_steps = int(p.get("num_steps", model_spec["default_steps"]))
            req_kwargs.update(
                num_steps=used_steps,
                cfg_scale_text=float(p.get("cfg_scale_text", 3.0)),
                cfg_scale_voice=float(p.get("cfg_scale_voice", 3.0)),
                cfg_scale_speaker=float(p.get("cfg_scale_speaker", 5.0)),
                cfg_scale_style=float(p.get("cfg_scale_style", 5.0)),
                cfg_scale_tag=float(p.get("cfg_scale_tag", 2.0)),
            )
        elif model_kind == "meanflow":
            used_steps = int(p.get("num_steps", model_spec["default_steps"]))
            req_kwargs.update(num_steps=used_steps)
        else:
            used_steps = int(model_spec["default_steps"])
            req_kwargs.update(num_steps=used_steps)

        sampling_req = SamplingRequest(**req_kwargs)

        result: Any = None
        t0 = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        try:
            if ref_embed is not None:
                from irodori_tts.speaker_inversion import (
                    load_speaker_inversion_payload,
                    normalize_speaker_embedding_tensor,
                )

                expected_dim = int(state.runtime.model_cfg.speaker_dim)
                payload = load_speaker_inversion_payload(ref_embed)
                emb = payload["speaker_embedding"]
                try:
                    normalize_speaker_embedding_tensor(emb, speaker_dim=expected_dim)
                except Exception as exc:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f".speaker.safetensors の形式または次元がモデル（{model_id}）と一致しません"
                            f"（要求 dim={expected_dim}）: {exc}"
                        ),
                    ) from exc
                finally:
                    del payload, emb

            with torch.inference_mode():
                result = state.runtime.synthesize(sampling_req)

            wav_meta = write_audio_with_peak_headroom(
                result.audio,
                int(result.sample_rate),
                Path(body.output_wav_path),
                peak_headroom_db=peak_headroom_db,
            )
            used_seed = getattr(result, "used_seed", seed_int)
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            if result is not None:
                del result
            del sampling_req
            if tmp_sref_path is not None:
                tmp_sref_path.unlink(missing_ok=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

        elapsed = round(time.perf_counter() - t0, 3)
        vram = _vram_stats()

        used_params: dict[str, Any] = {
            "seed": used_seed,
            "pytorch_model": model_id,
            "pytorch_decoder": state.loaded_config["codec_decoder"],
            "model_precision": state.loaded_config["model_precision"],
            "low_vram": state.loaded_config["low_vram"],
            "num_steps": used_steps,
            "duration_scale": duration_scale,
            "peak_before_db": wav_meta["peak_before_db"],
            "peak_after_db": wav_meta["peak_after_db"],
            "peak_attenuated": wav_meta["peak_attenuated"],
            "peak_headroom_db": wav_meta["peak_headroom_db"],
            "vram_peak_allocated_mb": vram["peak_allocated_mb"],
        }
        if model_kind == "rf":
            used_params["cfg_scale_text"] = req_kwargs["cfg_scale_text"]
            used_params["cfg_scale_voice"] = req_kwargs["cfg_scale_voice"]
            used_params["cfg_scale_style"] = req_kwargs["cfg_scale_style"]
            used_params["cfg_scale_tag"] = req_kwargs["cfg_scale_tag"]
            if ref_wav is not None or ref_embed is not None:
                used_params["cfg_scale_speaker"] = req_kwargs["cfg_scale_speaker"]
        if sref_meta is not None:
            used_params["sref_prior"] = sref_meta["prior_mode"]
            used_params["sref_direct"] = True

        return {
            "ok": True,
            "sample_rate": wav_meta["sample_rate"],
            "duration_sec": wav_meta["duration_sec"],
            "elapsed_sec": elapsed,
            "used_seed": used_seed,
            "used_params": used_params,
            "vram": vram,
        }


@app.post("/unload")
def unload_model() -> dict[str, Any]:
    with state.lock:
        state.unload()
    return {"ok": True, "loaded": False, "vram": _vram_stats()}


@app.post("/shutdown")
def shutdown_worker() -> dict[str, Any]:
    def _exit_soon() -> None:
        time.sleep(0.1)
        try:
            state.unload()
        except Exception:
            pass
        os._exit(0)

    threading.Thread(target=_exit_soon, daemon=True).start()
    return {"ok": True, "shutting_down": True}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18090)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
