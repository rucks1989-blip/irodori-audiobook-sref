"""Unit tests for the selectable PyTorch (CUDA) engine (v5-pytorch)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file as load_safetensors_file

from app.batch_project import is_cast_entry_assigned, resolve_cast_to_request
from app.config import AppConfig
from app.engines.base import GenerateRequestData
from app.engines.manager import EngineManager
from app.engines.pytorch_engine import (
    PyTorchEngine,
    pytorch_group_key_for_cast,
    resolve_pytorch_options,
)
from app.engines.pytorch_worker import write_audio_with_peak_headroom
from app.engines.registry import (
    PYTORCH_DECODERS,
    PYTORCH_MODELS,
    get_engine_spec,
    is_pdd_engine,
    is_pytorch_selector_engine,
    is_sref_engine,
    supports_voice_caption,
)
from app.sref_pytorch import (
    BottleneckConfig,
    CanonicalSpeakerBottleneck,
    F0BalancedFlowPrior,
    F0BalancedGMMPrior,
    FlowVelocityMLP,
    resolve_sref_embedding_with_modules,
    save_speaker_embedding_file,
)


def _make_synthetic_modules() -> tuple[CanonicalSpeakerBottleneck, F0BalancedGMMPrior, F0BalancedFlowPrior]:
    torch.manual_seed(0)
    bottleneck = CanonicalSpeakerBottleneck(BottleneckConfig()).eval()
    gmm = F0BalancedGMMPrior(
        band_weights=[np.array([0.5, 0.5], dtype=np.float32) for _ in range(4)],
        band_means=[np.zeros((2, 64), dtype=np.float32) for _ in range(4)],
        band_stds=[np.ones((2, 64), dtype=np.float32) * 0.5 for _ in range(4)],
    )
    mlp = FlowVelocityMLP(dim=64, width=32, num_blocks=1, t_dim=16).eval()
    flow = F0BalancedFlowPrior(
        velocity_net=mlp,
        u_mean=np.zeros((64,), dtype=np.float32),
        u_std=np.ones((64,), dtype=np.float32),
        num_ode_steps=4,
        solver="heun",
    )
    return bottleneck, gmm, flow


class TestPyTorchRegistryAndConfig(unittest.TestCase):
    def test_v5_pytorch_registry_flags(self) -> None:
        spec = get_engine_spec("v5-pytorch")
        self.assertEqual(spec.backend, "pytorch")
        self.assertEqual(spec.generation, "v5")
        self.assertTrue(spec.uses_gpu)
        self.assertTrue(is_pytorch_selector_engine("v5-pytorch"))
        self.assertTrue(is_sref_engine("v5-pytorch"))
        self.assertTrue(supports_voice_caption("v5-pytorch"))
        # Must NOT collide with speech.cpp PDD engine checks
        self.assertFalse(is_pdd_engine("v5-pytorch"))
        self.assertFalse(spec.supports_codec_decoder)
        self.assertIn("v5-small", PYTORCH_MODELS)
        self.assertIn("v5-small-mf", PYTORCH_MODELS)
        self.assertIn("v5-pdd-4step", PYTORCH_MODELS)
        self.assertIn("v5-pdd-2step", PYTORCH_MODELS)
        self.assertFalse(PYTORCH_MODELS["v5-small-mf"]["supports_voice_caption"])
        self.assertIn("fast-24k", PYTORCH_DECODERS)
        self.assertIn("original-48k", PYTORCH_DECODERS)

    def test_resolve_pytorch_options_defaults_and_validation(self) -> None:
        cfg = AppConfig()
        opts = resolve_pytorch_options(cfg, {})
        self.assertEqual(opts["model_id"], "v5-small")
        self.assertEqual(opts["codec_decoder"], "fast-24k")
        self.assertEqual(opts["model_precision"], "bf16")
        self.assertFalse(opts["low_vram"])
        self.assertEqual(opts["sref_prior"], "p2_gmm_compat")

        opts2 = resolve_pytorch_options(
            cfg,
            {
                "pytorch_model": "v5-pdd-4step",
                "pytorch_decoder": "original-48k",
                "model_precision": "fp32",
                "low_vram": True,
                "sref_prior": "p3c_flow",
            },
        )
        self.assertEqual(opts2["model_id"], "v5-pdd-4step")
        self.assertEqual(opts2["codec_decoder"], "original-48k")
        self.assertEqual(opts2["model_precision"], "fp32")
        self.assertTrue(opts2["low_vram"])
        self.assertEqual(opts2["sref_prior"], "p3c_flow")

        with self.assertRaises(ValueError):
            resolve_pytorch_options(cfg, {"pytorch_model": "nonexistent-model"})
        with self.assertRaises(ValueError):
            resolve_pytorch_options(cfg, {"pytorch_decoder": "bad-decoder"})


class TestSrefPyTorchAndExport(unittest.TestCase):
    def test_sref_resolution_all_priors_and_negative_blend(self) -> None:
        bottleneck, gmm, flow = _make_synthetic_modules()

        for mode in ("p2_gmm_compat", "p2_gmm_demo", "p3c_flow"):
            tok_single, meta = resolve_sref_embedding_with_modules(
                "sref:12345?t=1.25",
                bottleneck=bottleneck,
                gmm_prior=gmm,
                flow_prior=flow,
                prior_mode=mode,
            )
            self.assertEqual(tuple(tok_single.shape), (32, 768))
            self.assertEqual(tok_single.dtype, torch.float32)
            self.assertTrue(torch.isfinite(tok_single).all())
            self.assertEqual(meta["prior_mode"], mode)

            tok_repeat, _ = resolve_sref_embedding_with_modules(
                "sref:12345?t=1.25",
                bottleneck=bottleneck,
                gmm_prior=gmm,
                flow_prior=flow,
                prior_mode=mode,
            )
            self.assertTrue(torch.allclose(tok_single, tok_repeat))

            tok_blend, bmeta = resolve_sref_embedding_with_modules(
                "sref:100:1.30,200:-0.30?t=1.10",
                bottleneck=bottleneck,
                gmm_prior=gmm,
                flow_prior=flow,
                prior_mode=mode,
            )
            self.assertEqual(tuple(tok_blend.shape), (32, 768))
            self.assertEqual(bmeta["seed_count"], 2)
            self.assertTrue(torch.isfinite(tok_blend).all())

    def test_speaker_safetensors_and_sidecar_roundtrip(self) -> None:
        bottleneck, gmm, flow = _make_synthetic_modules()
        tokens, meta = resolve_sref_embedding_with_modules(
            "sref:9001",
            bottleneck=bottleneck,
            gmm_prior=gmm,
            flow_prior=flow,
            prior_mode="p2_gmm_compat",
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "voice_9001.speaker.safetensors"
            saved = save_speaker_embedding_file(tokens, out, sidecar_meta=meta, write_sidecar=True)
            self.assertTrue(saved.is_file())
            loaded = load_safetensors_file(str(saved), device="cpu")
            self.assertIn("speaker_embedding", loaded)
            self.assertEqual(tuple(loaded["speaker_embedding"].shape), (32, 768))
            self.assertEqual(loaded["speaker_embedding"].dtype, torch.float32)
            self.assertTrue(torch.allclose(loaded["speaker_embedding"], tokens))

            sidecar = saved.with_name("voice_9001.speaker.meta.json")
            self.assertTrue(sidecar.is_file())
            smeta = json.loads(sidecar.read_text(encoding="utf-8"))
            self.assertEqual(smeta["model_generation"], "v5")
            self.assertEqual(smeta["sref"], "sref:9001")
            self.assertEqual(smeta["prior_mode"], "p2_gmm_compat")


class TestPeakHeadroomProtection(unittest.TestCase):
    def test_attenuates_over_limit_without_preclipping(self) -> None:
        t = np.linspace(0, 1.0, 24000, endpoint=False, dtype=np.float32)
        loud = torch.from_numpy((np.sin(2 * np.pi * 440 * t) * 1.4).astype(np.float32)).unsqueeze(0)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "loud.wav"
            meta = write_audio_with_peak_headroom(loud, 24000, out, peak_headroom_db=-1.0)
            self.assertTrue(meta["peak_attenuated"])
            self.assertEqual(meta["sample_rate"], 24000)
            self.assertLessEqual(meta["peak_after_db"], -0.95)
            data, sr = sf.read(str(out), dtype="float32")
            self.assertEqual(sr, 24000)
            peak = float(np.max(np.abs(data)))
            limit = float(10.0 ** (-1.0 / 20.0))
            self.assertLessEqual(peak, limit + 1e-3)
            self.assertGreater(peak, limit - 0.05)

    def test_keeps_quiet_waveform_unattenuated(self) -> None:
        t = np.linspace(0, 0.5, 12000, endpoint=False, dtype=np.float32)
        quiet = torch.from_numpy((np.sin(2 * np.pi * 440 * t) * 0.25).astype(np.float32)).unsqueeze(0)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "quiet.wav"
            meta = write_audio_with_peak_headroom(quiet, 24000, out, peak_headroom_db=-1.0)
            self.assertFalse(meta["peak_attenuated"])
            data, _ = sf.read(str(out), dtype="float32")
            self.assertAlmostEqual(float(np.max(np.abs(data))), 0.25, places=3)


class TestPyTorchEngineValidationAndSwitching(unittest.TestCase):
    def test_mf_rejects_voice_caption_and_rejects_voice_gguf(self) -> None:
        cfg = AppConfig()
        eng = PyTorchEngine()
        with self.assertRaises(ValueError) as ctx:
            eng.generate(
                cfg,
                GenerateRequestData(
                    engine="v5-pytorch",
                    text="テストです。",
                    voice_caption="明るい女性の声。",
                    params={"pytorch_model": "v5-small-mf"},
                ),
            )
        self.assertIn("Voice Caption", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx2:
            eng.generate(
                cfg,
                GenerateRequestData(
                    engine="v5-pytorch",
                    text="テストです。",
                    ref_kind="voice_gguf",
                    ref_path="dummy.voice.gguf",
                ),
            )
        self.assertIn(".voice.gguf", str(ctx2.exception))

    def test_engine_manager_unloads_pytorch_on_switch_to_sref(self) -> None:
        mgr = EngineManager()
        pt = mgr._engines["v5-pytorch"]
        sref = mgr._engines["v5-sref"]
        pt_unload = MagicMock()
        with patch.object(type(pt), "is_loaded", new=property(lambda self: True)), \
             patch.object(pt, "unload", pt_unload), \
             patch.object(sref, "generate", return_value=MagicMock(engine="v5-sref")):
            mgr.generate(
                GenerateRequestData(engine="v5-sref", text="切替テスト", sref="sref:1")
            )
        pt_unload.assert_called_once()

    def test_batch_cast_and_group_key(self) -> None:
        cfg = AppConfig()
        cast_sref = {"engine": "v5-pytorch", "voice_mode": "sref", "sref": "sref:12345"}
        self.assertTrue(is_cast_entry_assigned(cast_sref))
        with tempfile.TemporaryDirectory() as tmp:
            req = resolve_cast_to_request(cast_sref, text="テスト", project_dir=Path(tmp))
            self.assertEqual(req.engine, "v5-pytorch")
            self.assertEqual(req.sref, "sref:12345")

        cast_gguf = {"engine": "v5-pytorch", "voice_mode": "file", "ref_path": "a.voice.gguf"}
        self.assertFalse(is_cast_entry_assigned(cast_gguf))

        k1 = pytorch_group_key_for_cast(
            cfg, {"params": {"pytorch_model": "v5-pdd-4step", "pytorch_decoder": "fast-24k"}}
        )
        k2 = pytorch_group_key_for_cast(
            cfg, {"params": {"pytorch_model": "v5-pdd-2step", "pytorch_decoder": "original-48k"}}
        )
        self.assertNotEqual(k1, k2)


if __name__ == "__main__":
    unittest.main()
