from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file as save_safetensors_file

import app.batch_project as batch_project
import app.engines.sref_engine as sref_engine_mod
import app.library_store as library_store
import app.main as main_mod
import app.ref_store as ref_store
import app.temp_store as temp_store
from app.batch_runner import BatchJobManager
from app.config import load_config, resolve_app_path
from app.engines.base import GenerateRequestData, GenerateResultData
from app.engines.manager import EngineManager
from app.engines.registry import (
    all_engine_specs,
    export_engine_catalog,
    get_engine_spec,
    is_pdd_engine,
    is_speech_cpp_engine,
    is_sref_engine,
    supports_voice_caption,
    valid_engine_ids,
)
from app.engines.sref_engine import SrefEngine


def _make_sample_embed(directory: Path, name: str = "sample_v5.speaker.safetensors") -> Path:
    path = directory / name
    gen = torch.Generator().manual_seed(42)
    tensor = torch.randn((16, 768), generator=gen, dtype=torch.float32)
    save_safetensors_file({"speaker_embedding": tensor}, str(path))
    return path


class TestRegistryAndConfig(unittest.TestCase):
    def test_registry_has_all_seven_engines(self) -> None:
        ids = valid_engine_ids()
        self.assertEqual(
            ids,
            (
                "v4.1-sref",
                "v5-sref",
                "v5-pdd4-gpu",
                "v5-pdd2-gpu",
                "v5-pdd4-cpu",
                "v5-pdd2-cpu",
                "v5-small",
                "v5-pytorch",
            ),
        )
        catalog = export_engine_catalog()
        for spec in all_engine_specs():
            self.assertIn(spec.engine_id, catalog)
            if is_pdd_engine(spec.engine_id):
                self.assertTrue(is_speech_cpp_engine(spec.engine_id))
                self.assertFalse(is_sref_engine(spec.engine_id))
                self.assertTrue(supports_voice_caption(spec.engine_id))
                self.assertTrue(spec.supports_codec_decoder)
                self.assertEqual(spec.default_codec_decoder, "w384-48k")
                self.assertFalse(spec.supports_steps)
                self.assertFalse(spec.supports_cfg)
                self.assertFalse(spec.supports_voice_stable)

    def test_config_loads_pdd_sections(self) -> None:
        cfg = load_config()
        self.assertEqual(cfg.v5_pdd4_gpu.device, "gpu")
        self.assertEqual(cfg.v5_pdd4_gpu.codec_decoder, "w384-48k")
        self.assertEqual(cfg.v5_pdd4_gpu.server_port, 18082)
        self.assertFalse(cfg.v5_pdd4_gpu.no_warmup)

        self.assertEqual(cfg.v5_pdd4_cpu.device, "cpu")
        self.assertEqual(cfg.v5_pdd4_cpu.server_port, 18083)
        self.assertTrue(cfg.v5_pdd4_cpu.no_warmup)

        self.assertEqual(cfg.v5_pdd2_gpu.device, "gpu")
        self.assertEqual(cfg.v5_pdd2_gpu.server_port, 18084)

        self.assertEqual(cfg.v5_pdd2_cpu.device, "cpu")
        self.assertEqual(cfg.v5_pdd2_cpu.server_port, 18085)
        self.assertTrue(cfg.v5_pdd2_cpu.no_warmup)


class TestPddPayloadAndValidation(unittest.TestCase):
    def test_pdd_requires_ref_or_voice_caption(self) -> None:
        cfg = load_config()
        eng = SrefEngine("v5-pdd4-gpu")
        with self.assertRaises(ValueError) as ctx:
            eng.generate(cfg, GenerateRequestData(engine="v5-pdd4-gpu", text="テストです。"))
        self.assertIn("Voice Caption", str(ctx.exception))

    def test_pdd_voice_caption_and_decoder_payload_strips_steps_and_cfg(self) -> None:
        cfg = load_config()
        eng = SrefEngine("v5-pdd2-cpu")
        captured_payloads: list[dict] = []

        buf_wav = Path(tempfile.mkdtemp()) / "dummy.wav"
        try:
            sig = np.concatenate(
                [
                    np.sin(np.linspace(0, 40 * np.pi, 19200, dtype=np.float32)) * 0.2,
                    np.zeros(4800, dtype=np.float32),
                ]
            )
            sf.write(str(buf_wav), sig, 48000)
            dummy_bytes = buf_wav.read_bytes()
        finally:
            buf_wav.unlink(missing_ok=True)
            buf_wav.parent.rmdir()

        class _Resp:
            status_code = 200
            content = dummy_bytes
            headers = {"X-Speech-Seed": "777"}

        def _fake_post(url: str, json=None, **kwargs):
            if url.endswith("/v1/audio/speech"):
                captured_payloads.append(dict(json or {}))
            return _Resp()

        with tempfile.TemporaryDirectory() as td:
            out_wav = Path(td) / "out.wav"
            with (
                mock.patch.object(eng, "ensure_loaded", return_value=None),
                mock.patch.object(eng, "_port", 18085),
                mock.patch.object(eng, "_supported_options", {"voice", "voice_caption", "codec_decoder", "duration_scale", "seed"}),
                mock.patch.object(sref_engine_mod.httpx, "post", side_effect=_fake_post),
            ):
                res = eng.generate(
                    cfg,
                    GenerateRequestData(
                        engine="v5-pdd2-cpu",
                        text="こんにちは。",
                        voice_caption="澄んだ若い女性の声。",
                        style_caption="明るく",
                        output_path=str(out_wav),
                        params={
                            "num_steps": 40,
                            "cfg_scale_text": 3.0,
                            "cfg_scale_speaker": 5.0,
                            "voice_stable": True,
                            "codec_decoder": "w768-48k",
                        },
                    ),
                )
            self.assertTrue(out_wav.is_file())
            self.assertEqual(len(captured_payloads), 1)
            pl = captured_payloads[0]
            self.assertEqual(pl["voice"], "none")
            self.assertEqual(pl["voice_caption"], "澄んだ若い女性の声。")
            self.assertEqual(pl["instructions"], "明るく")
            self.assertEqual(pl["codec_decoder"], "w768-48k")
            self.assertNotIn("steps", pl)
            self.assertNotIn("cfg_scale_text", pl)
            self.assertNotIn("cfg_scale_speaker", pl)
            self.assertNotIn("voice_stable", pl)
            self.assertEqual(res.used_params["codec_decoder"], "w768-48k")
            self.assertEqual(res.used_params["device"], "cpu")
            self.assertFalse(res.used_params["voice_stable"])

    def test_pdd_launch_cmd_cpu_and_gpu(self) -> None:
        cfg = load_config()
        for eid, exp_dev, exp_warmup in (
            ("v5-pdd4-gpu", "gpu", False),
            ("v5-pdd4-cpu", "cpu", True),
            ("v5-pdd2-gpu", "gpu", False),
            ("v5-pdd2-cpu", "cpu", True),
        ):
            eng = SrefEngine(eid)  # type: ignore[arg-type]
            ecfg = eng._ecfg(cfg)
            self.assertEqual(ecfg.device, exp_dev)
            self.assertEqual(ecfg.no_warmup, exp_warmup)
            self.assertEqual(ecfg.codec_decoder, "w384-48k")


class TestPddSpeakerEmbedConversion(unittest.TestCase):
    def test_real_v019_speaker_embed_conversion_and_gpu_cpu_cache_sharing(self) -> None:
        cfg = load_config()
        speech_bin = resolve_app_path(cfg.v5_pdd4_gpu.speech_bin)
        pdd4_gguf = resolve_app_path(cfg.v5_pdd4_gpu.gguf_path)
        pdd2_gguf = resolve_app_path(cfg.v5_pdd2_gpu.gguf_path)
        if not speech_bin.is_file() or not pdd4_gguf.is_file() or not pdd2_gguf.is_file():
            self.skipTest("speech.cpp v0.19.0 or PDD GGUFs not installed")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cache_dir = td_path / "_voice_cache"
            embed_path = _make_sample_embed(td_path)
            eng_gpu = SrefEngine("v5-pdd4-gpu")
            eng_cpu = SrefEngine("v5-pdd4-cpu")
            eng_pdd2 = SrefEngine("v5-pdd2-gpu")
            eng_sref = SrefEngine("v5-sref")

            with mock.patch.object(sref_engine_mod, "TEMP_VOICE_CACHE_DIR", cache_dir):
                pre_info = eng_gpu.inspect_speaker_embed_cache(cfg, embed_path)
                self.assertFalse(pre_info["cached"])
                self.assertTrue(pre_info["needs_conversion"])
                self.assertEqual(pre_info["cache_bucket"], "v5-pdd4")

                status_msgs: list[str] = []
                buf = io.StringIO()
                with redirect_stdout(buf):
                    gguf_bytes, sha1, hit1, path1 = eng_gpu._convert_speaker_embed_to_voice_gguf(
                        cfg,
                        str(embed_path),
                        None,
                        display_name=embed_path.name,
                        on_status=status_msgs.append,
                    )
                log_text = buf.getvalue()
                self.assertFalse(hit1)
                self.assertTrue(path1.name.startswith("v5-pdd4_"))
                self.assertTrue(gguf_bytes.startswith(b"GGUF"))
                self.assertIn("[voice-convert] v5-pdd4-gpu: converting", log_text)
                self.assertIn("[voice-convert] v5-pdd4-gpu: converted", log_text)
                self.assertTrue(any("初回変換中" in m for m in status_msgs))
                self.assertFalse(sref_engine_mod.get_voice_conversion_status()["active"])

                info = ref_store.inspect_voice_gguf(path1)
                self.assertEqual(info["voice_source"], "embedding")
                self.assertEqual(info["num_tokens"], 16)
                self.assertEqual(info["speaker_dim"], 768)
                self.assertIn("PDD-4step", str(info["voice_model"]))

                # CPU variant shares the same cache file as GPU variant for same PDD4 GGUF
                post_info_cpu = eng_cpu.inspect_speaker_embed_cache(cfg, embed_path, sha1)
                self.assertTrue(post_info_cpu["cached"])
                _, sha2, hit2, path2 = eng_cpu._convert_speaker_embed_to_voice_gguf(
                    cfg, str(embed_path), sha1
                )
                self.assertTrue(hit2)
                self.assertEqual(path1, path2)
                self.assertEqual(sha1, sha2)

                # PDD2 gets its own distinct voice.gguf bound to PDD-2step model URL
                _, _, hit3, path3 = eng_pdd2._convert_speaker_embed_to_voice_gguf(
                    cfg, str(embed_path), sha1
                )
                self.assertFalse(hit3)
                self.assertTrue(path3.name.startswith("v5-pdd2_"))
                self.assertNotEqual(path1, path3)
                info2 = ref_store.inspect_voice_gguf(path3)
                self.assertIn("PDD-2step", str(info2["voice_model"]))

                # v5-sref cache bucket is separated from PDD4/PDD2
                self.assertTrue(
                    eng_sref._voice_cache_path(
                        resolve_app_path(cfg.v5_sref.gguf_path),
                        sha1,
                        resolve_app_path(cfg.v5_sref.speech_bin),
                    ).name.startswith("v5-sref_")
                )

                # Corrupted or wrong-model .voice.gguf at PDD4 cache path gets invalidated & reconverted
                path1.write_bytes(path3.read_bytes())
                self.assertFalse(eng_gpu.inspect_speaker_embed_cache(cfg, embed_path, sha1)["cached"])
                reconv_bytes, _, hit4, path4 = eng_gpu._convert_speaker_embed_to_voice_gguf(
                    cfg, str(embed_path), sha1
                )
                self.assertFalse(hit4)
                self.assertEqual(path4, path1)
                self.assertEqual(reconv_bytes[:4], b"GGUF")
                self.assertIn("PDD-4step", str(ref_store.inspect_voice_gguf(path4)["voice_model"]))

    def test_pdd_404_voice_not_found_triggers_reregister_retry(self) -> None:
        cfg = load_config()
        eng = SrefEngine("v5-pdd4-gpu")
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cache_dir = td_path / "_voice_cache"
            embed_path = _make_sample_embed(td_path)
            fake_gguf = b"GGUF\x02\x00\x00\x00" + b"\x00" * 32

            sig = np.concatenate(
                [
                    np.sin(np.linspace(0, 40 * np.pi, 19200, dtype=np.float32)) * 0.2,
                    np.zeros(4800, dtype=np.float32),
                ]
            )
            wav_buf = io.BytesIO()
            sf.write(wav_buf, sig, 48000, format="WAV")
            dummy_wav = wav_buf.getvalue()

            class _Resp:
                def __init__(self, status_code: int, content: bytes = b"", text: str = "") -> None:
                    self.status_code = status_code
                    self.content = content
                    self.text = text
                    self.headers = {"X-Speech-Seed": "123"}

                def json(self) -> dict:
                    return {"error": {"message": self.text}}

            speech_calls: list[dict] = []
            register_calls: list[str] = []

            def _fake_post(url: str, **kwargs):
                if url.endswith("/v1/audio/speech"):
                    speech_calls.append(dict(kwargs.get("json") or {}))
                    if len(speech_calls) == 1:
                        return _Resp(404, text="voice not found")
                    return _Resp(200, content=dummy_wav)
                raise AssertionError(f"Unexpected URL: {url}")

            def _fake_register(voice_name: str, gguf_bytes: bytes, source_filename: str) -> str:
                register_calls.append(source_filename)
                eng._registered_voices.add(voice_name)
                return voice_name

            out_wav = td_path / "out.wav"
            with (
                mock.patch.object(sref_engine_mod, "TEMP_VOICE_CACHE_DIR", cache_dir),
                mock.patch.object(eng, "ensure_loaded", return_value=None),
                mock.patch.object(eng, "_port", 18082),
                mock.patch.object(
                    eng,
                    "_prepare_voice_gguf_for_sref",
                    return_value=(fake_gguf, "emb_abcd1234", "abcd" * 16, False),
                ),
                mock.patch.object(eng, "_ensure_voice_gguf_registered", side_effect=_fake_register),
                mock.patch.object(
                    eng, "unload", side_effect=AssertionError("should not unload on 404 voice retry")
                ),
                mock.patch.object(sref_engine_mod.httpx, "post", side_effect=_fake_post),
            ):
                eng._registered_voices.add("emb_abcd1234")
                res = eng.generate(
                    cfg,
                    GenerateRequestData(
                        engine="v5-pdd4-gpu",
                        text="テストです。",
                        ref_path=str(embed_path),
                        ref_kind="speaker_embed",
                        ref_filename=embed_path.name,
                        ref_sha256="abcd" * 16,
                        output_path=str(out_wav),
                    ),
                )
            self.assertTrue(out_wav.is_file())
            self.assertEqual(len(speech_calls), 2)
            self.assertEqual(register_calls, ["sample_v5.voice.gguf"])
            self.assertEqual(res.engine, "v5-pdd4-gpu")

    def test_library_speaker_embed_persists_across_library_restore_and_pdd_batch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            temp_dir = td_path / "temp"
            temp_refs = temp_dir / "_refs"
            lib_dir = td_path / "library"
            lib_refs = lib_dir / "_refs"
            for d in (temp_dir, temp_refs, lib_dir, lib_refs):
                d.mkdir(parents=True, exist_ok=True)

            embed_path = _make_sample_embed(td_path)
            with (
                mock.patch.object(ref_store, "TEMP_REFS_DIR", temp_refs),
                mock.patch.object(ref_store, "LIBRARY_REFS_DIR", lib_refs),
                mock.patch.object(library_store, "LIBRARY_DIR", lib_dir),
                mock.patch.object(library_store, "LIBRARY_REFS_DIR", lib_refs),
                mock.patch.object(temp_store, "TEMP_DIR", temp_dir),
                mock.patch.object(library_store, "wav_path_for", lambda gid: temp_dir / f"{gid}.wav"),
                mock.patch.object(
                    library_store,
                    "load_temp_meta",
                    lambda gid: json.loads((temp_dir / f"{gid}.json").read_text(encoding="utf-8")),
                ),
                mock.patch.object(batch_project, "LIBRARY_REFS_DIR", lib_refs),
                mock.patch.object(batch_project, "get_library_item", library_store.get_library_item),
                mock.patch.object(ref_store, "get_library_item", library_store.get_library_item),
            ):
                # 1) Save from upload -> library item #1 preserves ref_saved_file
                up_emb = ref_store.save_uploaded_reference(embed_path.name, embed_path.read_bytes())
                epath1, emeta1 = ref_store.get_reference_file_path(up_emb["ref_id"])
                gid1 = "gen_pdd_up"
                sf.write(str(temp_dir / f"{gid1}.wav"), np.ones(12000, dtype=np.float32) * 0.1, 48000)
                (temp_dir / f"{gid1}.json").write_text(
                    json.dumps(
                        {
                            "engine": "v5-pdd4-gpu",
                            "model_id": "Irodori-TTS-1.3B-PDD-4step-v5-Q8_0.gguf",
                            "text": "テスト1",
                            "ref_kind": "speaker_embed",
                            "ref_filename": emeta1["filename"],
                            "ref_source": "upload",
                            "ref_sha256": emeta1["sha256"],
                            "ref_temp_path": str(epath1),
                            "params": {},
                        }
                    ),
                    encoding="utf-8",
                )
                saved1 = library_store.save_to_library(gid1, "PDD4 Embed 1", gender="female")
                self.assertEqual(saved1["ref_kind"], "speaker_embed")
                self.assertTrue((lib_refs / saved1["ref_saved_file"]).is_file())

                # 2) Restore from library -> stays ref_source='library' and kind='speaker_embed'
                restored = ref_store.restore_reference_from_library_item(saved1["id"])
                self.assertEqual(restored["kind"], "speaker_embed")
                epath2, emeta2 = ref_store.get_reference_file_path(restored["ref_id"])
                gid2 = "gen_pdd_lib"
                sf.write(str(temp_dir / f"{gid2}.wav"), np.ones(12000, dtype=np.float32) * 0.1, 48000)
                (temp_dir / f"{gid2}.json").write_text(
                    json.dumps(
                        {
                            "engine": "v5-pdd2-cpu",
                            "model_id": "Irodori-TTS-1.3B-PDD-2step-v5-Q8_0.gguf",
                            "text": "テスト2",
                            "ref_kind": "speaker_embed",
                            "ref_filename": emeta2["filename"],
                            "ref_source": "library",
                            "ref_library_id": saved1["id"],
                            "ref_sha256": emeta2["sha256"],
                            "ref_temp_path": str(epath2),
                            "params": {},
                        }
                    ),
                    encoding="utf-8",
                )
                saved2 = library_store.save_to_library(gid2, "PDD2 Embed 2", gender="female")
                self.assertEqual(saved2["ref_kind"], "speaker_embed")
                self.assertEqual(saved2["ref_saved_file"], saved1["ref_saved_file"])

                # 3) Restore saved2 must return speaker_embed (not WAV!), and batch resolution works on PDD even with stale mode='sref'
                restored2 = ref_store.restore_reference_from_library_item(saved2["id"])
                self.assertEqual(restored2["kind"], "speaker_embed")
                req_pdd_auto = batch_project.resolve_cast_to_request(
                    {
                        "engine": "v5-pdd2-cpu",
                        "voice_mode": "library",
                        "library_item_id": saved2["id"],
                        "library_use_mode": "sref",
                    },
                    text="テスト台詞です。",
                    project_dir=td_path,
                )
                self.assertEqual(req_pdd_auto.ref_kind, "speaker_embed")
                self.assertEqual(req_pdd_auto.ref_sha256, emeta1["sha256"])

                # Explicit library_use_mode='wav' still uses the saved WAV
                req_pdd_wav = batch_project.resolve_cast_to_request(
                    {
                        "engine": "v5-pdd4-gpu",
                        "voice_mode": "library",
                        "library_item_id": saved2["id"],
                        "library_use_mode": "wav",
                    },
                    text="テスト台詞です。",
                    project_dir=td_path,
                )
                self.assertEqual(req_pdd_wav.ref_kind, "wav")

    def test_frontend_index_has_no_duplicate_ids_or_missing_js_targets(self) -> None:
        root_dir = Path(__file__).resolve().parent.parent
        html = (root_dir / "frontend" / "index.html").read_text(encoding="utf-8")
        ids = re.findall(r'id="([^"]+)"', html)
        for expected_once in (
            "cfgPddCodecDecoder",
            "cfgPddDefaultDurScale",
            "cfgPddAutoSplitMulti",
            "cfgPddTailGuard",
            "btnBrowseLocalRefFile",
            "refCacheStatusBadge",
        ):
            self.assertEqual(ids.count(expected_once), 1, expected_once)

        id_set = set(ids)
        for js_name in ("app.js", "batch.js"):
            js = (root_dir / "frontend" / js_name).read_text(encoding="utf-8")
            refs = set(re.findall(r'\$\(\s*"([^"]+)"\s*\)', js))
            missing = sorted(r for r in refs if r not in id_set)
            self.assertEqual(missing, [], f"Missing IDs in {js_name}: {missing}")

    def test_reference_local_path_and_voice_cache_status_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            temp_dir = td_path / "temp"
            temp_refs = temp_dir / "_refs"
            voice_cache = temp_dir / "_voice_cache"
            for d in (temp_dir, temp_refs, voice_cache):
                d.mkdir(parents=True, exist_ok=True)
            embed_path = _make_sample_embed(td_path)
            with (
                mock.patch.object(ref_store, "TEMP_REFS_DIR", temp_refs),
                mock.patch.object(sref_engine_mod, "TEMP_VOICE_CACHE_DIR", voice_cache),
            ):
                client = TestClient(main_mod.app)
                r1 = client.post("/api/references/from-local-path", json={"path": str(embed_path)})
                self.assertEqual(r1.status_code, 200)
                ref_data = r1.json()
                self.assertEqual(ref_data["kind"], "speaker_embed")

                r2 = client.get(
                    "/api/references/voice-cache-status",
                    params={"engine": "v5-pdd4-gpu", "ref_id": ref_data["ref_id"]},
                )
                self.assertEqual(r2.status_code, 200)
                self.assertFalse(r2.json()["cached"])
                self.assertEqual(r2.json()["cache_bucket"], "v5-pdd4")

    def test_pdd_peak_headroom_protection_only_attenuates_over_limit(self) -> None:
        cfg = load_config()
        eng = SrefEngine("v5-pdd4-gpu")
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            loud_sig = np.sin(np.linspace(0, 40 * np.pi, 19200, dtype=np.float32)) * 0.9999
            loud_buf = io.BytesIO()
            sf.write(loud_buf, loud_sig, 48000, subtype="PCM_16", format="WAV")
            loud_wav = loud_buf.getvalue()

            quiet_sig = np.sin(np.linspace(0, 40 * np.pi, 19200, dtype=np.float32)) * 0.30
            quiet_buf = io.BytesIO()
            sf.write(quiet_buf, quiet_sig, 48000, subtype="PCM_16", format="WAV")
            quiet_wav = quiet_buf.getvalue()

            # Quiet audio stays bit-identical
            self.assertEqual(
                sref_engine_mod.apply_peak_headroom(quiet_wav, max_peak_db=-1.0),
                quiet_wav,
            )

            class _Resp:
                def __init__(self, content: bytes) -> None:
                    self.status_code = 200
                    self.content = content
                    self.text = ""
                    self.headers = {"X-Speech-Seed": "456"}

            out_wav = td_path / "loud_out.wav"
            with (
                mock.patch.object(eng, "ensure_loaded", return_value=None),
                mock.patch.object(eng, "_port", 18082),
                mock.patch.object(eng, "_supported_options", {"voice", "voice_caption", "codec_decoder", "duration_scale", "seed"}),
                mock.patch.object(sref_engine_mod.httpx, "post", return_value=_Resp(loud_wav)),
            ):
                eng.generate(
                    cfg,
                    GenerateRequestData(
                        engine="v5-pdd4-gpu",
                        text="テストです。",
                        voice_caption="澄んだ若い女性の声。",
                        output_path=str(out_wav),
                        params={"codec_decoder": "original"},
                    ),
                )
            data, _ = sf.read(str(out_wav), dtype="float32")
            peak = float(np.max(np.abs(data)))
            limit = float(10.0 ** (-1.0 / 20.0))
            self.assertLessEqual(peak, limit + 1e-4)
            self.assertEqual(int(np.sum(np.abs(data) >= 0.999)), 0)


class TestWavLibrarySaveAndBatchResolution(unittest.TestCase):
    def test_save_as_wav_ref_works_across_all_engines(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            temp_dir = td_path / "temp"
            lib_dir = td_path / "library"
            lib_refs = lib_dir / "_refs"
            for d in (temp_dir, lib_dir, lib_refs):
                d.mkdir(parents=True, exist_ok=True)

            gen_id = "sref_aud_1"
            sf.write(str(temp_dir / f"{gen_id}.wav"), np.ones(24000, dtype=np.float32) * 0.1, 48000)
            (temp_dir / f"{gen_id}.json").write_text(
                json.dumps(
                    {
                        "engine": "v5-sref",
                        "model_id": "Irodori-TTS-1.3B-sref-v5-Q8_0.gguf",
                        "text": "こんにちは。",
                        "sref": "sref:12345",
                        "style_caption": "明るく",
                        "params": {"seed": 99},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            with (
                mock.patch.object(library_store, "LIBRARY_DIR", lib_dir),
                mock.patch.object(library_store, "LIBRARY_REFS_DIR", lib_refs),
                mock.patch.object(temp_store, "TEMP_DIR", temp_dir),
                mock.patch.object(library_store, "wav_path_for", lambda gid: temp_dir / f"{gid}.wav"),
                mock.patch.object(
                    library_store,
                    "load_temp_meta",
                    lambda gid: json.loads((temp_dir / f"{gid}.json").read_text(encoding="utf-8")),
                ),
                mock.patch.object(batch_project, "get_library_item", library_store.get_library_item),
            ):
                saved = library_store.save_to_library(
                    gen_id,
                    "キャラA（sref WAV版）",
                    gender="female",
                    save_as_wav_ref=True,
                    source_character_id="char_a",
                    source_character_name="キャラA",
                )
                self.assertTrue(saved["saved_as_wav_ref"])
                self.assertIsNone(saved["sref"])
                self.assertIsNone(saved["ref_kind"])
                self.assertEqual(saved["source_sref"], "sref:12345")
                self.assertTrue(Path(saved["wav_path"]).is_file())

                # Every engine must resolve this library item to ref_kind="wav"
                for eid in valid_engine_ids():
                    req = batch_project.resolve_cast_to_request(
                        {
                            "engine": eid,
                            "voice_mode": "library",
                            "library_item_id": saved["id"],
                        },
                        text="テストセリフです。",
                        project_dir=td_path,
                    )
                    self.assertEqual(req.engine, eid)
                    self.assertEqual(req.ref_kind, "wav")
                    self.assertEqual(req.ref_path, saved["wav_path"])

    def test_batch_runner_groups_by_engine_and_tracks_timings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            chars = [
                {"character_id": "c1", "display_name": "C1", "gender": "female"},
                {"character_id": "c2", "display_name": "C2", "gender": "male"},
            ]
            lines = [
                {"line_id": "L1", "speaker_id": "c2", "text": "二番目エンジン"},
                {"line_id": "L2", "speaker_id": "c1", "text": "一番目エンジン"},
            ]
            (pdir / "characters.json").write_text(json.dumps(chars), encoding="utf-8")
            (pdir / "lines.json").write_text(json.dumps(lines), encoding="utf-8")
            cast_doc = {
                "characters": {
                    "c1": {
                        "engine": "v5-pdd4-gpu",
                        "voice_mode": "voice_caption",
                        "voice_caption": "澄んだ女性の声。",
                    },
                    "c2": {
                        "engine": "v5-pdd2-cpu",
                        "voice_mode": "voice_caption",
                        "voice_caption": "落ち着いた男性の声。",
                    },
                }
            }
            (pdir / batch_project.CAST_FILENAME).write_text(json.dumps(cast_doc), encoding="utf-8")

            seen_engines: list[str] = []

            class _StubMgr:
                def generate(self, req: GenerateRequestData) -> GenerateResultData:
                    seen_engines.append(req.engine)
                    out = Path(req.output_path)  # type: ignore[arg-type]
                    out.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(str(out), np.ones(24000, dtype=np.float32) * 0.1, 48000)
                    return GenerateResultData(
                        generation_id="g1",
                        engine=req.engine,
                        model_id="stub",
                        wav_path=str(out),
                        sample_rate=48000,
                        duration_sec=0.5,
                        elapsed_sec=0.25,
                        used_params={"codec_decoder": "w384-48k"},
                    )

            mgr = BatchJobManager(_StubMgr())  # type: ignore[arg-type]
            mgr.start_job(str(pdir), mode="all", overwrite=True)
            mgr._worker.join(timeout=10.0)  # type: ignore[union-attr]
            snap = mgr.snapshot()
            self.assertEqual(snap["status"], "completed")
            self.assertEqual(snap["completed"], 2)
            # v5-pdd4-gpu (batch_order=3) runs before v5-pdd2-cpu (batch_order=6)
            self.assertEqual(seen_engines, ["v5-pdd4-gpu", "v5-pdd2-cpu"])
            self.assertIn("v5-pdd4-gpu", snap["engine_timings"])
            self.assertEqual(snap["engine_timings"]["v5-pdd4-gpu"]["rtfx"], 2.0)

    def test_engine_unload_terminates_subprocess(self) -> None:
        eng = SrefEngine("v5-pdd4-cpu")
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        eng._proc = proc
        eng._port = 18083
        eng.unload()
        self.assertIsNotNone(proc.poll())
        self.assertFalse(eng.is_loaded)
        self.assertIsNone(eng.active_pid)


if __name__ == "__main__":
    unittest.main()
