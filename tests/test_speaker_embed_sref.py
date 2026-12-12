from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import save_file as save_safetensors_file

import app.batch_project as batch_project
import app.config as app_config
import app.engines.sref_engine as sref_engine_mod
import app.library_store as library_store
import app.ref_store as ref_store
import app.temp_store as temp_store
from app.batch_runner import BatchJobManager
from app.config import load_config, resolve_app_path
from app.engines.base import GenerateRequestData, GenerateResultData
from app.engines.sref_engine import SrefEngine
from app.engines.v5_engine import V5Engine


def _make_sample_embed(
    directory: Path,
    name: str = "sample_v5-small.speaker.safetensors",
    *,
    tokens: int = 16,
    dim: int = 768,
    dtype: torch.dtype = torch.float32,
) -> Path:
    path = directory / name
    gen = torch.Generator().manual_seed(1234)
    tensor = torch.randn((tokens, dim), generator=gen, dtype=torch.float32).to(dtype)
    save_safetensors_file({"speaker_embedding": tensor}, str(path))
    return path


def _require_speech_and_v5_gguf(testcase: unittest.TestCase) -> tuple[app_config.AppConfig, Path]:
    cfg = load_config()
    speech_bin = resolve_app_path(cfg.v5_sref.speech_bin or cfg.sref.speech_bin)
    gguf_path = resolve_app_path(cfg.v5_sref.gguf_path)
    if not speech_bin.is_file():
        testcase.skipTest(f"speech.exe not found at {speech_bin}")
    if not gguf_path.is_file():
        testcase.skipTest(f"v5-sref GGUF not found at {gguf_path}")
    return cfg, gguf_path


class TestSpeakerEmbedConversionAndCache(unittest.TestCase):
    def test_real_conversion_and_cache_hit_skips_subprocess(self) -> None:
        cfg, _ = _require_speech_and_v5_gguf(self)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cache_dir = td_path / "_voice_cache"
            embed_path = _make_sample_embed(td_path)
            engine = SrefEngine("v5-sref")
            with mock.patch.object(sref_engine_mod, "TEMP_VOICE_CACHE_DIR", cache_dir):
                # 1st conversion: cache miss -> executes speech.exe voice
                gguf_bytes_1, sha_1, hit_1, path_1 = engine._convert_speaker_embed_to_voice_gguf(
                    cfg, str(embed_path), None
                )
                self.assertFalse(hit_1)
                self.assertTrue(path_1.is_file())
                self.assertTrue(gguf_bytes_1.startswith(b"GGUF"))
                info = ref_store.inspect_voice_gguf(path_1)
                self.assertEqual(info["voice_source"], "embedding")
                self.assertEqual(info["num_tokens"], 16)
                self.assertEqual(info["speaker_dim"], 768)
                self.assertEqual(info["model_generation"], "v5")

                # 2nd conversion: cache hit -> subprocess.run must NOT be called
                with mock.patch.object(
                    sref_engine_mod.subprocess,
                    "run",
                    side_effect=AssertionError("subprocess.run should not be called on cache hit"),
                ):
                    gguf_bytes_2, sha_2, hit_2, path_2 = engine._convert_speaker_embed_to_voice_gguf(
                        cfg, str(embed_path), sha_1
                    )
                self.assertTrue(hit_2)
                self.assertEqual(sha_1, sha_2)
                self.assertEqual(path_1, path_2)
                self.assertEqual(gguf_bytes_1, gguf_bytes_2)

    def test_uppercase_safetensors_suffix_staging(self) -> None:
        cfg, _ = _require_speech_and_v5_gguf(self)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cache_dir = td_path / "_voice_cache"
            upper_path = _make_sample_embed(td_path, name="TEST_EMBED.SPEAKER.SAFETENSORS")
            engine = SrefEngine("v5-sref")
            with mock.patch.object(sref_engine_mod, "TEMP_VOICE_CACHE_DIR", cache_dir):
                gguf_bytes, _, hit, cache_path = engine._convert_speaker_embed_to_voice_gguf(
                    cfg, str(upper_path), None
                )
                self.assertFalse(hit)
                self.assertTrue(cache_path.is_file())
                self.assertTrue(gguf_bytes.startswith(b"GGUF"))
                # Staging file should be cleaned up
                staged = list(cache_dir.glob(".stage_*"))
                self.assertEqual(staged, [])

    def test_wrong_dimension_and_non_f32_errors(self) -> None:
        cfg, _ = _require_speech_and_v5_gguf(self)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cache_dir = td_path / "_voice_cache"
            bad_dim_path = _make_sample_embed(
                td_path, name="bad_dim.speaker.safetensors", tokens=16, dim=512
            )
            bad_dtype_path = _make_sample_embed(
                td_path, name="bad_dtype.speaker.safetensors", tokens=16, dim=768, dtype=torch.float16
            )

            engine = SrefEngine("v5-sref")
            with mock.patch.object(sref_engine_mod, "TEMP_VOICE_CACHE_DIR", cache_dir):
                with self.assertRaises(ValueError) as ctx1:
                    engine._convert_speaker_embed_to_voice_gguf(cfg, str(bad_dim_path), None)
                self.assertIn("次元", str(ctx1.exception))

                with self.assertRaises(ValueError) as ctx2:
                    engine._convert_speaker_embed_to_voice_gguf(cfg, str(bad_dtype_path), None)
                self.assertIn("float32", str(ctx2.exception))

    def test_v5_engine_rejects_voice_gguf(self) -> None:
        v5 = V5Engine()
        cfg = load_config()
        req = GenerateRequestData(
            engine="v5-small",
            text="テストです。",
            ref_kind="voice_gguf",
            ref_path="dummy.voice.gguf",
        )
        with self.assertRaises(ValueError) as ctx:
            v5.generate(cfg, req)
        self.assertIn(".voice.gguf", str(ctx.exception))


class TestSidecarMetaRefStoreLibraryAndBatch(unittest.TestCase):
    def test_sidecar_meta_generation_warning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            emb_path = _make_sample_embed(td_path, name="custom_voice.speaker.safetensors")
            # Without sidecar and neutral filename: no warning
            self.assertIsNone(
                ref_store.build_generation_mismatch_warning(
                    "v4.1-sref", ref_kind="speaker_embed", path=emb_path, filename=emb_path.name
                )
            )
            # With sidecar indicating v5-small
            sidecar = td_path / "custom_voice.speaker.meta.json"
            sidecar.write_text(
                json.dumps({"model_generation": "v5-small"}, ensure_ascii=False),
                encoding="utf-8",
            )
            warn_v41 = ref_store.build_generation_mismatch_warning(
                "v4.1-sref", ref_kind="speaker_embed", path=emb_path, filename=emb_path.name
            )
            self.assertIsNotNone(warn_v41)
            self.assertIn("v5", str(warn_v41))
            self.assertIsNone(
                ref_store.build_generation_mismatch_warning(
                    "v5-sref", ref_kind="speaker_embed", path=emb_path, filename=emb_path.name
                )
            )

    def test_ref_store_and_library_roundtrip_for_embed_and_voice_gguf(self) -> None:
        cfg, _ = _require_speech_and_v5_gguf(self)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            temp_dir = td_path / "temp"
            temp_refs = temp_dir / "_refs"
            voice_cache = temp_dir / "_voice_cache"
            lib_dir = td_path / "library"
            lib_refs = lib_dir / "_refs"
            for d in (temp_dir, temp_refs, voice_cache, lib_dir, lib_refs):
                d.mkdir(parents=True, exist_ok=True)

            embed_path = _make_sample_embed(td_path)

            # Prepare real .voice.gguf from synthetic sample embed
            engine = SrefEngine("v5-sref")
            with mock.patch.object(sref_engine_mod, "TEMP_VOICE_CACHE_DIR", voice_cache):
                gguf_bytes, _, _, _ = engine._convert_speaker_embed_to_voice_gguf(
                    cfg, str(embed_path), None
                )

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
                # 1) Upload .voice.gguf into ref_store
                up_vgg = ref_store.save_uploaded_reference("test_voice.voice.gguf", gguf_bytes)
                self.assertEqual(up_vgg["kind"], "voice_gguf")
                self.assertEqual(up_vgg["num_tokens"], 16)
                self.assertEqual(up_vgg["speaker_dim"], 768)
                self.assertEqual(up_vgg["model_generation"], "v5")

                # 2) Save simulated generation into library and restore
                gen_id = "gen_vgg_1"
                sf.write(str(temp_dir / f"{gen_id}.wav"), np.zeros(24000, dtype=np.float32), 48000)
                rpath, rmeta = ref_store.get_reference_file_path(up_vgg["ref_id"])
                (temp_dir / f"{gen_id}.json").write_text(
                    json.dumps(
                        {
                            "engine": "v5-sref",
                            "model_id": "Irodori-TTS-1.3B-sref-v5-Q8_0.gguf",
                            "text": "テスト",
                            "ref_kind": "voice_gguf",
                            "ref_filename": rmeta["filename"],
                            "ref_source": "upload",
                            "ref_sha256": rmeta["sha256"],
                            "ref_temp_path": str(rpath),
                            "params": {},
                        }
                    ),
                    encoding="utf-8",
                )
                saved = library_store.save_to_library(gen_id, "テストVoice", gender="female")
                self.assertEqual(saved["ref_kind"], "voice_gguf")
                self.assertTrue((lib_refs / saved["ref_saved_file"]).is_file())
                restored = ref_store.restore_reference_from_library_item(saved["id"])
                self.assertEqual(restored["kind"], "voice_gguf")
                self.assertEqual(restored["sha256"], rmeta["sha256"])

                # 3) Batch library auto resolution picks persisted .voice.gguf for v5-sref
                req_vgg = batch_project.resolve_cast_to_request(
                    {"engine": "v5-sref", "voice_mode": "library", "library_item_id": saved["id"]},
                    text="テストです。",
                    project_dir=td_path,
                )
                self.assertEqual(req_vgg.ref_kind, "voice_gguf")
                self.assertEqual(req_vgg.ref_sha256, rmeta["sha256"])

                # 4) Batch library auto resolution for speaker_embed shares across v5-small <-> v5-sref
                up_emb = ref_store.save_uploaded_reference(
                    embed_path.name, embed_path.read_bytes()
                )
                self.assertEqual(up_emb["kind"], "speaker_embed")
                epath, emeta = ref_store.get_reference_file_path(up_emb["ref_id"])
                gen_id2 = "gen_emb_1"
                sf.write(str(temp_dir / f"{gen_id2}.wav"), np.zeros(24000, dtype=np.float32), 48000)
                (temp_dir / f"{gen_id2}.json").write_text(
                    json.dumps(
                        {
                            "engine": "v5-sref",
                            "model_id": "Irodori-TTS-1.3B-sref-v5-Q8_0.gguf",
                            "text": "テスト",
                            "ref_kind": "speaker_embed",
                            "ref_filename": emeta["filename"],
                            "ref_source": "upload",
                            "ref_sha256": emeta["sha256"],
                            "ref_temp_path": str(epath),
                            "params": {},
                        }
                    ),
                    encoding="utf-8",
                )
                saved_emb = library_store.save_to_library(gen_id2, "サンプルEmbed", gender="female")
                req_same_gen = batch_project.resolve_cast_to_request(
                    {"engine": "v5-small", "voice_mode": "library", "library_item_id": saved_emb["id"]},
                    text="テストです。",
                    project_dir=td_path,
                )
                self.assertEqual(req_same_gen.ref_kind, "speaker_embed")

                # Cross generation (v5 item used on v4.1-sref) falls back to preview WAV
                req_cross_gen = batch_project.resolve_cast_to_request(
                    {"engine": "v4.1-sref", "voice_mode": "library", "library_item_id": saved_emb["id"]},
                    text="テストです。",
                    project_dir=td_path,
                )
                self.assertEqual(req_cross_gen.ref_kind, "wav")

    def test_batch_assignment_resolution_and_runner_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            embed_path = _make_sample_embed(pdir)
            # is_cast_entry_assigned checks
            self.assertTrue(
                batch_project.is_cast_entry_assigned(
                    {
                        "engine": "v5-sref",
                        "voice_mode": "file",
                        "ref_path": str(embed_path),
                    }
                )
            )
            self.assertTrue(
                batch_project.is_cast_entry_assigned(
                    {
                        "engine": "v4.1-sref",
                        "voice_mode": "file",
                        "ref_path": str(embed_path),
                    }
                )
            )
            self.assertFalse(
                batch_project.is_cast_entry_assigned(
                    {
                        "engine": "v5-small",
                        "voice_mode": "file",
                        "ref_path": "foo.voice.gguf",
                    }
                )
            )

            # Production BatchJobManager path test with mocked EngineManager.generate
            chars = [
                {
                    "character_id": "sample_speaker",
                    "display_name": "サンプル話者",
                    "gender": "female",
                }
            ]
            lines = [
                {
                    "line_id": "L0001",
                    "speaker_id": "sample_speaker",
                    "speaker_name": "サンプル話者",
                    "type": "dialogue",
                    "text": "テスト台詞です。",
                }
            ]
            (pdir / "characters.json").write_text(json.dumps(chars, ensure_ascii=False), encoding="utf-8")
            (pdir / "lines.json").write_text(json.dumps(lines, ensure_ascii=False), encoding="utf-8")
            cast_doc = {
                "characters": {
                    "sample_speaker": batch_project.normalize_cast_entry(
                        {
                            "engine": "v5-sref",
                            "voice_mode": "file",
                            "ref_path": str(embed_path),
                        }
                    )
                }
            }
            (pdir / batch_project.CAST_FILENAME).write_text(
                json.dumps(cast_doc, ensure_ascii=False), encoding="utf-8"
            )

            seen_reqs: list[GenerateRequestData] = []

            class _StubEngineMgr:
                def generate(self, req: GenerateRequestData) -> GenerateResultData:
                    seen_reqs.append(req)
                    assert req.output_path is not None
                    out = Path(req.output_path)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(str(out), np.ones(4800, dtype=np.float32) * 0.1, 48000)
                    return GenerateResultData(
                        generation_id="stub1",
                        engine=req.engine,
                        model_id="stub-model",
                        wav_path=str(out),
                        sample_rate=48000,
                        duration_sec=0.1,
                        elapsed_sec=0.01,
                        used_params={},
                    )

            mgr = BatchJobManager(_StubEngineMgr())  # type: ignore[arg-type]
            snap = mgr.start_job(str(pdir), mode="all", overwrite=True)
            self.assertEqual(snap["total"], 1)
            mgr._worker.join(timeout=10.0)  # type: ignore[union-attr]
            final_snap = mgr.snapshot()
            self.assertEqual(final_snap["status"], "completed")
            self.assertEqual(final_snap["completed"], 1)
            self.assertEqual(final_snap["error_count"], 0)
            self.assertEqual(len(seen_reqs), 1)
            self.assertEqual(seen_reqs[0].engine, "v5-sref")
            self.assertEqual(seen_reqs[0].ref_kind, "speaker_embed")
            self.assertEqual(
                seen_reqs[0].ref_sha256,
                hashlib.sha256(embed_path.read_bytes()).hexdigest(),
            )


if __name__ == "__main__":
    unittest.main()
