from __future__ import annotations

import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from app.batch_project import (
    CAST_FILENAME,
    load_or_init_cast,
    load_project_summary,
    save_cast,
)
from app.batch_runner import BatchJobManager
from app.config import AppConfig
from app.engines.base import GenerateRequestData, GenerateResultData
from app.engines.sref_engine import SrefEngine


def _make_dummy_wav_bytes(duration_sec: float = 0.25, sr: int = 24000) -> bytes:
    samples = np.full((int(sr * duration_sec),), 0.05, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _create_mini_project(root: Path) -> Path:
    chars = [
        {"character_id": "narrator", "display_name": "ナレーター", "role": "narrator"},
        {"character_id": "alice", "display_name": "アリス", "role": "character"},
    ]
    lines = [
        {
            "line_id": "L0001",
            "speaker_id": "narrator",
            "speaker_name": "ナレーター",
            "type": "narration",
            "text": "静かな朝だった。",
        },
        {
            "line_id": "L0002",
            "speaker_id": "alice",
            "speaker_name": "アリス",
            "type": "dialogue",
            "text": "おはようございます。",
        },
    ]
    (root / "characters.json").write_text(json.dumps(chars, ensure_ascii=False), encoding="utf-8")
    (root / "lines.json").write_text(json.dumps(lines, ensure_ascii=False), encoding="utf-8")
    return root


class TestVoiceStableCastPersistence(unittest.TestCase):
    def test_defaults_and_non_destructive_save(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdir = _create_mini_project(Path(tmp))
            summary0 = load_project_summary(pdir)
            self.assertEqual(summary0["voice_stable"], {"narration": False, "dialogue": False})

            chars_map = {
                "narrator": {
                    "engine": "v5-sref",
                    "voice_mode": "sref",
                    "sref": "sref:12345",
                },
                "alice": {
                    "engine": "v5-sref",
                    "voice_mode": "sref",
                    "sref": "sref:99999",
                },
            }
            saved = save_cast(
                pdir,
                chars_map,
                voice_stable={"narration": True, "dialogue": False},
            )
            self.assertEqual(saved["voice_stable"], {"narration": True, "dialogue": False})

            # Legacy callers passing voice_stable=None must preserve existing toggles
            saved_preserve = save_cast(pdir, chars_map)
            self.assertEqual(saved_preserve["voice_stable"], {"narration": True, "dialogue": False})

            reloaded = load_or_init_cast(pdir, [])
            self.assertEqual(reloaded["voice_stable"], {"narration": True, "dialogue": False})

            summary1 = load_project_summary(pdir)
            self.assertEqual(summary1["voice_stable"], {"narration": True, "dialogue": False})
            raw_cast = json.loads((pdir / CAST_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(raw_cast["voice_stable"], {"narration": True, "dialogue": False})


class TestBatchRunnerVoiceStable(unittest.TestCase):
    def test_narration_on_dialogue_off_per_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdir = _create_mini_project(Path(tmp))
            save_cast(
                pdir,
                {
                    "narrator": {
                        "engine": "v5-sref",
                        "voice_mode": "sref",
                        "sref": "sref:12345",
                    },
                    "alice": {
                        "engine": "v5-sref",
                        "voice_mode": "sref",
                        "sref": "sref:99999",
                    },
                },
                voice_stable={"narration": True, "dialogue": False},
            )

            seen_requests: list[tuple[str, bool]] = []

            class FakeEngineManager:
                def generate(self, req: GenerateRequestData) -> GenerateResultData:
                    seen_requests.append((req.line_type or "", bool(req.params.get("voice_stable", False))))
                    assert req.output_path is not None
                    Path(req.output_path).write_bytes(_make_dummy_wav_bytes())
                    return GenerateResultData(
                        generation_id="g1",
                        engine=req.engine,
                        model_id="fake",
                        wav_path=req.output_path,
                        sample_rate=24000,
                        duration_sec=0.25,
                        elapsed_sec=0.01,
                        used_params={"voice_stable": bool(req.params.get("voice_stable", False))},
                    )

            mgr = BatchJobManager(FakeEngineManager())  # type: ignore[arg-type]
            mgr.start_job(str(pdir), mode="all", skip_existing=False)
            for _ in range(100):
                snap = mgr.snapshot()
                if snap["status"] in ("completed", "failed", "cancelled"):
                    break
                time.sleep(0.02)
            snap = mgr.snapshot()
            self.assertEqual(snap["status"], "completed")
            self.assertEqual(snap["completed"], 2)
            self.assertEqual(seen_requests, [("narration", True), ("dialogue", False)])


class TestSrefEngineVoiceStablePayload(unittest.TestCase):
    def test_payload_forwarding_and_legacy_fallback(self) -> None:
        wav_bytes = _make_dummy_wav_bytes()

        class FakeResp:
            def __init__(self, content: bytes) -> None:
                self.status_code = 200
                self.content = content
                self.headers = {"X-Speech-Seed": "42"}
                self.text = ""

        def run_case(supported_opts: set[str], req_vs: bool) -> tuple[dict, dict]:
            eng = SrefEngine("v5-sref")
            eng._port = 18081
            eng._supported_options = set(supported_opts)
            captured: list[dict] = []

            def fake_post(url: str, json: dict | None = None, **kwargs: object) -> FakeResp:
                if json is not None:
                    captured.append(dict(json))
                return FakeResp(wav_bytes)

            cfg = AppConfig()
            req = GenerateRequestData(
                engine="v5-sref",
                text="こんにちは。",
                sref="sref:12345",
                params={"voice_stable": req_vs, "seed": 42} if req_vs else {"seed": 42},
            )
            with tempfile.TemporaryDirectory() as tmp:
                req.output_path = str(Path(tmp) / "out.wav")
                with (
                    mock.patch.object(eng, "ensure_loaded", return_value=None),
                    mock.patch("app.engines.sref_engine.httpx.post", side_effect=fake_post),
                ):
                    res = eng.generate(cfg, req)
            return captured[0], res.used_params

        payload_on, used_on = run_case({"voice", "seed", "duration_scale", "voice_stable"}, True)
        self.assertIs(payload_on.get("voice_stable"), True)
        self.assertIs(used_on.get("voice_stable"), True)

        payload_off, used_off = run_case({"voice", "seed", "duration_scale", "voice_stable"}, False)
        self.assertNotIn("voice_stable", payload_off)
        self.assertIs(used_off.get("voice_stable"), False)

        # Older speech.exe that does not list voice_stable must not receive it
        payload_legacy, used_legacy = run_case({"voice", "seed", "duration_scale"}, True)
        self.assertNotIn("voice_stable", payload_legacy)
        self.assertIs(used_legacy.get("voice_stable"), False)


if __name__ == "__main__":
    unittest.main()
