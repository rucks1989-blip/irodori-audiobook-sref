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

from app import config as cfg_mod
from app.batch_project import load_batch_warnings
from app.batch_runner import BatchJobManager
from app.config import AppConfig, SrefConfig, V5SrefConfig
from app.engines.base import GenerateRequestData, GenerateResultData
from app.engines.sref_engine import SrefEngine
from app.sref_preprocess import split_long_japanese_text


def _make_dummy_wav_bytes(duration_sec: float = 0.25, sr: int = 24000) -> tuple[bytes, np.ndarray, int]:
    samples = np.full((int(sr * duration_sec),), 0.05, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue(), samples, sr


class TestSrefSplitConfig(unittest.TestCase):
    def test_defaults_and_legacy_compat(self) -> None:
        default_sref = SrefConfig()
        self.assertEqual(default_sref.split_mode, "off")
        self.assertFalse(default_sref.client_sentence_split)

        legacy_on = SrefConfig.model_validate({"client_sentence_split": True})
        self.assertEqual(legacy_on.split_mode, "sentence")
        self.assertTrue(legacy_on.client_sentence_split)

        legacy_off = SrefConfig.model_validate({"client_sentence_split": False})
        self.assertEqual(legacy_off.split_mode, "off")
        self.assertFalse(legacy_off.client_sentence_split)

        long_cfg = SrefConfig.model_validate({"split_mode": "long_110", "client_sentence_split": True})
        self.assertEqual(long_cfg.split_mode, "long_110")
        self.assertFalse(long_cfg.client_sentence_split)

        v5_default = V5SrefConfig()
        self.assertTrue(v5_default.auto_split_multi_sentence)
        self.assertFalse(v5_default.client_sentence_split)

    def test_update_config_syncs_split_mode_and_legacy_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_cfg_path = Path(tmp) / "config.json"
            with mock.patch.object(cfg_mod, "CONFIG_PATH", tmp_cfg_path):
                updated1 = cfg_mod.update_config({"sref": {"split_mode": "long_110"}})
                self.assertEqual(updated1.sref.split_mode, "long_110")
                self.assertFalse(updated1.sref.client_sentence_split)

                updated2 = cfg_mod.update_config({"sref": {"client_sentence_split": True}})
                self.assertEqual(updated2.sref.split_mode, "sentence")
                self.assertTrue(updated2.sref.client_sentence_split)

                updated3 = cfg_mod.update_config({"sref": {"client_sentence_split": False}})
                self.assertEqual(updated3.sref.split_mode, "off")
                self.assertFalse(updated3.sref.client_sentence_split)


class TestLong110Splitter(unittest.TestCase):
    def test_narration_under_or_equal_110_with_multiple_periods_not_split(self) -> None:
        text = "朝霧が晴れた。鳥が鳴いた。街が目を覚ました。"
        self.assertLessEqual(len(text), 110)
        chunks, emerg = split_long_japanese_text(text, line_type="narration")
        self.assertEqual(chunks, [text])
        self.assertFalse(emerg)

    def test_narration_over_110_splits_at_period_within_110(self) -> None:
        # 80 chars ending with '。' (index 79), then 50 chars ending with '。' (index 129) -> total 130
        part1 = "あ" * 79 + "。"
        part2 = "い" * 49 + "。"
        text = part1 + part2
        self.assertEqual(len(part1), 80)
        self.assertEqual(len(text), 130)
        chunks, emerg = split_long_japanese_text(text, line_type="narration")
        self.assertFalse(emerg)
        self.assertEqual(chunks, [part1, part2])

    def test_narration_without_period_falls_back_to_comma_then_force(self) -> None:
        # Comma at index 89 (len 90), remaining 40 chars without periods -> 130 total
        part1 = "か" * 89 + "、"
        part2 = "き" * 40
        text = part1 + part2
        self.assertEqual(len(text), 130)
        chunks, emerg = split_long_japanese_text(text, line_type="narration")
        self.assertFalse(emerg)
        self.assertEqual(chunks, [part1, part2])

        # Neither period nor comma -> force split at 110
        plain_long = "さ" * 130
        chunks2, emerg2 = split_long_japanese_text(plain_long, line_type="narration")
        self.assertFalse(emerg2)
        self.assertEqual([len(c) for c in chunks2], [110, 20])

    def test_dialogue_115_chars_with_periods_not_split(self) -> None:
        # 115 chars dialogue with 3 periods -> must NOT split
        text = ("う" * 37 + "。") * 3 + ("え" * 1)
        self.assertEqual(len(text), 115)
        chunks, emerg = split_long_japanese_text(text, line_type="dialogue")
        self.assertEqual(chunks, [text])
        self.assertFalse(emerg)

    def test_dialogue_over_120_chars_triggers_emergency_split(self) -> None:
        part1 = "お" * 79 + "。"
        part2 = "か" * 49 + "。"
        text = part1 + part2
        self.assertEqual(len(text), 130)
        chunks, emerg = split_long_japanese_text(text, line_type="dialogue")
        self.assertTrue(emerg)
        self.assertEqual(chunks, [part1, part2])

    def test_unspecified_line_type_uses_narration_110_limit(self) -> None:
        part1 = "た" * 79 + "。"
        part2 = "ち" * 34 + "。"
        text = part1 + part2
        self.assertEqual(len(text), 115)
        chunks, emerg = split_long_japanese_text(text, line_type=None)
        self.assertFalse(emerg)
        self.assertEqual(chunks, [part1, part2])


class TestSrefEngineAndBatchIntegration(unittest.TestCase):
    def _run_engine_with_capture(
        self,
        *,
        engine_id: str,
        cfg: AppConfig,
        text: str,
        line_type: str | None = None,
        params: dict | None = None,
        tail_cut_on_first: bool = False,
    ) -> tuple[list[list[str]], GenerateResultData]:
        eng = SrefEngine(engine_id)  # type: ignore[arg-type]
        eng._port = 18080
        wav_bytes, samples, sr = _make_dummy_wav_bytes()
        recorded_pieces: list[list[str]] = []

        def fake_run_once(_cfg, _req, **kwargs):
            pieces = list(kwargs["pieces"])
            recorded_pieces.append(pieces)
            is_cut = tail_cut_on_first and kwargs["attempt_idx"] in (0, 1)
            return {
                "wav_bytes": wav_bytes,
                "data": samples,
                "sr": sr,
                "seed": kwargs["seed"] or 12345,
                "duration_scale": kwargs["duration_scale"],
                "sentence_count": len(pieces),
                "tail_info": {
                    "is_tail_cut": is_cut,
                    "last_50ms_db": -15.0 if is_cut else -45.0,
                    "utterance_median_db": -22.0,
                    "trailing_silence_sec": 0.0 if is_cut else 0.12,
                },
                "attempt_idx": kwargs["attempt_idx"],
                "strategy": kwargs["strategy"],
                "ref_wav_bytes": None,
                "ref_effective_sha": None,
            }

        with tempfile.TemporaryDirectory() as tmp:
            out_wav = Path(tmp) / "out.wav"
            req = GenerateRequestData(
                engine=engine_id,  # type: ignore[arg-type]
                text=text,
                sref="sref:12345",
                output_path=str(out_wav),
                line_type=line_type,
                params=params or {},
            )
            with mock.patch.object(eng, "ensure_loaded", return_value=None), mock.patch.object(
                eng, "_run_pieces_once", side_effect=fake_run_once
            ):
                res = eng.generate(cfg, req)
        return recorded_pieces, res

    def test_v41_modes_and_v5_untouched(self) -> None:
        multi = "今日はいい天気です。明日も晴れるでしょう。"

        # 1. off (default)
        cfg_off = AppConfig(sref=SrefConfig(split_mode="off"))
        pieces_off, res_off = self._run_engine_with_capture(
            engine_id="v4.1-sref", cfg=cfg_off, text=multi, line_type="narration"
        )
        self.assertEqual(pieces_off, [[multi]])
        self.assertEqual(res_off.used_params["split_mode"], "off")

        # 2. sentence
        cfg_sent = AppConfig(sref=SrefConfig(split_mode="sentence"))
        pieces_sent, res_sent = self._run_engine_with_capture(
            engine_id="v4.1-sref", cfg=cfg_sent, text=multi, line_type="narration"
        )
        self.assertEqual(pieces_sent, [["今日はいい天気です。", "明日も晴れるでしょう。"]])
        self.assertEqual(res_sent.used_params["split_mode"], "sentence")

        # 3. long_110: <=110 narration not split, >110 narration split, <=120 dialogue not split even on tail retry
        cfg_long = AppConfig(sref=SrefConfig(split_mode="long_110"))
        dlg_115 = ("う" * 37 + "。") * 3 + "え"
        pieces_dlg, res_dlg = self._run_engine_with_capture(
            engine_id="v4.1-sref",
            cfg=cfg_long,
            text=dlg_115,
            line_type="dialogue",
            tail_cut_on_first=True,
        )
        # All 3 attempts (initial + 2 tail guard retries) must keep dialogue intact (no split_fallback)
        self.assertEqual(len(pieces_dlg), 3)
        self.assertTrue(all(p == [dlg_115] for p in pieces_dlg))
        self.assertFalse(res_dlg.used_params["long_dialogue_split"])

        # 4. v5-sref behavior untouched (multi-sentence auto-split ON, scope tags NOT split)
        pieces_v5, res_v5 = self._run_engine_with_capture(
            engine_id="v5-sref", cfg=cfg_long, text=multi, line_type="narration"
        )
        self.assertEqual(pieces_v5, [["今日はいい天気です。", "明日も晴れるでしょう。"]])
        self.assertTrue(res_v5.used_params["auto_split_applied"])

        tagged = "<whisper>ひそひそ話。聞こえるかな。</whisper>"
        pieces_v5_tag, res_v5_tag = self._run_engine_with_capture(
            engine_id="v5-sref", cfg=cfg_long, text=tagged, line_type="narration"
        )
        self.assertEqual(pieces_v5_tag, [[tagged]])
        self.assertFalse(res_v5_tag.used_params["auto_split_applied"])

    def test_batch_runner_records_long_dialogue_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp)
            chars = [{"character_id": "haruka", "display_name": "ハルカ", "role": "character"}]
            long_dlg = "「" + ("あ" * 79 + "。") + ("い" * 50 + "。") + "」"
            lines = [
                {
                    "line_id": "L0001",
                    "speaker_id": "haruka",
                    "type": "dialogue",
                    "text": long_dlg,
                }
            ]
            (pdir / "characters.json").write_text(json.dumps(chars, ensure_ascii=False), encoding="utf-8")
            (pdir / "lines.json").write_text(json.dumps(lines, ensure_ascii=False), encoding="utf-8")
            (pdir / "koe_seed_cast.json").write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "characters": {
                            "haruka": {
                                "engine": "v4.1-sref",
                                "voice_mode": "sref",
                                "sref": "sref:12345",
                            }
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            class FakeManager:
                def generate(self, req: GenerateRequestData) -> GenerateResultData:
                    wav_bytes, _, sr = _make_dummy_wav_bytes()
                    Path(req.output_path).write_bytes(wav_bytes)  # type: ignore[arg-type]
                    return GenerateResultData(
                        generation_id="testgen",
                        engine="v4.1-sref",
                        model_id="dummy.gguf",
                        wav_path=str(req.output_path),
                        sample_rate=sr,
                        duration_sec=0.25,
                        elapsed_sec=0.05,
                        used_params={
                            "sentence_count": 2,
                            "tail_retry_count": 0,
                            "tail_cut_suspect": False,
                            "long_dialogue_split": True,
                            "long_dialogue_char_count": 130,
                        },
                    )

            mgr = BatchJobManager(FakeManager())  # type: ignore[arg-type]
            mgr.start_job(str(pdir), mode="all")
            for _ in range(50):
                snap = mgr.snapshot()
                if snap["status"] == "completed":
                    break
                time.sleep(0.05)
            self.assertEqual(mgr.snapshot()["status"], "completed")
            warnings = load_batch_warnings(pdir)
            self.assertEqual(len(warnings), 1)
            self.assertEqual(warnings[0]["line_id"], "L0001")
            self.assertTrue(warnings[0]["long_dialogue_split"])
            self.assertEqual(warnings[0]["warning_type"], "long_dialogue_split")


if __name__ == "__main__":
    unittest.main()
