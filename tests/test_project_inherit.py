from __future__ import annotations

import json
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

import app.batch_project as batch_project
import app.library_store as library_store
import app.main as app_main
import app.project_inherit as project_inherit
from app.config import AppConfig


def _write_dummy_wav(path: Path, *, duration_sec: float = 0.25, sr: int = 24000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1, int(sr * duration_sec))
    data = struct.pack("<" + "h" * n_frames, *([0] * n_frames))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(data)
    return path


def _make_project(
    root: Path,
    name: str,
    characters: list[dict],
    lines: list[dict] | None = None,
    cast_characters: dict[str, dict] | None = None,
) -> Path:
    pdir = root / name
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "characters.json").write_text(
        json.dumps({"project_id": name, "characters": characters}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if lines is None:
        lines = [
            {
                "line_id": f"L{idx:04d}",
                "speaker_id": ch["character_id"],
                "speaker_name": ch["display_name"],
                "type": "narration" if ch.get("role") == "narrator" else "dialogue",
                "text": "テスト用のセリフです。",
            }
            for idx, ch in enumerate(characters, start=1)
        ]
    (pdir / "lines.json").write_text(
        json.dumps({"project_id": name, "lines": lines}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if cast_characters is not None:
        batch_project.save_cast(pdir, cast_characters)
    return pdir


def _char(
    cid: str,
    display_name: str,
    *,
    aliases: list[str] | None = None,
    role: str = "character",
    line_count: int = 10,
) -> dict:
    return {
        "character_id": cid,
        "display_name": display_name,
        "aliases": aliases or [],
        "role": role,
        "line_count": line_count,
        "dialogue_line_count": 0 if role == "narrator" else line_count,
    }


class TestNameNormalizationAndScoring(unittest.TestCase):
    def test_normalization_rules_and_protections(self) -> None:
        self.assertEqual(project_inherit.normalize_character_name("アリス"), "アリス")
        self.assertEqual(project_inherit.normalize_character_name("アリス（回想）"), "アリス")
        self.assertEqual(project_inherit.normalize_character_name("アリス（幼少期）"), "アリス")
        self.assertEqual(project_inherit.normalize_character_name("アリスさん"), "アリス")
        self.assertEqual(project_inherit.normalize_character_name("ボブ様"), "ボブ")
        self.assertEqual(project_inherit.normalize_character_name("山田くん"), "山田")
        self.assertEqual(project_inherit.normalize_character_name("ハルちゃん"), "ハル")
        self.assertEqual(project_inherit.normalize_character_name("佐藤先生"), "佐藤")
        self.assertEqual(project_inherit.normalize_character_name("田中氏"), "田中")
        self.assertEqual(project_inherit.normalize_character_name("山田・太郎"), "山田太郎")
        self.assertEqual(project_inherit.normalize_character_name("山田　太郎"), "山田太郎")
        self.assertEqual(project_inherit.normalize_character_name("Ａｌｉｃｅ"), "alice")
        # Katakana prolonged sound mark "ー" must be preserved
        self.assertEqual(project_inherit.normalize_character_name("メアリー"), "メアリー")
        # Protected kinship words must not be stripped
        self.assertEqual(project_inherit.normalize_character_name("お姉さん"), "お姉さん")
        self.assertEqual(project_inherit.normalize_character_name("お兄さん"), "お兄さん")
        # Perspective narrator keeps subject inside parentheses
        self.assertEqual(
            project_inherit.normalize_character_name("地の文（キャラA）"),
            "地の文(キャラa)",
        )

    def test_scoring_tiers_and_guards(self) -> None:
        src_alice = _char("alice", "アリス")
        src_taro = _char("taro_full", "山田太郎")
        src_haruka = _char("haruka", "ハルカ", aliases=["ハル", "私"])
        src_clarice = _char("clarice", "クラリス")
        src_narr_a = _char("narr_a", "地の文（アリス）", role="narrator")
        src_narr_main = _char("narrator", "Narrator", aliases=["地の文"], role="narrator")
        src_sister = _char("sister", "お姉さん")

        # 1. Exact
        m_exact = project_inherit.score_character_pair(_char("c1", "アリス"), src_alice)
        self.assertIsNotNone(m_exact)
        self.assertEqual(m_exact["match_type"], "exact")
        self.assertEqual(m_exact["score"], 1.0)

        # 2. Normalized (parenthetical, honorific, space/middle dot, full-width)
        for variant in ("アリス（回想）", "アリス（幼少期）", "アリスさん", "アリス　ちゃん"):
            m_norm = project_inherit.score_character_pair(_char("c2", variant), src_alice)
            self.assertIsNotNone(m_norm, variant)
            self.assertEqual(m_norm["match_type"], "normalized", variant)

        m_taro = project_inherit.score_character_pair(_char("c3", "山田・太郎"), src_taro)
        self.assertIsNotNone(m_taro)
        self.assertEqual(m_taro["match_type"], "normalized")

        # 3. Alias match & first-person pronoun filtering
        m_alias = project_inherit.score_character_pair(_char("c4", "ハル"), src_haruka)
        self.assertIsNotNone(m_alias)
        self.assertEqual(m_alias["match_type"], "alias")

        m_pronoun = project_inherit.score_character_pair(_char("c4b", "私"), src_haruka)
        self.assertIsNone(m_pronoun)

        # 4. Partial match
        m_part = project_inherit.score_character_pair(_char("c5", "太郎"), src_taro)
        self.assertIsNotNone(m_part)
        self.assertEqual(m_part["match_type"], "partial")

        # 5. Fuzzy similarity match
        m_fuzzy = project_inherit.score_character_pair(_char("c6", "クラリサ"), src_clarice)
        self.assertIsNotNone(m_fuzzy)
        self.assertEqual(m_fuzzy["match_type"], "fuzzy")
        self.assertGreaterEqual(m_fuzzy["score"], 0.65)

        # Unrelated names excluded
        self.assertIsNone(project_inherit.score_character_pair(_char("c7", "ボブ"), src_alice))
        self.assertIsNone(project_inherit.score_character_pair(_char("c8", "佐藤花子"), src_taro))

        # Perspective narrator guard: 地の文（アリス） matches only アリス, never ボブ or plain Narrator
        self.assertEqual(
            project_inherit.score_character_pair(
                _char("na2", "地の文（アリス）", role="narrator"), src_narr_a
            )["match_type"],
            "exact",
        )
        self.assertIsNone(
            project_inherit.score_character_pair(
                _char("nb", "地の文（ボブ）", role="narrator"), src_narr_a
            )
        )
        self.assertIsNone(
            project_inherit.score_character_pair(
                _char("na2", "地の文（アリス）", role="narrator"), src_narr_main
            )
        )

        # Kinship word protection: お姉さん is preserved and does not mismatch unrelated names
        self.assertEqual(
            project_inherit.score_character_pair(
                _char("c9", "お姉さん（回想）"), src_sister
            )["match_type"],
            "normalized",
        )
        self.assertIsNone(
            project_inherit.score_character_pair(_char("c10", "田中花子"), src_sister)
        )


class TestProjectInheritPreviewAndApply(unittest.TestCase):
    def test_preview_filters_unassigned_targets_and_assigned_sources(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_chars = [
                _char("alice_s", "アリス", line_count=50),
                _char("alice_past_s", "アリス（過去）", line_count=10),
                _char("bob_s", "ボブ", line_count=30),
                _char("unassigned_s", "佐藤花子", line_count=20),
            ]
            src_cast = {
                "alice_s": {"engine": "v5-sref", "voice_mode": "sref", "sref": "sref:11111"},
                "alice_past_s": {"engine": "v4.1-sref", "voice_mode": "sref", "sref": "sref:22222"},
                "bob_s": {"engine": "v5-sref", "voice_mode": "sref", "sref": "sref:33333"},
                "unassigned_s": {"engine": "v4.1-sref", "voice_mode": "unassigned"},
            }
            src_dir = _make_project(root, "vol1", src_chars, cast_characters=src_cast)

            tgt_chars = [
                _char("alice_t", "アリス", line_count=40),
                _char("bob_t", "ボブ", line_count=20),
                _char("hanako_t", "佐藤花子", line_count=15),
                _char("ken_t", "鈴木健", line_count=5),
            ]
            # bob_t is already assigned -> should NOT appear in preview
            tgt_cast = {
                "alice_t": {"engine": "v4.1-sref", "voice_mode": "unassigned"},
                "bob_t": {"engine": "v5-sref", "voice_mode": "sref", "sref": "sref:99999"},
                "hanako_t": {"engine": "v4.1-sref", "voice_mode": "unassigned"},
                "ken_t": {"engine": "v4.1-sref", "voice_mode": "unassigned"},
            }
            tgt_dir = _make_project(root, "vol2", tgt_chars, cast_characters=tgt_cast)

            preview = project_inherit.build_inherit_preview(tgt_dir, src_dir)
            self.assertEqual(preview["target_unassigned_count"], 3)
            self.assertEqual(preview["source_assigned_count"], 3)
            self.assertEqual(preview["matched_count"], 1)
            self.assertEqual(preview["unmatched_count"], 2)

            match = preview["matches"][0]
            self.assertEqual(match["target_character_id"], "alice_t")
            # Multiple candidates sorted: exact first, normalized second
            self.assertEqual(len(match["candidates"]), 2)
            self.assertEqual(match["candidates"][0]["source_character_id"], "alice_s")
            self.assertEqual(match["candidates"][0]["match_type"], "exact")
            self.assertEqual(match["candidates"][1]["source_character_id"], "alice_past_s")
            self.assertEqual(match["candidates"][1]["match_type"], "normalized")

            with self.assertRaises(ValueError):
                project_inherit.build_inherit_preview(tgt_dir, tgt_dir)

    def test_apply_copies_only_approved_all_voice_modes_and_preserves_others(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lib_dir = root / "library"
            lib_refs = lib_dir / "_refs"
            (lib_dir / "female").mkdir(parents=True, exist_ok=True)
            lib_refs.mkdir(parents=True, exist_ok=True)

            lib_wav = _write_dummy_wav(lib_dir / "female" / "lib_alice.wav")
            (lib_dir / "female" / "lib_alice.json").write_text(
                json.dumps(
                    {
                        "id": "lib_001",
                        "name": "ライブラリ声A",
                        "gender": "female",
                        "engine": "v5-sref",
                        "sref": "sref:55555",
                        "wav_file": "lib_alice.wav",
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            # Create source files under source project (relative wav, speaker embed, voice gguf)
            src_dir = root / "vol1"
            rel_wav = _write_dummy_wav(src_dir / "refs" / "alice_rel.wav")
            embed_file = src_dir / "refs" / "bob.speaker.safetensors"
            embed_file.write_bytes(b"dummy_embed")
            gguf_file = src_dir / "refs" / "chris.voice.gguf"
            gguf_file.write_bytes(b"GGUFdummy")

            src_chars = [
                _char("s_sref", "アリス", line_count=40),
                _char("s_wav", "ベス", line_count=35),
                _char("s_embed", "ボブ", line_count=30),
                _char("s_gguf", "クリス", line_count=25),
                _char("s_lib", "デイジー", line_count=20),
                _char("s_vc", "エレン", line_count=15),
                _char("s_rej", "フランク", line_count=10),
                _char("s_pend", "グレース", line_count=8),
                _char("s_keep", "ハルカ", line_count=5),
            ]
            src_cast = {
                "s_sref": {
                    "engine": "v5-sref",
                    "voice_mode": "sref",
                    "sref": "sref:100:0.7,200:0.3?t=1.25",
                    "style_caption": "ソース側スタイル（コピーしない）",
                    "playback_speed": 1.35,
                },
                "s_wav": {
                    "engine": "v4.1-sref",
                    "voice_mode": "file",
                    "ref_path": "refs/alice_rel.wav",
                },
                "s_embed": {
                    "engine": "v5-small",
                    "voice_mode": "file",
                    "ref_path": str(embed_file),
                },
                "s_gguf": {
                    "engine": "v5-sref",
                    "voice_mode": "file",
                    "ref_path": str(gguf_file),
                },
                "s_lib": {
                    "engine": "v5-sref",
                    "voice_mode": "library",
                    "library_item_id": "lib_001",
                    "library_use_mode": "wav",
                    "sref": "sref:55555",
                },
                "s_vc": {
                    "engine": "v5-small",
                    "voice_mode": "voice_caption",
                    "voice_caption": "落ち着いた大人の女性の声。",
                },
                "s_rej": {
                    "engine": "v4.1-sref",
                    "voice_mode": "sref",
                    "sref": "sref:77777",
                },
                "s_pend": {
                    "engine": "v4.1-sref",
                    "voice_mode": "sref",
                    "sref": "sref:88888",
                },
                "s_keep": {
                    "engine": "v4.1-sref",
                    "voice_mode": "sref",
                    "sref": "sref:66666",
                },
            }
            _make_project(root, "vol1", src_chars, cast_characters=src_cast)

            tgt_chars = [
                _char("t_sref", "アリス（回想）", line_count=40),
                _char("t_wav", "ベス", line_count=35),
                _char("t_embed", "ボブ", line_count=30),
                _char("t_gguf", "クリス", line_count=25),
                _char("t_lib", "デイジー", line_count=20),
                _char("t_vc", "エレン", line_count=15),
                _char("t_rej", "フランク", line_count=10),
                _char("t_pend", "グレース", line_count=8),
                _char("t_keep", "ハルカ", line_count=5),
            ]
            tgt_cast = {
                "t_sref": {
                    "engine": "v4.1-sref",
                    "voice_mode": "unassigned",
                    "gender": "female",
                    "ref_path": "stale_path.wav",
                    "style_caption": "ターゲット側スタイル維持",
                    "playback_speed": 1.15,
                },
                "t_wav": {"engine": "v5-sref", "voice_mode": "unassigned", "gender": "female"},
                "t_embed": {"engine": "v4.1-sref", "voice_mode": "unassigned", "gender": "male"},
                "t_gguf": {"engine": "v4.1-sref", "voice_mode": "unassigned", "gender": "male"},
                "t_lib": {"engine": "v4.1-sref", "voice_mode": "unassigned", "gender": "female"},
                "t_vc": {"engine": "v4.1-sref", "voice_mode": "unassigned", "gender": "female"},
                "t_rej": {"engine": "v4.1-sref", "voice_mode": "unassigned", "gender": "male"},
                "t_pend": {"engine": "v4.1-sref", "voice_mode": "unassigned", "gender": "female"},
                "t_keep": {
                    "engine": "v5-sref",
                    "voice_mode": "sref",
                    "sref": "sref:99999",
                    "gender": "female",
                },
            }
            tgt_dir = _make_project(root, "vol2", tgt_chars, cast_characters=tgt_cast)

            with (
                mock.patch.object(library_store, "LIBRARY_DIR", lib_dir),
                mock.patch.object(library_store, "LIBRARY_REFS_DIR", lib_refs),
            ):
                # Preview should show library item name
                prev = project_inherit.build_inherit_preview(tgt_dir, src_dir)
                lib_match = next(
                    m for m in prev["matches"] if m["target_character_id"] == "t_lib"
                )
                self.assertEqual(
                    lib_match["candidates"][0]["voice_preview"]["library_item_name"],
                    "ライブラリ声A",
                )
                self.assertTrue(lib_match["candidates"][0]["voice_preview"]["library_exists"])

                approvals = [
                    {"target_character_id": "t_sref", "source_character_id": "s_sref"},
                    {"target_character_id": "t_wav", "source_character_id": "s_wav"},
                    {"target_character_id": "t_embed", "source_character_id": "s_embed"},
                    {"target_character_id": "t_gguf", "source_character_id": "s_gguf"},
                    {"target_character_id": "t_lib", "source_character_id": "s_lib"},
                    {"target_character_id": "t_vc", "source_character_id": "s_vc"},
                    # Already assigned target must be skipped even if sent in approvals
                    {"target_character_id": "t_keep", "source_character_id": "s_keep"},
                ]
                res = project_inherit.apply_inherit_cast(tgt_dir, src_dir, approvals)

                self.assertEqual(res["applied_count"], 6)
                self.assertEqual(res["skipped_count"], 1)
                self.assertEqual(res["skipped"][0]["reason"], "already_assigned")

                chars = res["characters"]
                # sref mode: blend + ?t preserved, stale ref_path cleared, target metadata kept
                self.assertEqual(chars["t_sref"]["engine"], "v5-sref")
                self.assertEqual(chars["t_sref"]["voice_mode"], "sref")
                self.assertEqual(chars["t_sref"]["sref"], "sref:100:0.7,200:0.3?t=1.25")
                self.assertEqual(chars["t_sref"]["ref_path"], "")
                self.assertEqual(chars["t_sref"]["gender"], "female")
                self.assertEqual(chars["t_sref"]["style_caption"], "ターゲット側スタイル維持")
                self.assertEqual(chars["t_sref"]["playback_speed"], 1.15)

                # file mode (.wav relative path resolved against source_project_dir)
                self.assertEqual(chars["t_wav"]["engine"], "v4.1-sref")
                self.assertEqual(chars["t_wav"]["voice_mode"], "file")
                self.assertEqual(Path(chars["t_wav"]["ref_path"]).resolve(), rel_wav.resolve())

                # file mode (.speaker.safetensors)
                self.assertEqual(chars["t_embed"]["engine"], "v5-small")
                self.assertEqual(chars["t_embed"]["voice_mode"], "file")
                self.assertEqual(chars["t_embed"]["ref_path"], str(embed_file))

                # file mode (.voice.gguf)
                self.assertEqual(chars["t_gguf"]["engine"], "v5-sref")
                self.assertEqual(chars["t_gguf"]["voice_mode"], "file")
                self.assertEqual(chars["t_gguf"]["ref_path"], str(gguf_file))

                # library mode
                self.assertEqual(chars["t_lib"]["engine"], "v5-sref")
                self.assertEqual(chars["t_lib"]["voice_mode"], "library")
                self.assertEqual(chars["t_lib"]["library_item_id"], "lib_001")
                self.assertEqual(chars["t_lib"]["library_use_mode"], "wav")

                # voice_caption mode
                self.assertEqual(chars["t_vc"]["engine"], "v5-small")
                self.assertEqual(chars["t_vc"]["voice_mode"], "voice_caption")
                self.assertEqual(chars["t_vc"]["voice_caption"], "落ち着いた大人の女性の声。")

                # Rejected / undecided / already-assigned remain untouched
                self.assertEqual(chars["t_rej"]["voice_mode"], "unassigned")
                self.assertEqual(chars["t_pend"]["voice_mode"], "unassigned")
                self.assertEqual(chars["t_keep"]["sref"], "sref:99999")

                # Verify full compatibility with batch_project summary & request resolution
                summary = batch_project.load_project_summary(tgt_dir)
                self.assertEqual(summary["stats"]["assigned_characters"], 7)
                req_sref = batch_project.resolve_cast_to_request(
                    chars["t_sref"], text="テストです。", project_dir=tgt_dir
                )
                self.assertEqual(req_sref.engine, "v5-sref")
                self.assertEqual(req_sref.sref, "sref:100:0.7,200:0.3?t=1.25")
                req_wav = batch_project.resolve_cast_to_request(
                    chars["t_wav"], text="テストです。", project_dir=tgt_dir
                )
                self.assertEqual(req_wav.ref_kind, "wav")
                req_lib = batch_project.resolve_cast_to_request(
                    chars["t_lib"], text="テストです。", project_dir=tgt_dir
                )
                self.assertEqual(req_lib.ref_kind, "wav")
                self.assertEqual(Path(req_lib.ref_path).resolve(), lib_wav.resolve())

    def test_list_inherit_source_candidates_and_api_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_nocast = _make_project(
                root,
                "proj_nocast",
                [_char("a", "アリス")],
                cast_characters=None,
            )
            p_assigned = _make_project(
                root,
                "proj_assigned",
                [_char("a", "アリス"), _char("b", "ボブ")],
                cast_characters={
                    "a": {"engine": "v5-sref", "voice_mode": "sref", "sref": "sref:12345"},
                    "b": {"engine": "v4.1-sref", "voice_mode": "unassigned"},
                },
            )
            p_current = _make_project(
                root,
                "proj_current",
                [_char("a", "アリス"), _char("b", "ボブ")],
                cast_characters=None,
            )

            fake_cfg = AppConfig(
                recent_projects=[
                    str(p_current),
                    str(p_nocast),
                    str(p_assigned),
                    str(root / "nonexistent_dir"),
                ]
            )

            with mock.patch.object(app_main, "load_config", return_value=fake_cfg):
                client = TestClient(app_main.app)

                # 1. inherit-sources excludes current project and prioritizes cast-assigned project
                r_src = client.get(
                    "/api/batch/project/inherit-sources",
                    params={"exclude_dir": str(p_current)},
                )
                self.assertEqual(r_src.status_code, 200)
                sources = r_src.json()["sources"]
                self.assertEqual(len(sources), 2)
                self.assertEqual(sources[0]["project_id"], "proj_assigned")
                self.assertEqual(sources[0]["assigned_characters"], 1)
                self.assertEqual(sources[1]["project_id"], "proj_nocast")

                # 2. inherit-preview
                r_prev = client.post(
                    "/api/batch/project/inherit-preview",
                    json={
                        "project_dir": str(p_current),
                        "source_project_dir": str(p_assigned),
                    },
                )
                self.assertEqual(r_prev.status_code, 200)
                pdata = r_prev.json()
                self.assertEqual(pdata["matched_count"], 1)
                self.assertEqual(pdata["matches"][0]["target_character_id"], "a")

                # Same project returns 400
                r_same = client.post(
                    "/api/batch/project/inherit-preview",
                    json={
                        "project_dir": str(p_current),
                        "source_project_dir": str(p_current),
                    },
                )
                self.assertEqual(r_same.status_code, 400)

                # 3. inherit-apply
                r_apply = client.post(
                    "/api/batch/project/inherit-apply",
                    json={
                        "project_dir": str(p_current),
                        "source_project_dir": str(p_assigned),
                        "approvals": [
                            {"target_character_id": "a", "source_character_id": "a"}
                        ],
                    },
                )
                self.assertEqual(r_apply.status_code, 200)
                adata = r_apply.json()
                self.assertEqual(adata["applied_count"], 1)
                self.assertEqual(adata["characters"]["a"]["sref"], "sref:12345")
                self.assertEqual(adata["characters"]["b"]["voice_mode"], "unassigned")
