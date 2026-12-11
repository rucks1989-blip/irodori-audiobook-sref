from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.batch_project import (
    _pick_sample_lines,
    infer_character_gender,
    load_or_init_cast,
    load_raw_characters,
    normalize_cast_entry,
)
from app.sref_prior import (
    CONTRAST_MAX_TEMPERATURE,
    CONTRAST_WEIGHT_A_CHOICES,
    GENDER_BANDS,
    MT19937_64,
    format_sref,
    get_sref_prior_for_engine,
    parse_sref_spec,
    pick_diverse_contrast_sref,
    pick_diverse_sref,
    pick_diverse_srefs_bulk,
    predict_band,
    resolve_gguf_path_for_engine,
)


def _require_gguf(testcase: unittest.TestCase, engine: str) -> None:
    if not resolve_gguf_path_for_engine(engine).is_file():
        testcase.skipTest(f"GGUF model for {engine} is not present locally")


class TestMT19937AndPrior(unittest.TestCase):
    def test_mt19937_64_standard_vector(self) -> None:
        rng = MT19937_64(5489)
        val = 0
        for _ in range(10000):
            val = rng.next_u64()
        self.assertEqual(val, 9981545732273789042)

    def test_prior_properties_both_models(self) -> None:
        for eng in ("v4.1-sref", "v5-sref"):
            _require_gguf(self, eng)
            prior = get_sref_prior_for_engine(eng)
            self.assertEqual(prior.latent_dim, 64)
            self.assertEqual(prior.num_bands, 4)
            self.assertEqual(prior.num_components, 5)

            # predict_band matches sample_u_with_info across seeds
            for s in (0, 1, 42, 256, 4096, 123456, 9999999, (1 << 64) - 1):
                _, band, _ = prior.sample_u_with_info(s, 1.0)
                self.assertEqual(predict_band(s, prior.num_bands), band)

            # Temperature 0 snaps to active component mean
            for s in range(32):
                u0, band, comp = prior.sample_u_with_info(s, 0.0)
                self.assertGreater(float(prior.weights[band, comp]), 0.0)
                self.assertLess(float(np.max(np.abs(u0 - prior.means[band, comp]))), 1e-6)

            # Blend normalization matches
            ua = prior.sample_u(256, 1.25)
            ub = prior.sample_u(4096, 1.25)
            want = (0.5 * ua.astype(np.float64) + 0.5 * ub.astype(np.float64)).astype(np.float32)
            got = prior.blend_u([(256, 2.0), (4096, 2.0)], 1.25)
            self.assertLess(float(np.max(np.abs(got - want))), 1e-6)

    def test_parse_and_format_sref_spec(self) -> None:
        self.assertEqual(format_sref(12345, 1.0), "sref:12345")
        self.assertEqual(format_sref(12345, 1.00001), "sref:12345")
        self.assertEqual(format_sref(12345, 1.25), "sref:12345?t=1.25")

        sp = parse_sref_spec("sref:256:0.5,4096:0.25?t=1.25")
        self.assertFalse(sp.is_single)
        self.assertAlmostEqual(sp.temperature, 1.25, places=5)
        self.assertEqual(sp.seed_weights[0][0], 256)
        self.assertAlmostEqual(sp.seed_weights[0][1], 2.0 / 3.0, places=5)

    def test_negative_weight_parse_and_sample_spec(self) -> None:
        _require_gguf(self, "v5-sref")
        prior = get_sref_prior_for_engine("v5-sref")
        sp = parse_sref_spec("sref:10137:1.30,10548:-0.30?t=1.10")
        self.assertFalse(sp.is_single)
        self.assertAlmostEqual(sp.temperature, 1.10, places=5)
        self.assertAlmostEqual(sp.seed_weights[0][1], 1.30, places=5)
        self.assertAlmostEqual(sp.seed_weights[1][1], -0.30, places=5)

        u_got = prior.sample_spec("sref:10137:1.30,10548:-0.30?t=1.10")
        u_a = prior.sample_u(10137, 1.10).astype(np.float64)
        u_b = prior.sample_u(10548, 1.10).astype(np.float64)
        u_want = (1.30 * u_a + (-0.30) * u_b).astype(np.float32)
        self.assertLess(float(np.max(np.abs(u_got - u_want))), 1e-6)

        with self.assertRaises(ValueError):
            parse_sref_spec("sref:1:1.0,2:-1.0")
        with self.assertRaises(ValueError):
            parse_sref_spec("sref:1:0.5,2:-0.5")


class TestGenderBandsAndDistanceGuard(unittest.TestCase):
    def test_pick_diverse_sref_respects_bands_and_excludes(self) -> None:
        existing = ["sref:10137", "sref:10548?t=1.25"]
        exclude = ["sref:10685"]
        for eng in ("v4.1-sref", "v5-sref"):
            _require_gguf(self, eng)
            for gender in ("male", "female", "unknown"):
                res = pick_diverse_sref(
                    engine=eng,
                    gender=gender,
                    temperature=1.25,
                    existing_srefs=existing,
                    exclude_srefs=exclude,
                    candidate_pool=128,
                    rng_seed=777,
                )
                self.assertIn(res["band"], GENDER_BANDS[eng][gender])
                self.assertNotIn(res["seed"], {10137, 10548, 10685})
                self.assertTrue(res["sref"].endswith("?t=1.25"))
                self.assertGreater(res["min_distance"], 0.0)

    def test_pick_diverse_srefs_bulk_unique_and_banded(self) -> None:
        _require_gguf(self, "v5-sref")
        targets = [
            {"character_id": "m1", "gender": "male"},
            {"character_id": "m2", "gender": "male"},
            {"character_id": "f1", "gender": "female"},
            {"character_id": "f2", "gender": "female"},
            {"character_id": "u1", "gender": "unknown"},
        ]
        assigned = pick_diverse_srefs_bulk(
            engine="v5-sref",
            targets=targets,
            temperature=1.0,
            existing_srefs=["sref:10137", "sref:10000"],
            candidate_pool=128,
            rng_seed=123,
        )
        self.assertEqual(set(assigned.keys()), {"m1", "m2", "f1", "f2", "u1"})
        seeds = [v["seed"] for v in assigned.values()]
        self.assertEqual(len(set(seeds)), len(seeds))
        self.assertNotIn(10137, seeds)
        self.assertNotIn(10000, seeds)
        for t in targets:
            info = assigned[t["character_id"]]
            self.assertIn(info["band"], GENDER_BANDS["v5-sref"][t["gender"]])
            self.assertNotIn("?t=", info["sref"])

    def test_pick_diverse_contrast_sref_same_band_weights_and_temp_cap(self) -> None:
        for eng in ("v4.1-sref", "v5-sref"):
            _require_gguf(self, eng)
            for gender in ("male", "female", "unknown"):
                res = pick_diverse_contrast_sref(
                    engine=eng,
                    gender=gender,
                    temperature=1.45,
                    existing_srefs=["sref:10137"],
                    exclude_srefs=["sref:10548?t=1.10"],
                    candidate_pool=64,
                    rng_seed=42,
                )
                self.assertEqual(res["mode"], "contrast")
                self.assertNotEqual(res["seed_a"], res["seed_b"])
                self.assertEqual(predict_band(res["seed_a"]), res["band"])
                self.assertEqual(predict_band(res["seed_b"]), res["band"])
                self.assertIn(res["band"], GENDER_BANDS[eng][gender])
                self.assertIn(res["weight_a"], CONTRAST_WEIGHT_A_CHOICES)
                self.assertAlmostEqual(res["weight_a"] + res["weight_b"], 1.0, places=6)
                self.assertLessEqual(res["temperature"], CONTRAST_MAX_TEMPERATURE)
                self.assertEqual(res["temperature"], 1.10)
                self.assertTrue(res["sref"].endswith("?t=1.10"))
                self.assertGreater(res["min_distance"], 0.0)
                self.assertNotIn(res["seed_a"], {10137, 10548})
                self.assertNotIn(res["seed_b"], {10137, 10548})

        res_t1 = pick_diverse_contrast_sref(
            engine="v5-sref",
            gender="male",
            temperature=1.00,
            existing_srefs=["sref:10137"],
            candidate_pool=48,
            rng_seed=99,
        )
        self.assertEqual(res_t1["temperature"], 1.00)
        self.assertNotIn("?t=", res_t1["sref"])

    def test_blend_strings_in_existing_and_exclude_history(self) -> None:
        _require_gguf(self, "v5-sref")
        blend_hist = [
            "sref:10137:1.30,10548:-0.30?t=1.10",
            "sref:10000:1.25,11918:-0.25?t=1.05",
        ]
        c1 = pick_diverse_contrast_sref(
            engine="v5-sref",
            gender="female",
            temperature=1.25,
            existing_srefs=[blend_hist[0]],
            exclude_srefs=[blend_hist[1]],
            candidate_pool=64,
            rng_seed=11,
        )
        self.assertGreater(c1["min_distance"], 0.0)
        self.assertNotEqual(c1["sref"], blend_hist[0])
        self.assertNotEqual(c1["sref"], blend_hist[1])

        # Feed first contrast roll into subsequent contrast and standard rolls
        c2 = pick_diverse_contrast_sref(
            engine="v5-sref",
            gender="female",
            temperature=1.25,
            existing_srefs=blend_hist,
            exclude_srefs=[c1["sref"]],
            candidate_pool=64,
            rng_seed=22,
        )
        self.assertGreater(c2["min_distance"], 0.0)
        self.assertNotEqual(c2["sref"], c1["sref"])

        s_next = pick_diverse_sref(
            engine="v5-sref",
            gender="female",
            temperature=1.25,
            existing_srefs=[*blend_hist, c1["sref"]],
            exclude_srefs=[c2["sref"]],
            candidate_pool=64,
            rng_seed=33,
        )
        self.assertEqual(s_next["mode"], "standard")
        self.assertGreater(s_next["min_distance"], 0.0)
        self.assertIn(s_next["band"], GENDER_BANDS["v5-sref"]["female"])


class TestGenderInferenceAndCastPreservation(unittest.TestCase):
    def test_tricky_character_genders(self) -> None:
        cases = [
            ({"display_name": "町医者", "casting_hint": "主人公が母の薬をもらいに行く診療所の男性医師"}, "male"),
            ({"display_name": "眼鏡の優男", "casting_hint": "四天王の一人。女の子に告白される妄想を見る。"}, "male"),
            ({"display_name": "魔族の青年", "casting_hint": "背中に翼を持つ男性型の魔族。後半は女装をして女性と交流する。"}, "male"),
            ({"display_name": "筋肉男", "aliases": ["屈強な男"], "casting_hint": "ボスの手下。"}, "male"),
            ({"display_name": "扉", "casting_hint": "薬屋の裏扉と男性宅の扉の二枚が登場。"}, "unknown"),
            ({"display_name": "ネックレス", "casting_hint": "男性が店主に贈った宝石付きネックレス。"}, "unknown"),
            ({"display_name": "著者名", "casting_hint": "Author of a fantasy novel."}, "unknown"),
            ({"display_name": "クラスメイト", "casting_hint": "赤い髪を二つに結った女子生徒。"}, "female"),
            ({"display_name": "謎キャラ", "gender": "female", "casting_hint": "男性風の記述"}, "female"),
        ]
        for entry, expected in cases:
            self.assertEqual(infer_character_gender(entry), expected, msg=f"failed on {entry['display_name']}")

    def test_existing_cast_preserved_verbatim(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp)
            chars_doc = {
                "characters": [
                    {"character_id": "narrator", "display_name": "ナレーター", "role": "narrator", "casting_hint": "落ち着いた語り口"},
                    {"character_id": "heroine", "display_name": "ヒロイン", "casting_hint": "明るい少女。"},
                    {"character_id": "doctor", "display_name": "町医者", "casting_hint": "診療所の男性医師"},
                ]
            }
            orig_cast = {
                "narrator": {
                    "engine": "v4.1-sref",
                    "voice_mode": "file",
                    "library_item_id": None,
                    "library_use_mode": "auto",
                    "sref": "",
                    "ref_path": "refs/narrator.wav",
                    "voice_caption": "",
                    "style_caption": "穏やか",
                    "playback_speed": 1.0,
                    "params": {},
                },
                "heroine": {
                    "engine": "v5-sref",
                    "voice_mode": "sref",
                    "library_item_id": None,
                    "library_use_mode": "auto",
                    "sref": "sref:171827",
                    "ref_path": "",
                    "voice_caption": "",
                    "style_caption": "",
                    "playback_speed": 1.05,
                    "params": {},
                },
                "doctor": {
                    "engine": "v4.1-sref",
                    "voice_mode": "sref",
                    "library_item_id": None,
                    "library_use_mode": "auto",
                    "sref": "sref:461497?t=1.25",
                    "ref_path": "",
                    "voice_caption": "",
                    "style_caption": "",
                    "playback_speed": 1.0,
                    "params": {},
                },
            }
            (pdir / "characters.json").write_text(json.dumps(chars_doc, ensure_ascii=False), encoding="utf-8")
            (pdir / "koe_seed_cast.json").write_text(
                json.dumps({"schema_version": "1.0", "characters": orig_cast}, ensure_ascii=False),
                encoding="utf-8",
            )

            _, raw_chars = load_raw_characters(pdir)
            loaded = load_or_init_cast(pdir, raw_chars)["characters"]

            self.assertEqual(loaded["narrator"]["gender"], "unknown")
            self.assertEqual(loaded["heroine"]["gender"], "female")
            self.assertEqual(loaded["doctor"]["gender"], "male")

            for cid, orig_entry in orig_cast.items():
                self.assertIn(cid, loaded)
                for key, val in orig_entry.items():
                    self.assertEqual(loaded[cid][key], val, msg=f"Changed {cid}.{key}")

            # Verify normalize_cast_entry preserves explicit gender
            n = normalize_cast_entry({"engine": "v5-sref", "voice_mode": "sref", "sref": "sref:42?t=1.25", "gender": "male"})
            self.assertEqual(n["gender"], "male")
            self.assertEqual(n["sref"], "sref:42?t=1.25")

    def test_pick_sample_lines_includes_medium_length(self) -> None:
        items = [{"line_id": f"L{i}", "text": "あ" * 3} for i in range(25)]
        items.append({"line_id": "L_MID", "text": "これは二十文字程度のちょうど良いテストセリフです。"})
        picked = _pick_sample_lines(items, limit=20)
        self.assertEqual(len(picked), 20)
        self.assertTrue(any(x["line_id"] == "L_MID" for x in picked))


if __name__ == "__main__":
    unittest.main()
