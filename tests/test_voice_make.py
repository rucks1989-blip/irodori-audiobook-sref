from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf
import torch
from fastapi.testclient import TestClient
from safetensors.torch import load_file as load_safetensors_file

import app.batch_project as batch_project
import app.library_store as library_store
import app.main as main_mod
import app.ref_store as ref_store
import app.temp_store as temp_store
from app.config import SREF_V5_WEIGHTS_DIR
from app.sref_prior import (
    get_sref_prior_for_engine,
    inspect_sref_latent,
    parse_sref_spec,
    pick_band_sref_seed,
    predict_band,
)
from app.sref_pytorch import resolve_sref_embedding


def _has_sref_v5_weights() -> bool:
    return (
        (SREF_V5_WEIGHTS_DIR / "P2_gmm.npz").is_file()
        and (SREF_V5_WEIGHTS_DIR / "decoder_only.pt").is_file()
    )


def _sample_six_axis_blend(*, negative: bool = False, temp: float = 1.05) -> str:
    sign = -1.0 if negative else 1.0
    pairs = [
        ("12345", "1.00"),
        ("471217", f"{0.35 * sign:.2f}"),
        ("180623", f"{-0.35 * sign:.2f}"),
        ("176489", f"{0.30 * sign:.2f}"),
        ("80377", f"{-0.30 * sign:.2f}"),
        ("7051286", f"{0.30 * sign:.2f}"),
        ("755622", f"{-0.30 * sign:.2f}"),
        ("244827", f"{0.28 * sign:.2f}"),
        ("7178258", f"{-0.28 * sign:.2f}"),
        ("9139786", f"{0.28 * sign:.2f}"),
        ("5212641", f"{-0.28 * sign:.2f}"),
        ("495912", f"{0.28 * sign:.2f}"),
        ("623964", f"{-0.28 * sign:.2f}"),
    ]
    body = ",".join(f"{s}:{w}" for s, w in pairs)
    return f"sref:{body}?t={temp:.2f}"


class TestVoiceMakePairBlendAndPrior(unittest.TestCase):
    def test_six_axis_pair_blend_keeps_sum_one_and_resolves_embedding(self) -> None:
        if not _has_sref_v5_weights():
            self.skipTest("models/sref_v5 weights not present locally")

        for neg in (False, True):
            sref = _sample_six_axis_blend(negative=neg, temp=1.05)
            spec = parse_sref_spec(sref)
            self.assertEqual(len(spec.seed_weights), 13)
            self.assertAlmostEqual(sum(w for _, w in spec.seed_weights), 1.0, places=5)

            info = inspect_sref_latent(sref, engine="v5-sref")
            self.assertEqual(info["seed_count"], 13)
            self.assertIn(info["base_band"], (0, 1, 2, 3))
            self.assertIn(info["nearest_band"], (0, 1, 2, 3))
            self.assertIn(info["norm_status"], ("ok", "strong", "high"))
            self.assertGreater(info["latent_norm"], 0.0)

            tokens, meta = resolve_sref_embedding(sref, prior_mode="p2_gmm_compat")
            self.assertEqual(tuple(tokens.shape), (32, 768))
            self.assertEqual(tokens.dtype, torch.float32)
            self.assertTrue(torch.isfinite(tokens).all())
            self.assertEqual(meta["seed_count"], 13)
            self.assertEqual(meta["prior_mode"], "p2_gmm_compat")

    def test_63_seed_blend_limit_and_norm(self) -> None:
        if not _has_sref_v5_weights():
            self.skipTest("models/sref_v5 weights not present locally")
        parts = ["10137:1.00"]
        for i in range(31):
            parts.append(f"{20000 + i * 2}:0.10")
            parts.append(f"{20001 + i * 2}:-0.10")
        sref = "sref:" + ",".join(parts) + "?t=0.95"
        spec = parse_sref_spec(sref)
        self.assertEqual(len(spec.seed_weights), 63)
        self.assertAlmostEqual(sum(w for _, w in spec.seed_weights), 1.0, places=5)
        tokens, _ = resolve_sref_embedding(sref, prior_mode="p2_gmm_compat")
        self.assertEqual(tuple(tokens.shape), (32, 768))
        self.assertTrue(torch.isfinite(tokens).all())

    def test_pick_band_sref_seed_and_api_validation(self) -> None:
        try:
            get_sref_prior_for_engine("v5-sref")
        except FileNotFoundError:
            self.skipTest("v5-sref GGUF not present locally")

        client = TestClient(main_mod.app)
        for band in (0, 1, 2, 3):
            res = pick_band_sref_seed(
                engine="v5-sref",
                band=band,
                temperature=1.0,
                exclude_seeds=[12345],
                rng_seed=100 + band,
            )
            self.assertEqual(res["band"], band)
            self.assertEqual(predict_band(res["seed"], 4), band)
            self.assertNotEqual(res["seed"], 12345)

            api_r = client.post(
                "/api/sref/pick-seed",
                json={"engine": "v5-sref", "band": band, "temperature": 1.0, "exclude_seeds": [res["seed"]]},
            )
            self.assertEqual(api_r.status_code, 200)
            self.assertEqual(api_r.json()["band"], band)
            self.assertNotEqual(api_r.json()["seed"], res["seed"])

        bad_band = client.post("/api/sref/pick-seed", json={"engine": "v5-sref", "band": 9})
        self.assertEqual(bad_band.status_code, 400)

        bad_inspect = client.post("/api/sref/inspect", json={"engine": "v5-sref", "sref": "sref:1:1.0,2:-1.0"})
        self.assertEqual(bad_inspect.status_code, 400)

        ok_inspect = client.post("/api/sref/inspect", json={"engine": "v5-sref", "sref": "sref:12345?t=1.10"})
        self.assertEqual(ok_inspect.status_code, 200)
        self.assertEqual(ok_inspect.json()["base_seed"], 12345)


class TestVoiceMakeLibraryAndExport(unittest.TestCase):
    def test_library_save_sref_embed_state_and_style_clear(self) -> None:
        if not _has_sref_v5_weights():
            self.skipTest("models/sref_v5 weights not present locally")

        blend_sref = _sample_six_axis_blend(negative=False, temp=1.05)
        vms = {
            "version": 1,
            "base_seed": 12345,
            "base_temperature": 1.0,
            "temperature": 1.05,
            "sliders": {
                "gender": 100,
                "pitch": 100,
                "age": 100,
                "thickness": 100,
                "husky": 100,
                "brightness": 100,
            },
            "style_enabled": False,
            "style_sliders": {"energy": 0, "tone": 0},
            "duration_scale": 1.05,
            "voice_stable": False,
        }

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            temp_dir = td_path / "temp"
            temp_refs = temp_dir / "_refs"
            temp_exports = temp_dir / "_sref_exports"
            lib_dir = td_path / "library"
            lib_refs = lib_dir / "_refs"
            for d in (temp_dir, temp_refs, temp_exports, lib_dir, lib_refs):
                d.mkdir(parents=True, exist_ok=True)

            gen_id = "vm_gen_1"
            sf.write(str(temp_dir / f"{gen_id}.wav"), np.ones(24000, dtype=np.float32) * 0.1, 48000)
            (temp_dir / f"{gen_id}.json").write_text(
                json.dumps(
                    {
                        "engine": "v5-sref",
                        "model_id": "Irodori-TTS-1.3B-sref-v5-Q8_0.gguf",
                        "text": "こんにちは。",
                        "sref": blend_sref,
                        "style_caption": "残ってはいけないStyle",
                        "params": {"seed": 123},
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            with (
                mock.patch.object(library_store, "LIBRARY_DIR", lib_dir),
                mock.patch.object(library_store, "LIBRARY_REFS_DIR", lib_refs),
                mock.patch.object(temp_store, "TEMP_DIR", temp_dir),
                mock.patch.object(ref_store, "TEMP_REFS_DIR", temp_refs),
                mock.patch.object(ref_store, "LIBRARY_REFS_DIR", lib_refs),
                mock.patch.object(main_mod, "TEMP_SREF_EXPORTS_DIR", temp_exports),
                mock.patch.object(library_store, "wav_path_for", lambda gid: temp_dir / f"{gid}.wav"),
                mock.patch.object(
                    library_store,
                    "load_temp_meta",
                    lambda gid: json.loads((temp_dir / f"{gid}.json").read_text(encoding="utf-8")),
                ),
                mock.patch.object(batch_project, "LIBRARY_REFS_DIR", lib_refs),
                mock.patch.object(batch_project, "get_library_item", library_store.get_library_item),
            ):
                client = TestClient(main_mod.app)

                # 1) Save as sref: with clear_style_caption=True and voice_make_state
                r_sref = client.post(
                    "/api/library",
                    json={
                        "generation_id": gen_id,
                        "name": "声メイク_sref版",
                        "gender": "female",
                        "save_as_speaker_embed": False,
                        "clear_style_caption": True,
                        "voice_make_state": vms,
                    },
                )
                self.assertEqual(r_sref.status_code, 200)
                item_sref = r_sref.json()["item"]
                self.assertIsNone(item_sref["style_caption"])
                self.assertEqual(item_sref["sref"], blend_sref)
                self.assertEqual(item_sref["voice_make_state"]["base_seed"], 12345)
                self.assertEqual(item_sref["voice_make_state"]["sliders"]["gender"], 100)

                # PATCH metadata must preserve voice_make_state
                r_patch = client.patch(
                    f"/api/library/{item_sref['id']}",
                    json={"memo": "更新メモ"},
                )
                self.assertEqual(r_patch.status_code, 200)
                self.assertEqual(r_patch.json()["item"]["voice_make_state"]["sliders"]["pitch"], 100)

                # 2) Save as .speaker.safetensors embed
                r_emb = client.post(
                    "/api/library",
                    json={
                        "generation_id": gen_id,
                        "name": "声メイク_embed版",
                        "gender": "female",
                        "save_as_speaker_embed": True,
                        "embed_prior_mode": "p2_gmm_compat",
                        "clear_style_caption": True,
                        "voice_make_state": vms,
                    },
                )
                self.assertEqual(r_emb.status_code, 200)
                item_emb = r_emb.json()["item"]
                self.assertTrue(item_emb["saved_as_speaker_embed"])
                self.assertEqual(item_emb["ref_kind"], "speaker_embed")
                self.assertIsNone(item_emb["sref"])
                self.assertIsNone(item_emb["style_caption"])
                self.assertEqual(item_emb["source_sref"], blend_sref)
                self.assertEqual(item_emb["voice_make_state"]["base_seed"], 12345)

                saved_embed_path = lib_refs / item_emb["ref_saved_file"]
                self.assertTrue(saved_embed_path.is_file())
                sidecar_path = saved_embed_path.with_name(
                    f"{item_emb['ref_sha256']}.speaker.meta.json"
                )
                self.assertTrue(sidecar_path.is_file())
                st_data = load_safetensors_file(str(saved_embed_path), device="cpu")
                self.assertEqual(tuple(st_data["speaker_embedding"].shape), (32, 768))
                self.assertEqual(st_data["speaker_embedding"].dtype, torch.float32)

                # Search finds saved embed item by source_sref
                r_list = client.get("/api/library", params={"q": "471217"})
                self.assertEqual(r_list.status_code, 200)
                ids = {x["id"] for x in r_list.json()["items"]}
                self.assertIn(item_emb["id"], ids)

                # Every v5 engine resolves saved embed item directly as speaker_embed
                for eng in ("v5-small", "v5-pytorch", "v5-pdd4-gpu", "v5-pdd2-cpu", "v5-sref"):
                    req = batch_project.resolve_cast_to_request(
                        {
                            "engine": eng,
                            "voice_mode": "library",
                            "library_item_id": item_emb["id"],
                        },
                        text="テストです。",
                        project_dir=td_path,
                    )
                    self.assertEqual(req.ref_kind, "speaker_embed")
                    self.assertEqual(req.ref_sha256, item_emb["ref_sha256"])

                # 3) Export multi-axis blend via /api/pytorch/sref/export?set_as_ref=True
                r_exp = client.post(
                    "/api/pytorch/sref/export",
                    json={
                        "sref": blend_sref,
                        "prior_mode": "p2_gmm_compat",
                        "filename": "vm_export_test",
                        "set_as_ref": True,
                    },
                )
                self.assertEqual(r_exp.status_code, 200)
                exp_json = r_exp.json()
                self.assertEqual(exp_json["num_tokens"], 32)
                self.assertEqual(exp_json["speaker_dim"], 768)
                self.assertEqual(exp_json["ref"]["kind"], "speaker_embed")

                # 4) Reject conflicting flags
                r_bad = client.post(
                    "/api/library",
                    json={
                        "generation_id": gen_id,
                        "name": "NG",
                        "save_as_wav_ref": True,
                        "save_as_speaker_embed": True,
                    },
                )
                self.assertEqual(r_bad.status_code, 400)


class TestVoiceMakeFrontendDomIntegrity(unittest.TestCase):
    def test_no_duplicate_new_ids_or_missing_js_refs(self) -> None:
        root_dir = Path(__file__).resolve().parent.parent
        html = (root_dir / "frontend" / "index.html").read_text(encoding="utf-8")
        ids = re.findall(r'id="([^"]+)"', html)
        id_set = set(ids)

        # Ensure all new voice-make and copy button IDs are strictly unique
        new_ids = [i for i in ids if i.startswith("vm") or i.startswith("btnVm") or i in ("voiceMakeWorkspace", "btnStudioCopyText")]
        self.assertGreater(len(new_ids), 40)
        for nid in new_ids:
            self.assertEqual(ids.count(nid), 1, f"Duplicate ID found: {nid}")

        # Verify default Style Enable checkbox is unchecked
        m = re.search(r'<input[^>]*id="vmStyleEnable"[^>]*>', html)
        self.assertIsNotNone(m)
        self.assertNotIn("checked", m.group(0))  # type: ignore[union-attr]

        # Verify all $("...") references in all frontend JS files exist in index.html
        for js_name in ("app.js", "batch.js", "voice_make.js"):
            js = (root_dir / "frontend" / js_name).read_text(encoding="utf-8")
            refs = set(re.findall(r'\$\(\s*"([^"]+)"\s*\)', js))
            missing = sorted(r for r in refs if r not in id_set)
            self.assertEqual(missing, [], f"Missing IDs in {js_name}: {missing}")


if __name__ == "__main__":
    unittest.main()
