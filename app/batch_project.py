from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import LIBRARY_REFS_DIR
from .engines.base import EngineId, GenerateRequestData, RefKind
from .library_store import get_library_item
from .ref_store import (
    build_generation_mismatch_warning,
    expected_generation_for_engine,
    inspect_voice_gguf,
)
from .sref_preprocess import inspect_ref_wav_silences

CAST_FILENAME = "koe_seed_cast.json"
OUTPUT_DIRNAME = "koe_seed_output"
LINES_SUBDIR = "lines"
MERGED_SUBDIR = "merged"
ERRORS_FILENAME = "batch_errors.json"
WARNINGS_FILENAME = "batch_warnings.json"

VALID_ENGINES = ("v4.1-sref", "v5-sref", "v5-small")
VALID_VOICE_MODES = ("unassigned", "library", "sref", "file", "voice_caption")
VALID_LIBRARY_USE_MODES = ("auto", "sref", "wav", "voice_caption")
VALID_CAST_GENDERS = ("male", "female", "unknown")
DEFAULT_VOICE_STABLE: dict[str, bool] = {"narration": False, "dialogue": False}


def normalize_voice_stable(raw: Any) -> dict[str, bool]:
    src = raw if isinstance(raw, dict) else {}
    return {
        "narration": bool(src.get("narration", False)),
        "dialogue": bool(src.get("dialogue", False)),
    }


def _is_sref_engine(engine: str | None) -> bool:
    return engine in ("v4.1-sref", "v5-sref")


_WIN_FORBIDDEN_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_SPEAKER_EMBED_SUFFIX = ".speaker.safetensors"
_VOICE_GGUF_SUFFIX = ".voice.gguf"

_NEUTRAL_COMPOUND_RE = re.compile(
    r"(?:老若男女|男女|男声女声|女装|男装|兄弟|姉妹|父母|祖父母|母国|母校|母音|(?i:(?:author|illustrator)\s+of\s+[^.\n]+)|『[^』]*』|「[^」]*」)"
)
_OTHER_RELATION_RE = re.compile(
    r"(?:母|お母さん|ママ|父|お父さん|パパ|娘|息子|彼女|彼|妻|夫|姉|妹|兄|弟|女の子|男の子|女性|男性|女|男)(?:の|に|を|と|へ|から|宅|が)"
)

_MALE_CUE_RE = re.compile(
    r"(?:男性医師|男子生徒|男性型|中年男性|男性|優男|青年|少年|おじいさん|おじさん|おっさん|お兄さん|お父さん|老爺|紳士|旦那|ご主人様|国王|王子|王様|インキュバス|オジサン|男|兄|弟|父|夫|彼(?!女|ら)|俺)"
)
_FEMALE_CUE_RE = re.compile(
    r"(?:女性教師|女子生徒|女性型|中年女性|女性|お嬢様|お姉さん|お母さん|おばあさん|おばさん|女の子|少女|老婆|老女|魔女|小娘|ウェイトレス|メイド|シスター|サキュバス|女王|王女|奥さん|受付嬢|彼女|女|姉|妹|母|ママ|妻|娘|姫|嬢)"
)
_SELF_ROLE_MALE_RE = re.compile(
    r"(?:男性医師|男子生徒|男性型淫魔|中年男性|若い男|屈強な男|の男|の男性|優男|青年|少年|おじいさん|おじさん|おっさん|老爺|紳士|インキュバス)(?:[。、・（(]|です|だ|$)"
)
_SELF_ROLE_FEMALE_RE = re.compile(
    r"(?:女性教師|女子生徒|女性型|中年女性|の女|の女性|少女|老婆|老女|お嬢様|お姉さん|お母さん|おばあさん|おばさん|魔女|小娘|ウェイトレス|メイド|サキュバス|の妻|の母)(?:[。、・（(]|です|だ|$)"
)


def _normalize_gender_token(val: Any) -> str | None:
    s = str(val or "").strip().lower()
    if not s:
        return None
    if s in ("male", "m", "man", "boy", "男", "男性"):
        return "male"
    if s in ("female", "f", "woman", "girl", "女", "女性"):
        return "female"
    if s in ("unknown", "other", "none", "neutral", "不明", "その他"):
        return "unknown"
    return None


def _score_gender_text(text: str, *, mask_relations: bool = False) -> tuple[bool, bool]:
    if not text:
        return False, False
    cleaned = _NEUTRAL_COMPOUND_RE.sub(" ", text)
    if mask_relations:
        cleaned = _OTHER_RELATION_RE.sub(" ", cleaned)
    has_male = bool(_MALE_CUE_RE.search(cleaned))
    has_female = bool(_FEMALE_CUE_RE.search(cleaned))
    return has_male, has_female


def infer_character_gender(char_entry: dict[str, Any] | None) -> str:
    """Heuristically infer 'male' | 'female' | 'unknown' from character metadata."""
    if not isinstance(char_entry, dict):
        return "unknown"

    # 1. Explicit gender field (characters.json / voice_profile)
    explicit = _normalize_gender_token(char_entry.get("gender"))
    if explicit is None and isinstance(char_entry.get("voice_profile"), dict):
        explicit = _normalize_gender_token(char_entry["voice_profile"].get("gender"))
    if explicit is not None:
        return explicit

    # 2. Display name strong cues
    display_name = str(char_entry.get("display_name") or "").strip()
    nm_male, nm_female = _score_gender_text(display_name, mask_relations=False)
    if nm_male and not nm_female:
        return "male"
    if nm_female and not nm_male:
        return "female"

    # 3. casting_hint first sentence (most reliable self-description)
    hint = str(char_entry.get("casting_hint") or "").strip()
    first_sentence = re.split(r"[。\n]", hint, maxsplit=1)[0].strip() if hint else ""
    if first_sentence:
        cleaned_first = _NEUTRAL_COMPOUND_RE.sub(" ", first_sentence)
        sr_m = bool(_SELF_ROLE_MALE_RE.search(cleaned_first))
        sr_f = bool(_SELF_ROLE_FEMALE_RE.search(cleaned_first))
        if sr_m and not sr_f:
            return "male"
        if sr_f and not sr_m:
            return "female"

        fs_m, fs_f = _score_gender_text(first_sentence, mask_relations=True)
        if fs_m and not fs_f:
            return "male"
        if fs_f and not fs_m:
            return "female"

    # 4. Remaining casting_hint + aliases
    aliases = " ".join(str(a or "") for a in (char_entry.get("aliases") or []))
    al_m, al_f = _score_gender_text(aliases, mask_relations=True)
    if al_m and not al_f:
        return "male"
    if al_f and not al_m:
        return "female"

    if hint:
        h_m, h_f = _score_gender_text(hint, mask_relations=True)
        if h_m and not h_f:
            return "male"
        if h_f and not h_m:
            return "female"

    return "unknown"


def resolve_project_dir(raw_path: str) -> Path:
    cleaned = (raw_path or "").strip().strip('"').strip("'")
    if not cleaned:
        raise ValueError("プロジェクトフォルダパスを入力してください。")
    project_dir = Path(cleaned).expanduser().resolve()
    if not project_dir.is_dir():
        raise FileNotFoundError(f"プロジェクトフォルダが見つかりません: {project_dir}")
    chars_path = project_dir / "characters.json"
    lines_path = project_dir / "lines.json"
    if not chars_path.is_file():
        raise FileNotFoundError(f"characters.json が見つかりません: {chars_path}")
    if not lines_path.is_file():
        raise FileNotFoundError(f"lines.json が見つかりません: {lines_path}")
    return project_dir


def sanitize_line_id(line_id: str) -> str:
    raw = str(line_id or "").strip()
    if not raw or raw in (".", "..") or "/" in raw or "\\" in raw or ".." in raw:
        raise ValueError(f"不正な line_id です: {line_id!r}")
    if _WIN_FORBIDDEN_RE.search(raw):
        raise ValueError(f"ファイル名に使用できない文字が line_id に含まれています: {line_id!r}")
    return raw


def output_paths(project_dir: Path) -> tuple[Path, Path, Path, Path]:
    output_root = project_dir / OUTPUT_DIRNAME
    lines_dir = output_root / LINES_SUBDIR
    merged_dir = output_root / MERGED_SUBDIR
    errors_path = output_root / ERRORS_FILENAME
    return output_root, lines_dir, merged_dir, errors_path


def line_wav_path(lines_dir: Path, line_id: str) -> Path:
    safe_id = sanitize_line_id(line_id)
    return lines_dir / f"{safe_id}.wav"


def is_valid_wav_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 44
    except OSError:
        return False


def load_raw_characters(project_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw = json.loads((project_dir / "characters.json").read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return {}, [x for x in raw if isinstance(x, dict)]
    if isinstance(raw, dict):
        chars = raw.get("characters")
        if isinstance(chars, list):
            meta = {k: v for k, v in raw.items() if k != "characters"}
            return meta, [x for x in chars if isinstance(x, dict)]
    raise ValueError("characters.json の形式が不正です（配列または {characters: [...]} が必要です）。")


def load_raw_lines(project_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw = json.loads((project_dir / "lines.json").read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return {}, [x for x in raw if isinstance(x, dict)]
    if isinstance(raw, dict):
        lines = raw.get("lines")
        if isinstance(lines, list):
            meta = {k: v for k, v in raw.items() if k != "lines"}
            return meta, [x for x in lines if isinstance(x, dict)]
    raise ValueError("lines.json の形式が不正です（配列または {lines: [...]} が必要です）。")


def _clamp_speed(val: Any) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return 1.0
    if num != num:  # NaN
        return 1.0
    return round(max(0.5, min(2.0, num)), 2)


def default_char_cast_from_binding(char_entry: dict[str, Any]) -> dict[str, Any]:
    inferred_gender = infer_character_gender(char_entry)
    cast: dict[str, Any] = {
        "engine": "v4.1-sref",
        "voice_mode": "unassigned",
        "gender": inferred_gender,
        "library_item_id": None,
        "library_use_mode": "auto",
        "sref": "",
        "ref_path": "",
        "voice_caption": "",
        "style_caption": "",
        "playback_speed": 1.0,
        "params": {},
    }
    vb = char_entry.get("voice_binding")
    if not isinstance(vb, dict):
        return cast

    vb_engine = vb.get("engine")
    speaker_st = str(vb.get("speaker_safetensors") or "").strip()
    ref_wav = str(vb.get("reference_wav") or "").strip()
    vb_sref = str(vb.get("sref") or "").strip()
    vb_style = str(vb.get("style_caption") or vb.get("instructions") or "").strip()
    vb_voice_cap = str(vb.get("voice_caption") or "").strip()

    if vb_style:
        cast["style_caption"] = vb_style
    if "playback_speed" in vb:
        cast["playback_speed"] = _clamp_speed(vb.get("playback_speed"))

    if speaker_st:
        cast["engine"] = vb_engine if vb_engine in VALID_ENGINES else "v5-small"
        cast["voice_mode"] = "file"
        cast["ref_path"] = speaker_st
    elif ref_wav:
        if vb_engine == "v5-small":
            cast["engine"] = "v5-small"
        elif vb_engine == "v5-sref":
            cast["engine"] = "v5-sref"
        else:
            cast["engine"] = "v4.1-sref"
        cast["voice_mode"] = "file"
        cast["ref_path"] = ref_wav
    elif vb_sref:
        cast["engine"] = "v5-sref" if vb_engine == "v5-sref" else "v4.1-sref"
        cast["voice_mode"] = "sref"
        cast["sref"] = vb_sref
    elif vb_engine == "v5-small":
        cast["engine"] = "v5-small"
        if vb_voice_cap:
            cast["voice_mode"] = "voice_caption"
            cast["voice_caption"] = vb_voice_cap
    elif vb_engine in ("v4.1-sref", "v5-sref"):
        cast["engine"] = vb_engine

    return normalize_cast_entry(cast, fallback_gender=inferred_gender)


def normalize_cast_entry(
    raw: dict[str, Any] | None, *, fallback_gender: str = "unknown"
) -> dict[str, Any]:
    src = raw if isinstance(raw, dict) else {}
    engine = src.get("engine") if src.get("engine") in VALID_ENGINES else "v4.1-sref"
    voice_mode = src.get("voice_mode") if src.get("voice_mode") in VALID_VOICE_MODES else "unassigned"
    fb_gender = fallback_gender if fallback_gender in VALID_CAST_GENDERS else "unknown"
    gender = src.get("gender") if src.get("gender") in VALID_CAST_GENDERS else fb_gender
    lib_use_mode = (
        src.get("library_use_mode")
        if src.get("library_use_mode") in VALID_LIBRARY_USE_MODES
        else "auto"
    )
    lib_id_raw = src.get("library_item_id")
    library_item_id = str(lib_id_raw).strip() if lib_id_raw else None
    params = src.get("params") if isinstance(src.get("params"), dict) else {}

    # Keep exact sref string verbatim (weights & ?t=... preserved)
    sref = str(src.get("sref") or "").strip()
    ref_path = str(src.get("ref_path") or "").strip()
    voice_caption = str(src.get("voice_caption") or "").strip()
    style_caption = str(src.get("style_caption") or "").strip()

    return {
        "engine": engine,
        "voice_mode": voice_mode,
        "gender": gender,
        "library_item_id": library_item_id,
        "library_use_mode": lib_use_mode,
        "sref": sref,
        "ref_path": ref_path,
        "voice_caption": voice_caption,
        "style_caption": style_caption,
        "playback_speed": _clamp_speed(src.get("playback_speed", 1.0)),
        "params": dict(params),
    }


def is_cast_entry_assigned(entry: dict[str, Any] | None) -> bool:
    if not isinstance(entry, dict):
        return False
    engine = entry.get("engine")
    mode = entry.get("voice_mode")
    if mode == "library":
        return bool(entry.get("library_item_id"))
    if mode == "sref":
        return _is_sref_engine(engine) and bool((entry.get("sref") or "").strip())
    if mode == "file":
        ref_path = (entry.get("ref_path") or "").strip()
        if not ref_path:
            return False
        if engine == "v5-small" and ref_path.lower().endswith(_VOICE_GGUF_SUFFIX):
            return False
        return True
    if mode == "voice_caption":
        return engine == "v5-small" and bool((entry.get("voice_caption") or "").strip())
    return False


def load_or_init_cast(
    project_dir: Path, char_entries: list[dict[str, Any]]
) -> dict[str, Any]:
    cast_path = project_dir / CAST_FILENAME
    saved_chars: dict[str, Any] = {}
    saved_meta: dict[str, Any] = {}
    if cast_path.is_file():
        try:
            raw = json.loads(cast_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                saved_meta = {k: v for k, v in raw.items() if k != "characters"}
                if isinstance(raw.get("characters"), dict):
                    saved_chars = raw["characters"]
        except Exception:
            saved_chars = {}

    merged_chars: dict[str, dict[str, Any]] = {}
    for ch in char_entries:
        cid = str(ch.get("character_id") or "").strip()
        if not cid:
            continue
        inferred_gender = infer_character_gender(ch)
        if cid in saved_chars and isinstance(saved_chars[cid], dict):
            merged_chars[cid] = normalize_cast_entry(
                saved_chars[cid], fallback_gender=inferred_gender
            )
        else:
            merged_chars[cid] = default_char_cast_from_binding(ch)

    for cid, val in saved_chars.items():
        if cid not in merged_chars and isinstance(val, dict):
            merged_chars[cid] = normalize_cast_entry(val)

    return {
        "schema_version": "1.0",
        "updated_at": saved_meta.get("updated_at"),
        "voice_stable": normalize_voice_stable(saved_meta.get("voice_stable")),
        "characters": merged_chars,
    }


def save_cast(
    project_dir: Path,
    characters_map: dict[str, Any],
    *,
    voice_stable: dict[str, Any] | None = None,
) -> dict[str, Any]:
    normalized_chars: dict[str, dict[str, Any]] = {}
    for cid, raw_entry in (characters_map or {}).items():
        clean_id = str(cid or "").strip()
        if not clean_id:
            continue
        normalized_chars[clean_id] = normalize_cast_entry(
            raw_entry if isinstance(raw_entry, dict) else {}
        )

    cast_path = project_dir / CAST_FILENAME
    if voice_stable is None:
        existing_vs: Any = None
        if cast_path.is_file():
            try:
                raw_existing = json.loads(cast_path.read_text(encoding="utf-8"))
                if isinstance(raw_existing, dict):
                    existing_vs = raw_existing.get("voice_stable")
            except Exception:
                existing_vs = None
        normalized_vs = normalize_voice_stable(existing_vs)
    else:
        normalized_vs = normalize_voice_stable(voice_stable)

    payload = {
        "schema_version": "1.0",
        "updated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "voice_stable": normalized_vs,
        "characters": normalized_chars,
    }
    tmp_path = cast_path.with_name(f".{CAST_FILENAME}.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(cast_path)
    return payload


def load_batch_errors(project_dir: Path) -> list[dict[str, Any]]:
    _, _, _, errors_path = output_paths(project_dir)
    if not errors_path.is_file():
        return []
    try:
        raw = json.loads(errors_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [x for x in raw if isinstance(x, dict)]
        if isinstance(raw, dict) and isinstance(raw.get("errors"), list):
            return [x for x in raw["errors"] if isinstance(x, dict)]
    except Exception:
        pass
    return []


def save_batch_errors(project_dir: Path, errors: list[dict[str, Any]]) -> None:
    output_root, _, _, errors_path = output_paths(project_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "error_count": len(errors),
        "errors": errors,
    }
    tmp_path = errors_path.with_name(f".{ERRORS_FILENAME}.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(errors_path)


def warnings_path(project_dir: Path) -> Path:
    output_root, _, _, _ = output_paths(project_dir)
    return output_root / WARNINGS_FILENAME


def load_batch_warnings(project_dir: Path) -> list[dict[str, Any]]:
    wpath = warnings_path(project_dir)
    if not wpath.is_file():
        return []
    try:
        raw = json.loads(wpath.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [x for x in raw if isinstance(x, dict)]
        if isinstance(raw, dict) and isinstance(raw.get("warnings"), list):
            return [x for x in raw["warnings"] if isinstance(x, dict)]
    except Exception:
        pass
    return []


def save_batch_warnings(project_dir: Path, warnings: list[dict[str, Any]]) -> None:
    output_root, _, _, _ = output_paths(project_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    wpath = warnings_path(project_dir)
    payload = {
        "updated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "warning_count": len(warnings),
        "warnings": warnings,
    }
    tmp_path = wpath.with_name(f".{WARNINGS_FILENAME}.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(wpath)


def _pick_sample_lines(items: list[dict[str, Any]], limit: int = 20) -> list[dict[str, Any]]:
    if len(items) <= limit:
        return items
    picked: list[dict[str, Any]] = []
    seen_idx: set[int] = set()
    for i in range(min(3, len(items))):
        picked.append(items[i])
        seen_idx.add(i)
    remaining_slots = limit - len(picked)
    if remaining_slots > 0:
        step = max(1, (len(items) - 3) // remaining_slots)
        for i in range(3, len(items), step):
            if i not in seen_idx:
                picked.append(items[i])
                seen_idx.add(i)
            if len(picked) >= limit:
                break
    # Ensure at least one medium-length line (15..45 chars) is present for audition convenience
    has_medium = any(15 <= len(str(x.get("text") or "").strip()) <= 45 for x in picked)
    if not has_medium:
        for i, item in enumerate(items):
            if 15 <= len(str(item.get("text") or "").strip()) <= 45 and i not in seen_idx:
                if len(picked) >= limit:
                    picked[-1] = item
                else:
                    picked.append(item)
                break
    return picked[:limit]


def load_project_summary(project_dir: Path) -> dict[str, Any]:
    chars_meta, raw_chars = load_raw_characters(project_dir)
    lines_meta, raw_lines = load_raw_lines(project_dir)
    output_root, lines_dir, merged_dir, _ = output_paths(project_dir)

    char_by_id: dict[str, dict[str, Any]] = {}
    ordered_raw_chars: list[dict[str, Any]] = []
    for entry in raw_chars:
        cid = str(entry.get("character_id") or "").strip()
        if not cid or cid in char_by_id:
            continue
        char_by_id[cid] = entry
        ordered_raw_chars.append(entry)

    per_speaker_total: dict[str, int] = {}
    per_speaker_dialogue: dict[str, int] = {}
    per_speaker_narration: dict[str, int] = {}
    per_speaker_generated: dict[str, int] = {}
    per_speaker_samples: dict[str, list[dict[str, Any]]] = {}
    fallback_names: dict[str, str] = {}

    total_generated = 0
    chapters: list[dict[str, Any]] = []
    has_source_files = False

    for idx, line in enumerate(raw_lines, start=1):
        raw_lid = str(line.get("line_id") or "").strip()
        speaker_id = str(line.get("speaker_id") or "").strip() or "narrator"
        speaker_name = str(line.get("speaker_name") or "").strip()
        line_type = str(line.get("type") or "").strip()
        text = str(line.get("text") or "")
        source_file = line.get("source_file")

        if speaker_id not in fallback_names and speaker_name:
            fallback_names[speaker_id] = speaker_name

        per_speaker_total[speaker_id] = per_speaker_total.get(speaker_id, 0) + 1
        if line_type == "narration":
            per_speaker_narration[speaker_id] = per_speaker_narration.get(speaker_id, 0) + 1
        else:
            per_speaker_dialogue[speaker_id] = per_speaker_dialogue.get(speaker_id, 0) + 1

        is_gen = False
        if raw_lid:
            try:
                wav_p = line_wav_path(lines_dir, raw_lid)
                is_gen = is_valid_wav_file(wav_p)
            except ValueError:
                is_gen = False
        if is_gen:
            total_generated += 1
            per_speaker_generated[speaker_id] = per_speaker_generated.get(speaker_id, 0) + 1

        if text.strip():
            per_speaker_samples.setdefault(speaker_id, []).append(
                {
                    "line_index": idx,
                    "line_id": raw_lid,
                    "type": line_type or "dialogue",
                    "text": text,
                }
            )

        if source_file:
            has_source_files = True
        sf_key = str(source_file or "")
        if not chapters or chapters[-1]["source_file"] != sf_key:
            chapters.append(
                {
                    "index": len(chapters) + 1,
                    "source_file": sf_key,
                    "start_line": idx,
                    "end_line": idx,
                    "line_count": 1,
                    "generated_count": 1 if is_gen else 0,
                }
            )
        else:
            chapters[-1]["end_line"] = idx
            chapters[-1]["line_count"] += 1
            if is_gen:
                chapters[-1]["generated_count"] += 1

    # Add fallback entries for any speaker_id appearing in lines.json but absent in characters.json
    for sid, cnt in per_speaker_total.items():
        if sid not in char_by_id:
            synth = {
                "character_id": sid,
                "display_name": fallback_names.get(sid) or sid,
                "aliases": [],
                "status": "inferred_from_lines",
                "role": "narrator" if sid == "narrator" else "character",
                "casting_hint": "lines.json の speaker_id から自動補完",
                "voice_binding": {},
                "line_count": cnt,
                "dialogue_line_count": per_speaker_dialogue.get(sid, 0),
            }
            char_by_id[sid] = synth
            ordered_raw_chars.append(synth)

    cast_doc = load_or_init_cast(project_dir, ordered_raw_chars)
    cast_chars = cast_doc["characters"]

    enriched_chars: list[dict[str, Any]] = []
    assigned_char_count = 0
    assigned_line_count = 0

    for entry in ordered_raw_chars:
        cid = str(entry.get("character_id") or "").strip()
        if not cid:
            continue
        actual_total = per_speaker_total.get(cid, int(entry.get("line_count") or 0))
        actual_dialogue = per_speaker_dialogue.get(
            cid, int(entry.get("dialogue_line_count") or 0)
        )
        narration_count = per_speaker_narration.get(cid, 0)
        gen_count = per_speaker_generated.get(cid, 0)
        cast_entry = cast_chars.get(cid) or default_char_cast_from_binding(entry)
        assigned = is_cast_entry_assigned(cast_entry)
        if assigned:
            assigned_char_count += 1
            assigned_line_count += per_speaker_total.get(cid, 0)
        ref_warn = inspect_cast_ref_wav_warning(cast_entry, project_dir)

        enriched_chars.append(
            {
                "character_id": cid,
                "display_name": entry.get("display_name") or cid,
                "aliases": entry.get("aliases") or [],
                "status": entry.get("status") or "",
                "role": entry.get("role") or "character",
                "casting_hint": entry.get("casting_hint") or "",
                "line_count": int(entry.get("line_count") if entry.get("line_count") is not None else actual_total),
                "dialogue_line_count": int(
                    entry.get("dialogue_line_count")
                    if entry.get("dialogue_line_count") is not None
                    else actual_dialogue
                ),
                "actual_line_count": per_speaker_total.get(cid, 0),
                "narration_line_count": narration_count,
                "generated_line_count": gen_count,
                "assigned": assigned,
                "cast": cast_entry,
                "ref_wav_warning": ref_warn.get("warning") if ref_warn else None,
                "ref_wav_max_silence_sec": ref_warn.get("max_internal_silence_sec") if ref_warn else None,
                "sample_lines": _pick_sample_lines(per_speaker_samples.get(cid, []), limit=20),
            }
        )

    def _sort_key(ch: dict[str, Any]) -> tuple[int, int, int, int, str]:
        cid = ch["character_id"]
        role = str(ch.get("role") or "").lower()
        nar_cnt = int(ch.get("narration_line_count") or 0)
        total_cnt = max(int(ch.get("line_count") or 0), int(ch.get("actual_line_count") or 0))
        dlg_cnt = int(ch.get("dialogue_line_count") or 0)
        if cid == "narrator" or role == "narrator":
            tier = 0
        elif nar_cnt > 0:
            tier = 1
        else:
            tier = 2
        return (tier, -nar_cnt, -total_cnt, -dlg_cnt, cid)

    enriched_chars.sort(key=_sort_key)

    errors = load_batch_errors(project_dir)
    warnings = load_batch_warnings(project_dir)
    total_lines = len(raw_lines)
    progress_pct = round((total_generated / total_lines) * 100.0, 1) if total_lines > 0 else 0.0

    # List existing merged files
    merged_files: list[dict[str, Any]] = []
    if merged_dir.is_dir():
        for f in sorted(merged_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in (".wav", ".m4a"):
                merged_files.append(
                    {
                        "filename": f.name,
                        "path": str(f),
                        "format": f.suffix.lower().lstrip("."),
                        "size_bytes": f.stat().st_size,
                    }
                )

    return {
        "project_dir": str(project_dir),
        "project_id": chars_meta.get("project_id") or lines_meta.get("project_id") or project_dir.name,
        "cast_file": str(project_dir / CAST_FILENAME),
        "cast_exists": (project_dir / CAST_FILENAME).is_file(),
        "voice_stable": cast_doc["voice_stable"],
        "output_dir": str(output_root),
        "stats": {
            "total_lines": total_lines,
            "total_characters": len(enriched_chars),
            "assigned_characters": assigned_char_count,
            "assigned_lines": assigned_line_count,
            "generated_lines": total_generated,
            "progress_pct": progress_pct,
            "error_count": len(errors),
            "warning_count": len(warnings),
            "has_source_files": has_source_files,
            "source_file_count": len(chapters) if has_source_files else 0,
        },
        "chapters": chapters if has_source_files else [],
        "characters": enriched_chars,
        "errors": errors,
        "warnings": warnings,
        "merged_files": merged_files,
    }


def _file_sha256(path: Path, cache: dict[tuple[str, int, int], str] | None = None) -> str:
    st = path.stat()
    key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    if cache is not None and key in cache:
        return cache[key]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if cache is not None:
        cache[key] = digest
    return digest


def _resolve_ref_path(raw_path: str, project_dir: Path) -> Path:
    cleaned = (raw_path or "").strip().strip('"').strip("'")
    if not cleaned:
        raise ValueError("参照ファイルパスが未指定です。")
    p = Path(cleaned).expanduser()
    if not p.is_absolute():
        p = (project_dir / p).resolve()
    else:
        p = p.resolve()
    if not p.is_file():
        raise FileNotFoundError(f"参照ファイルが見つかりません: {p}")
    return p


def _resolve_library_persisted_ref(item: dict[str, Any]) -> Path | None:
    ref_saved_file = item.get("ref_saved_file")
    if ref_saved_file:
        candidate = LIBRARY_REFS_DIR / Path(str(ref_saved_file)).name
        if candidate.is_file():
            return candidate
    if item.get("ref_saved_path"):
        try:
            candidate = Path(str(item["ref_saved_path"])).resolve()
            candidate.relative_to(LIBRARY_REFS_DIR.resolve())
            if candidate.is_file():
                return candidate
        except Exception:
            pass
    return None


def inspect_cast_ref_wav_warning(
    cast_entry: dict[str, Any] | None, project_dir: Path
) -> dict[str, Any] | None:
    if not isinstance(cast_entry, dict):
        return None
    norm = normalize_cast_entry(cast_entry)
    engine = norm["engine"]
    mode = norm["voice_mode"]
    wav_path: Path | None = None
    try:
        if mode == "file":
            raw_p = (norm.get("ref_path") or "").strip()
            lower_p = raw_p.lower()
            if lower_p.endswith(".wav"):
                wav_path = _resolve_ref_path(raw_p, project_dir)
            elif lower_p.endswith(_SPEAKER_EMBED_SUFFIX):
                fpath = _resolve_ref_path(raw_p, project_dir)
                warn = build_generation_mismatch_warning(
                    engine,
                    ref_kind="speaker_embed",
                    path=fpath,
                    filename=fpath.name,
                )
                if warn:
                    return {"max_internal_silence_sec": None, "warning": warn}
                return None
            elif lower_p.endswith(_VOICE_GGUF_SUFFIX):
                fpath = _resolve_ref_path(raw_p, project_dir)
                info = inspect_voice_gguf(fpath)
                warn = build_generation_mismatch_warning(
                    engine,
                    ref_kind="voice_gguf",
                    path=fpath,
                    filename=fpath.name,
                    voice_model=info.get("voice_model"),
                )
                if warn:
                    return {"max_internal_silence_sec": None, "warning": warn}
                return None
        elif mode == "library" and norm.get("library_item_id"):
            item = get_library_item(str(norm["library_item_id"]))
            use_mode = norm.get("library_use_mode") or "auto"
            item_sref = str(item.get("sref") or "").strip()
            uses_sref = _is_sref_engine(engine) and (
                use_mode == "sref"
                or (
                    use_mode == "auto"
                    and item_sref
                    and not item.get("ref_kind")
                    and item.get("engine") == engine
                )
            )
            if not uses_sref:
                if use_mode == "auto" and item.get("ref_kind") == "speaker_embed":
                    persisted = _resolve_library_persisted_ref(item)
                    if persisted is not None and (
                        expected_generation_for_engine(item.get("engine"))
                        == expected_generation_for_engine(engine)
                    ):
                        return None
                if (
                    use_mode == "auto"
                    and item.get("ref_kind") == "voice_gguf"
                    and _is_sref_engine(engine)
                    and item.get("engine") == engine
                ):
                    if _resolve_library_persisted_ref(item) is not None:
                        return None
                cand = Path(str(item.get("wav_path") or ""))
                if cand.is_file():
                    wav_path = cand
        if wav_path is None:
            return None
        info = inspect_ref_wav_silences(wav_path)
        if info.get("has_long_internal_silence"):
            return {
                "max_internal_silence_sec": info.get("max_internal_silence_sec"),
                "warning": info.get("warning"),
            }
    except Exception:
        return None
    return None


def resolve_cast_to_request(
    cast_entry: dict[str, Any],
    *,
    text: str,
    project_dir: Path,
    output_path: str | None = None,
    line_type: str | None = None,
    sha256_cache: dict[tuple[str, int, int], str] | None = None,
) -> GenerateRequestData:
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("生成テキストが空です。")

    norm = normalize_cast_entry(cast_entry)
    engine: EngineId = norm["engine"]
    mode = norm["voice_mode"]
    style_caption = norm["style_caption"] or None
    params = dict(norm.get("params") or {})

    if mode == "unassigned":
        raise ValueError("声設定が未割当です。")

    if mode == "library":
        lib_id = norm.get("library_item_id")
        if not lib_id:
            raise ValueError("声ライブラリ項目が選択されていません。")
        item = get_library_item(lib_id)
        use_mode = norm.get("library_use_mode") or "auto"
        item_sref = str(item.get("sref") or "").strip()
        item_vc = str(item.get("voice_caption") or "").strip()
        item_wav = Path(str(item.get("wav_path") or ""))

        if _is_sref_engine(engine):
            use_sref = False
            if use_mode == "sref":
                if not item_sref:
                    raise ValueError("選択したライブラリ項目には sref 情報がありません。")
                use_sref = True
            elif use_mode == "auto":
                # Same-engine sref items inherit the seed verbatim; cross-engine falls back to WAV
                if item_sref and not item.get("ref_kind") and item.get("engine") == engine:
                    use_sref = True

            if use_sref:
                # Preserve exact blend / ?t=... string verbatim
                return GenerateRequestData(
                    engine=engine,
                    text=clean_text,
                    style_caption=style_caption,
                    sref=item_sref,
                    output_path=output_path,
                    line_type=line_type,
                    params=params,
                )

            if use_mode == "auto" and item.get("ref_kind") == "speaker_embed":
                persisted = _resolve_library_persisted_ref(item)
                if persisted is not None and (
                    expected_generation_for_engine(item.get("engine"))
                    == expected_generation_for_engine(engine)
                ):
                    digest = _file_sha256(persisted, sha256_cache)
                    return GenerateRequestData(
                        engine=engine,
                        text=clean_text,
                        style_caption=style_caption,
                        ref_path=str(persisted),
                        ref_kind="speaker_embed",
                        ref_filename=str(item.get("ref_filename") or persisted.name),
                        ref_source="library",
                        ref_library_id=lib_id,
                        ref_sha256=digest,
                        output_path=output_path,
                        line_type=line_type,
                        params=params,
                    )

            if (
                use_mode == "auto"
                and item.get("ref_kind") == "voice_gguf"
                and item.get("engine") == engine
            ):
                persisted = _resolve_library_persisted_ref(item)
                if persisted is not None:
                    digest = _file_sha256(persisted, sha256_cache)
                    return GenerateRequestData(
                        engine=engine,
                        text=clean_text,
                        style_caption=style_caption,
                        ref_path=str(persisted),
                        ref_kind="voice_gguf",
                        ref_filename=str(item.get("ref_filename") or persisted.name),
                        ref_source="library",
                        ref_library_id=lib_id,
                        ref_sha256=digest,
                        output_path=output_path,
                        line_type=line_type,
                        params=params,
                    )

            if not item_wav.is_file():
                raise FileNotFoundError(f"ライブラリWAVが見つかりません: {item_wav}")
            digest = _file_sha256(item_wav, sha256_cache)
            return GenerateRequestData(
                engine=engine,
                text=clean_text,
                style_caption=style_caption,
                ref_path=str(item_wav),
                ref_kind="wav",
                ref_filename=item_wav.name,
                ref_source="library",
                ref_library_id=lib_id,
                ref_sha256=digest,
                output_path=output_path,
                line_type=line_type,
                params=params,
            )

        # engine == "v5-small"
        if use_mode == "auto" and item.get("ref_kind") == "speaker_embed":
            persisted = _resolve_library_persisted_ref(item)
            if persisted is not None and (
                expected_generation_for_engine(item.get("engine")) == "v5"
            ):
                digest = _file_sha256(persisted, sha256_cache)
                return GenerateRequestData(
                    engine="v5-small",
                    text=clean_text,
                    style_caption=style_caption,
                    ref_path=str(persisted),
                    ref_kind="speaker_embed",
                    ref_filename=str(item.get("ref_filename") or persisted.name),
                    ref_source="library",
                    ref_library_id=lib_id,
                    ref_sha256=digest,
                    output_path=output_path,
                    line_type=line_type,
                    params=params,
                )

        if use_mode == "voice_caption" and item_vc:
            return GenerateRequestData(
                engine="v5-small",
                text=clean_text,
                voice_caption=item_vc,
                style_caption=style_caption,
                output_path=output_path,
                line_type=line_type,
                params=params,
            )
        if not item_wav.is_file():
            raise FileNotFoundError(f"ライブラリWAVが見つかりません: {item_wav}")
        digest = _file_sha256(item_wav, sha256_cache)
        return GenerateRequestData(
            engine="v5-small",
            text=clean_text,
            style_caption=style_caption,
            ref_path=str(item_wav),
            ref_kind="wav",
            ref_filename=item_wav.name,
            ref_source="library",
            ref_library_id=lib_id,
            ref_sha256=digest,
            output_path=output_path,
            line_type=line_type,
            params=params,
        )

    if mode == "sref":
        if not _is_sref_engine(engine):
            raise ValueError("sref 指定は v4.1-sref / v5-sref エンジン専用です。")
        sref = norm["sref"]
        if not sref:
            raise ValueError("sref シードまたはブレンドを指定してください。")
        if not sref.lower().startswith("sref:"):
            sref = f"sref:{sref}"
        return GenerateRequestData(
            engine=engine,
            text=clean_text,
            style_caption=style_caption,
            sref=sref,
            output_path=output_path,
            line_type=line_type,
            params=params,
        )

    if mode == "file":
        fpath = _resolve_ref_path(norm["ref_path"], project_dir)
        lower = fpath.name.lower()
        ref_kind: RefKind
        if lower.endswith(_SPEAKER_EMBED_SUFFIX):
            ref_kind = "speaker_embed"
        elif lower.endswith(_VOICE_GGUF_SUFFIX):
            if engine == "v5-small":
                raise ValueError(
                    ".voice.gguf は v5-Sref / v4.1-Sref 専用です。エンジンを切り替えるか .speaker.safetensors を指定してください。"
                )
            ref_kind = "voice_gguf"
        elif lower.endswith(".wav"):
            ref_kind = "wav"
        else:
            raise ValueError(
                "対応している参照ファイル形式は .wav / .speaker.safetensors / .voice.gguf のみです。"
            )
        digest = _file_sha256(fpath, sha256_cache)
        return GenerateRequestData(
            engine=engine,
            text=clean_text,
            style_caption=style_caption,
            ref_path=str(fpath),
            ref_kind=ref_kind,
            ref_filename=fpath.name,
            ref_source="upload",
            ref_sha256=digest,
            output_path=output_path,
            line_type=line_type,
            params=params,
        )

    if mode == "voice_caption":
        if engine != "v5-small":
            raise ValueError("Voice Caption 指定は v5-Small エンジン専用です。")
        vc = norm["voice_caption"]
        if not vc:
            raise ValueError("Voice Caption を入力してください。")
        return GenerateRequestData(
            engine="v5-small",
            text=clean_text,
            voice_caption=vc,
            style_caption=style_caption,
            output_path=output_path,
            line_type=line_type,
            params=params,
        )

    raise ValueError(f"未知の voice_mode です: {mode}")
