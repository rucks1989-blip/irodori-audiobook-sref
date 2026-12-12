from __future__ import annotations

import difflib
import os
import re
import unicodedata
from pathlib import Path
from typing import Any

from .batch_project import (
    CAST_FILENAME,
    inspect_cast_ref_wav_warning,
    is_cast_entry_assigned,
    load_or_init_cast,
    load_raw_characters,
    load_raw_lines,
    normalize_cast_entry,
    save_cast,
)
from .library_store import get_library_item

_GENERIC_NARRATOR_TOKENS = frozenset(
    {"地の文", "ナレーター", "ナレーション", "narrator", "narration"}
)

_FIRST_PERSON_PRONOUNS = frozenset(
    {
        "俺",
        "私",
        "僕",
        "あたし",
        "わたくし",
        "ぼく",
        "わたし",
        "おれ",
        "自分",
        "あなた",
        "きみ",
        "お前",
        "彼",
        "彼女",
    }
)

_PROTECTED_HONORIFIC_WORDS = frozenset(
    {
        "お母さん",
        "お父さん",
        "お兄さん",
        "お姉さん",
        "おじさん",
        "おばさん",
        "おじいさん",
        "おばあさん",
        "奥さん",
        "お嬢さん",
        "お嬢様",
        "お坊ちゃん",
        "坊ちゃん",
        "お嬢ちゃん",
        "お姫様",
        "王様",
        "神様",
        "ご主人様",
        "旦那様",
        "赤ちゃん",
        "兄さん",
        "姉さん",
        "父さん",
        "母さん",
        "爺さん",
        "婆さん",
        "先生",
        "先輩",
        "師匠",
        "博士",
        "教授",
        "閣下",
        "陛下",
        "殿下",
        "ご婦人",
    }
)

_HONORIFIC_SUFFIXES: tuple[str, ...] = (
    "ちゃん",
    "さん",
    "くん",
    "クン",
    "さま",
    "せんせい",
    "せんぱい",
    "どの",
    "様",
    "先生",
    "先輩",
    "師匠",
    "博士",
    "教授",
    "閣下",
    "陛下",
    "殿下",
    "殿",
    "氏",
    "嬢",
    "卿",
)

# Separators to remove; intentionally excludes katakana prolonged sound mark (U+30FC).
_SEP_RE = re.compile(r"[\s・･·=_/\\\-‐‑–—―]+")
_PAREN_RE = re.compile(r"[\(【\[][^\)】\]]*[\)】\]]")
_PERSPECTIVE_NARRATOR_RE = re.compile(
    r"^(地の文|ナレーター|ナレーション|narrator|narration)\s*[\(【\[]([^\)】\]]+)[\)】\]]$"
)

_VOICE_MODE_LABELS = {
    "sref": "Sref 直接指定",
    "file": "ファイル参照",
    "library": "声ライブラリ",
    "voice_caption": "Voice Caption",
    "unassigned": "未割当",
}


def _path_key(p: str | Path) -> str:
    return os.path.normcase(str(Path(p).expanduser().resolve()))


def _strip_separators_and_honorifics(text: str) -> str:
    cur = _SEP_RE.sub("", text)
    for _ in range(2):
        if not cur or cur in _PROTECTED_HONORIFIC_WORDS:
            break
        stripped = False
        for suf in _HONORIFIC_SUFFIXES:
            if cur.endswith(suf):
                stem = cur[: -len(suf)]
                if len(stem) >= 2 or (len(stem) == 1 and "\u4e00" <= stem <= "\u9fff"):
                    cur = stem
                    stripped = True
                    break
        if not stripped:
            break
    return cur


def extract_perspective_narrator_subject(raw: str) -> str | None:
    s = unicodedata.normalize("NFKC", str(raw or "")).strip().lower()
    if not s:
        return None
    m = _PERSPECTIVE_NARRATOR_RE.match(s)
    if not m:
        return None
    subj = _strip_separators_and_honorifics(m.group(2))
    return subj or None


def normalize_character_name(raw: str) -> str:
    s = unicodedata.normalize("NFKC", str(raw or "")).strip().lower()
    if not s:
        return ""
    subj = extract_perspective_narrator_subject(s)
    if subj is not None:
        return f"地の文({subj})"

    without_parens = _PAREN_RE.sub("", s)
    candidate = _SEP_RE.sub("", without_parens)
    if candidate and candidate not in _GENERIC_NARRATOR_TOKENS:
        base = without_parens
    else:
        base = re.sub(r"[\(\)（）【】\[\]]", "", s)
    return _strip_separators_and_honorifics(base)


def _clean_aliases(char_entry: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for raw_alias in char_entry.get("aliases") or []:
        raw_s = str(raw_alias or "").strip()
        if not raw_s or raw_s in _FIRST_PERSON_PRONOUNS:
            continue
        norm = normalize_character_name(raw_s)
        if not norm or norm in _FIRST_PERSON_PRONOUNS:
            continue
        out.add(norm)
    return out


def _make_match(
    *,
    match_type: str,
    tier: int,
    score: float,
    match_label: str,
    match_reason: str,
) -> dict[str, Any]:
    return {
        "match_type": match_type,
        "tier": tier,
        "score": round(float(score), 3),
        "match_label": match_label,
        "match_reason": match_reason,
    }


def score_character_pair(
    target_char: dict[str, Any],
    source_char: dict[str, Any],
    *,
    fuzzy_threshold: float = 0.65,
) -> dict[str, Any] | None:
    t_disp = str(target_char.get("display_name") or "").strip()
    s_disp = str(source_char.get("display_name") or "").strip()
    t_norm = normalize_character_name(t_disp)
    s_norm = normalize_character_name(s_disp)
    t_subj = extract_perspective_narrator_subject(t_disp)
    s_subj = extract_perspective_narrator_subject(s_disp)

    # 1. Exact display_name match
    if t_disp and s_disp and t_disp == s_disp:
        return _make_match(
            match_type="exact",
            tier=5,
            score=1.0,
            match_label="完全一致",
            match_reason="表示名が完全一致",
        )

    # 2. Normalized match (or both main narrator)
    if t_norm and s_norm and t_norm == s_norm:
        return _make_match(
            match_type="normalized",
            tier=4,
            score=0.95,
            match_label="正規化一致",
            match_reason="表記揺れ正規化で一致",
        )
    if (
        str(target_char.get("character_id") or "").strip() == "narrator"
        and str(source_char.get("character_id") or "").strip() == "narrator"
        and t_subj is None
        and s_subj is None
    ):
        return _make_match(
            match_type="normalized",
            tier=4,
            score=0.95,
            match_label="正規化一致",
            match_reason="ナレーター一致",
        )

    # Perspective narrator guard: do not cross-match "地の文（A）" with non-perspective chars
    if (t_subj is not None) != (s_subj is not None):
        return None
    if t_subj is not None and s_subj is not None:
        min_len = min(len(t_subj), len(s_subj))
        max_len = max(len(t_subj), len(s_subj))
        if min_len >= 2 and (t_subj in s_subj or s_subj in t_subj):
            sc = round(0.76 + 0.12 * (min_len / max_len), 3)
            shorter = t_subj if len(t_subj) <= len(s_subj) else s_subj
            return _make_match(
                match_type="partial",
                tier=2,
                score=sc,
                match_label="部分一致",
                match_reason=f"視点主体の部分一致（{shorter}）",
            )
        if min_len >= 2 and max_len >= 3:
            ratio = difflib.SequenceMatcher(None, t_subj, s_subj).ratio()
            if ratio >= fuzzy_threshold:
                return _make_match(
                    match_type="fuzzy",
                    tier=1,
                    score=round(ratio, 3),
                    match_label="類似",
                    match_reason=f"視点主体の類似度 {int(round(ratio * 100))}%",
                )
        return None

    t_aliases = _clean_aliases(target_char)
    s_aliases = _clean_aliases(source_char)

    # 3. Alias match
    if t_norm and t_norm not in _GENERIC_NARRATOR_TOKENS and t_norm in s_aliases:
        return _make_match(
            match_type="alias",
            tier=3,
            score=0.90,
            match_label="別名一致",
            match_reason=f"既存キャラの別名と一致（{t_disp}）",
        )
    if s_norm and s_norm not in _GENERIC_NARRATOR_TOKENS and s_norm in t_aliases:
        return _make_match(
            match_type="alias",
            tier=3,
            score=0.90,
            match_label="別名一致",
            match_reason=f"新キャラの別名と一致（{s_disp}）",
        )

    both_narrator = (
        str(target_char.get("role") or "").lower() == "narrator"
        and str(source_char.get("role") or "").lower() == "narrator"
    )
    shared_aliases = [
        a
        for a in (t_aliases & s_aliases)
        if len(a) >= 2 and (both_narrator or a not in _GENERIC_NARRATOR_TOKENS)
    ]
    if shared_aliases:
        best_shared = max(shared_aliases, key=len)
        return _make_match(
            match_type="alias",
            tier=3,
            score=0.84,
            match_label="別名一致",
            match_reason=f"共通の別名で一致（{best_shared}）",
        )

    # 4. Partial substring match
    if t_norm and s_norm:
        min_len = min(len(t_norm), len(s_norm))
        max_len = max(len(t_norm), len(s_norm))
        shorter = t_norm if len(t_norm) <= len(s_norm) else s_norm
        longer = s_norm if len(t_norm) <= len(s_norm) else t_norm
        if min_len >= 2 and shorter not in _GENERIC_NARRATOR_TOKENS and shorter in longer:
            sc = round(0.76 + 0.12 * (min_len / max_len), 3)
            return _make_match(
                match_type="partial",
                tier=2,
                score=sc,
                match_label="部分一致",
                match_reason=f"部分一致（{shorter}）",
            )

    best_alias_partial: tuple[float, str] | None = None
    pairs_to_check: list[tuple[str, str]] = []
    if t_norm:
        pairs_to_check.extend((t_norm, sa) for sa in s_aliases)
    if s_norm:
        pairs_to_check.extend((s_norm, ta) for ta in t_aliases)
    for a, b in pairs_to_check:
        min_len = min(len(a), len(b))
        max_len = max(len(a), len(b))
        shorter = a if len(a) <= len(b) else b
        longer = b if len(a) <= len(b) else a
        if min_len >= 2 and shorter not in _GENERIC_NARRATOR_TOKENS and shorter in longer:
            sc = round(0.72 + 0.10 * (min_len / max_len), 3)
            if best_alias_partial is None or sc > best_alias_partial[0]:
                best_alias_partial = (sc, shorter)
    if best_alias_partial is not None:
        return _make_match(
            match_type="partial",
            tier=2,
            score=best_alias_partial[0],
            match_label="部分一致",
            match_reason=f"別名を含む部分一致（{best_alias_partial[1]}）",
        )

    # 5. Fuzzy similarity match
    if (
        t_norm
        and s_norm
        and t_norm not in _GENERIC_NARRATOR_TOKENS
        and s_norm not in _GENERIC_NARRATOR_TOKENS
    ):
        min_len = min(len(t_norm), len(s_norm))
        max_len = max(len(t_norm), len(s_norm))
        if min_len >= 2 and max_len >= 3:
            ratio = difflib.SequenceMatcher(None, t_norm, s_norm).ratio()
            if ratio >= fuzzy_threshold:
                return _make_match(
                    match_type="fuzzy",
                    tier=1,
                    score=round(ratio, 3),
                    match_label="類似",
                    match_reason=f"文字列類似度 {int(round(ratio * 100))}%",
                )

    return None


def _load_project_chars_and_cast(project_dir: Path) -> dict[str, Any]:
    chars_meta, raw_chars = load_raw_characters(project_dir)
    lines_meta, raw_lines = load_raw_lines(project_dir)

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
    fallback_names: dict[str, str] = {}

    for line in raw_lines:
        speaker_id = str(line.get("speaker_id") or "").strip() or "narrator"
        speaker_name = str(line.get("speaker_name") or "").strip()
        line_type = str(line.get("type") or "").strip()
        if speaker_id not in fallback_names and speaker_name:
            fallback_names[speaker_id] = speaker_name
        per_speaker_total[speaker_id] = per_speaker_total.get(speaker_id, 0) + 1
        if line_type == "narration":
            per_speaker_narration[speaker_id] = per_speaker_narration.get(speaker_id, 0) + 1
        else:
            per_speaker_dialogue[speaker_id] = per_speaker_dialogue.get(speaker_id, 0) + 1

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

    enriched: list[dict[str, Any]] = []
    for entry in ordered_raw_chars:
        cid = str(entry.get("character_id") or "").strip()
        if not cid:
            continue
        actual_total = per_speaker_total.get(cid, int(entry.get("line_count") or 0))
        nar_cnt = per_speaker_narration.get(cid, 0)
        dlg_cnt = per_speaker_dialogue.get(cid, int(entry.get("dialogue_line_count") or 0))
        enriched.append(
            {
                "character_id": cid,
                "display_name": str(entry.get("display_name") or cid),
                "aliases": list(entry.get("aliases") or []),
                "role": str(entry.get("role") or "character"),
                "line_count": int(
                    entry.get("line_count") if entry.get("line_count") is not None else actual_total
                ),
                "actual_line_count": per_speaker_total.get(cid, 0),
                "narration_line_count": nar_cnt,
                "dialogue_line_count": int(
                    entry.get("dialogue_line_count")
                    if entry.get("dialogue_line_count") is not None
                    else dlg_cnt
                ),
            }
        )

    def _sort_key(ch: dict[str, Any]) -> tuple[int, int, int, int, str]:
        cid = ch["character_id"]
        role = ch["role"].lower()
        nar_cnt = int(ch["narration_line_count"] or 0)
        total_cnt = max(int(ch["line_count"] or 0), int(ch["actual_line_count"] or 0))
        dlg_cnt = int(ch["dialogue_line_count"] or 0)
        if cid == "narrator" or role == "narrator":
            tier = 0
        elif nar_cnt > 0:
            tier = 1
        else:
            tier = 2
        return (tier, -nar_cnt, -total_cnt, -dlg_cnt, cid)

    enriched.sort(key=_sort_key)

    project_id = (
        chars_meta.get("project_id") or lines_meta.get("project_id") or project_dir.name
    )
    return {
        "project_id": project_id,
        "characters": enriched,
        "cast_chars": cast_doc["characters"],
        "per_speaker_total": per_speaker_total,
        "cast_exists": (project_dir / CAST_FILENAME).is_file(),
    }


def _resolve_source_file_path(raw_path: str, source_project_dir: Path) -> Path:
    cleaned = (raw_path or "").strip().strip('"').strip("'")
    p = Path(cleaned).expanduser()
    if not p.is_absolute():
        return (source_project_dir / p).resolve()
    return p.resolve()


def build_voice_preview(
    cast_entry: dict[str, Any], source_project_dir: Path
) -> dict[str, Any]:
    norm = normalize_cast_entry(cast_entry)
    engine = norm["engine"]
    mode = norm["voice_mode"]
    mode_label = _VOICE_MODE_LABELS.get(mode, mode)

    source_summary = ""
    file_exists: bool | None = None
    library_exists: bool | None = None
    library_item_name: str | None = None

    if mode == "sref":
        source_summary = norm["sref"]
    elif mode == "file":
        raw_ref = norm["ref_path"]
        try:
            resolved = _resolve_source_file_path(raw_ref, source_project_dir)
            file_exists = resolved.is_file()
            source_summary = resolved.name or raw_ref
        except Exception:
            file_exists = False
            source_summary = Path(raw_ref).name or raw_ref
    elif mode == "library":
        lib_id = norm.get("library_item_id") or ""
        use_mode = norm.get("library_use_mode") or "auto"
        try:
            item = get_library_item(lib_id)
            library_exists = True
            library_item_name = str(item.get("name") or lib_id)
            detail = ""
            if item.get("sref") and use_mode in ("auto", "sref"):
                detail = f" / {item['sref']}"
            elif item.get("ref_filename"):
                detail = f" / {item['ref_filename']}"
            source_summary = f"{library_item_name} ({use_mode}){detail}"
        except FileNotFoundError:
            library_exists = False
            source_summary = f"ID: {lib_id}（ライブラリ未登録）"
    elif mode == "voice_caption":
        source_summary = norm["voice_caption"]

    return {
        "engine": engine,
        "voice_mode": mode,
        "voice_mode_label": mode_label,
        "source_summary": source_summary,
        "sref": norm["sref"],
        "ref_path": norm["ref_path"],
        "library_item_id": norm["library_item_id"],
        "library_use_mode": norm["library_use_mode"],
        "library_item_name": library_item_name,
        "voice_caption": norm["voice_caption"],
        "file_exists": file_exists,
        "library_exists": library_exists,
    }


def list_inherit_source_candidates(
    exclude_dir: str | None,
    recent_projects: list[str],
) -> list[dict[str, Any]]:
    exclude_key: str | None = None
    if exclude_dir and str(exclude_dir).strip():
        try:
            exclude_key = _path_key(exclude_dir)
        except OSError:
            exclude_key = None

    seen: set[str] = set()
    candidates: list[tuple[int, int, dict[str, Any]]] = []

    for idx, raw in enumerate(recent_projects or []):
        cleaned = str(raw or "").strip().strip('"').strip("'")
        if not cleaned:
            continue
        try:
            p = Path(cleaned).expanduser().resolve()
            key = _path_key(p)
        except OSError:
            continue
        if exclude_key and key == exclude_key:
            continue
        if key in seen:
            continue
        seen.add(key)

        if not (
            p.is_dir()
            and (p / "characters.json").is_file()
            and (p / "lines.json").is_file()
        ):
            continue

        try:
            info = _load_project_chars_and_cast(p)
        except Exception:
            continue

        chars = info["characters"]
        cast_chars = info["cast_chars"]
        assigned_count = sum(
            1
            for ch in chars
            if is_cast_entry_assigned(cast_chars.get(ch["character_id"]))
        )
        cast_exists = bool(info["cast_exists"])
        priority = 0 if (cast_exists and assigned_count > 0) else (1 if cast_exists else 2)
        candidates.append(
            (
                priority,
                idx,
                {
                    "project_dir": str(p),
                    "project_id": info["project_id"],
                    "folder_name": p.name,
                    "cast_exists": cast_exists,
                    "assigned_characters": assigned_count,
                    "total_characters": len(chars),
                },
            )
        )

    candidates.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in candidates]


def build_inherit_preview(
    target_project_dir: Path,
    source_project_dir: Path,
    *,
    max_candidates: int = 5,
    fuzzy_threshold: float = 0.65,
) -> dict[str, Any]:
    if _path_key(target_project_dir) == _path_key(source_project_dir):
        raise ValueError("現在開いているプロジェクト自身は引き継ぎ元に指定できません。")

    target_info = _load_project_chars_and_cast(target_project_dir)
    source_info = _load_project_chars_and_cast(source_project_dir)

    target_cast = target_info["cast_chars"]
    source_cast = source_info["cast_chars"]

    unassigned_targets = [
        ch
        for ch in target_info["characters"]
        if not is_cast_entry_assigned(target_cast.get(ch["character_id"]))
    ]
    assigned_sources = [
        ch
        for ch in source_info["characters"]
        if is_cast_entry_assigned(source_cast.get(ch["character_id"]))
    ]

    matches: list[dict[str, Any]] = []
    limit = max(1, int(max_candidates))

    for t_ch in unassigned_targets:
        scored: list[tuple[tuple[int, float, int, str], dict[str, Any]]] = []
        for s_ch in assigned_sources:
            res = score_character_pair(
                t_ch, s_ch, fuzzy_threshold=fuzzy_threshold
            )
            if res is None:
                continue
            s_cid = s_ch["character_id"]
            s_lines = max(
                int(s_ch.get("line_count") or 0),
                int(s_ch.get("actual_line_count") or 0),
            )
            sort_key = (
                -int(res["tier"]),
                -float(res["score"]),
                -s_lines,
                s_cid,
            )
            scored.append(
                (
                    sort_key,
                    {
                        "source_character_id": s_cid,
                        "source_display_name": s_ch["display_name"],
                        "source_aliases": s_ch.get("aliases") or [],
                        "source_line_count": s_lines,
                        "match_type": res["match_type"],
                        "match_label": res["match_label"],
                        "match_reason": res["match_reason"],
                        "score": res["score"],
                        "voice_preview": build_voice_preview(
                            source_cast[s_cid], source_project_dir
                        ),
                    },
                )
            )

        if not scored:
            continue

        scored.sort(key=lambda x: x[0])
        top_candidates = [x[1] for x in scored[:limit]]
        matches.append(
            {
                "target_character_id": t_ch["character_id"],
                "target_display_name": t_ch["display_name"],
                "target_aliases": t_ch.get("aliases") or [],
                "target_line_count": max(
                    int(t_ch.get("line_count") or 0),
                    int(t_ch.get("actual_line_count") or 0),
                ),
                "candidates": top_candidates,
            }
        )

    return {
        "target_project_dir": str(target_project_dir),
        "target_project_id": target_info["project_id"],
        "source_project_dir": str(source_project_dir),
        "source_project_id": source_info["project_id"],
        "source_cast_exists": source_info["cast_exists"],
        "target_unassigned_count": len(unassigned_targets),
        "source_assigned_count": len(assigned_sources),
        "matched_count": len(matches),
        "unmatched_count": len(unassigned_targets) - len(matches),
        "matches": matches,
    }


def _copy_voice_fields(
    target_entry: dict[str, Any],
    source_entry: dict[str, Any],
    source_project_dir: Path,
) -> dict[str, Any]:
    dst = dict(target_entry)
    src = normalize_cast_entry(source_entry)
    mode = src["voice_mode"]

    dst["engine"] = src["engine"]
    dst["voice_mode"] = mode

    # Clear voice-source fields from other modes to avoid stale settings
    dst["sref"] = ""
    dst["ref_path"] = ""
    dst["library_item_id"] = None
    dst["library_use_mode"] = "auto"
    dst["voice_caption"] = ""

    if mode == "sref":
        dst["sref"] = src["sref"]
    elif mode == "file":
        raw_ref = src["ref_path"]
        ref_p = Path(raw_ref).expanduser()
        if not ref_p.is_absolute():
            cand = (source_project_dir / ref_p).resolve()
            dst["ref_path"] = str(cand) if cand.is_file() else raw_ref
        else:
            dst["ref_path"] = raw_ref
    elif mode == "library":
        dst["library_item_id"] = src["library_item_id"]
        dst["library_use_mode"] = src["library_use_mode"]
        dst["sref"] = src["sref"]
    elif mode == "voice_caption":
        dst["voice_caption"] = src["voice_caption"]

    return normalize_cast_entry(dst, fallback_gender=str(dst.get("gender") or "unknown"))


def apply_inherit_cast(
    target_project_dir: Path,
    source_project_dir: Path,
    approvals: list[dict[str, str]],
) -> dict[str, Any]:
    if _path_key(target_project_dir) == _path_key(source_project_dir):
        raise ValueError("現在開いているプロジェクト自身は引き継ぎ元に指定できません。")

    target_info = _load_project_chars_and_cast(target_project_dir)
    source_info = _load_project_chars_and_cast(source_project_dir)

    updated_cast: dict[str, dict[str, Any]] = {
        cid: dict(entry) for cid, entry in target_info["cast_chars"].items()
    }
    source_cast = source_info["cast_chars"]

    applied: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    seen_targets: set[str] = set()

    for item in approvals or []:
        t_cid = str(item.get("target_character_id") or "").strip()
        s_cid = str(item.get("source_character_id") or "").strip()
        if not t_cid or t_cid in seen_targets:
            continue
        seen_targets.add(t_cid)

        if t_cid not in updated_cast:
            skipped.append(
                {"target_character_id": t_cid, "source_character_id": s_cid, "reason": "target_not_found"}
            )
            continue

        if is_cast_entry_assigned(updated_cast[t_cid]):
            skipped.append(
                {"target_character_id": t_cid, "source_character_id": s_cid, "reason": "already_assigned"}
            )
            continue

        src_entry = source_cast.get(s_cid)
        if not src_entry or not is_cast_entry_assigned(src_entry):
            skipped.append(
                {
                    "target_character_id": t_cid,
                    "source_character_id": s_cid,
                    "reason": "source_unassigned_or_missing",
                }
            )
            continue

        updated_cast[t_cid] = _copy_voice_fields(
            updated_cast[t_cid], src_entry, source_project_dir
        )
        applied.append({"target_character_id": t_cid, "source_character_id": s_cid})

    if applied:
        saved = save_cast(target_project_dir, updated_cast)
        saved_chars = saved["characters"]
        updated_at = saved.get("updated_at")
    else:
        saved_chars = {
            cid: normalize_cast_entry(entry) for cid, entry in updated_cast.items()
        }
        updated_at = None

    assigned_count = sum(
        1 for entry in saved_chars.values() if is_cast_entry_assigned(entry)
    )
    ref_wav_warnings: dict[str, dict[str, Any]] = {}
    for cid, entry in saved_chars.items():
        warn = inspect_cast_ref_wav_warning(entry, target_project_dir)
        if warn:
            ref_wav_warnings[cid] = warn

    return {
        "applied_count": len(applied),
        "skipped_count": len(skipped),
        "applied": applied,
        "skipped": skipped,
        "cast_file": str(target_project_dir / CAST_FILENAME),
        "updated_at": updated_at,
        "assigned_characters": assigned_count,
        "characters": saved_chars,
        "ref_wav_warnings": ref_wav_warnings,
    }
