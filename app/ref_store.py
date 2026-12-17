from __future__ import annotations

import hashlib
import json
import re
import shutil
import struct
import time
import uuid
from pathlib import Path
from typing import Any, Literal

import soundfile as sf
import torch
from safetensors.torch import load_file as load_safetensors_file

from .config import LIBRARY_REFS_DIR, TEMP_REFS_DIR
from .engines.base import RefKind
from .engines.registry import try_get_engine_spec
from .library_store import get_library_audio_path, get_library_item
from .sref_preprocess import inspect_ref_wav_silences

MAX_REF_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MiB
MAX_REF_ITEMS = 30
SPEAKER_EMBED_SUFFIX = ".speaker.safetensors"
VOICE_GGUF_SUFFIX = ".voice.gguf"

_V5_HINT_RE = re.compile(r"(?:^|[^a-z0-9])v5(?:[^0-9]|$)")
_V4_HINT_RE = re.compile(r"(?:^|[^a-z0-9])v4(?:\.\d+)?(?:[^0-9]|$)")

_GGUF_SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    0: ("B", 1),
    1: ("b", 1),
    2: ("H", 2),
    3: ("h", 2),
    4: ("I", 4),
    5: ("i", 4),
    6: ("f", 4),
    7: ("?", 1),
    10: ("Q", 8),
    11: ("q", 8),
    12: ("d", 8),
}


def read_speaker_sidecar_meta(path: Path) -> dict[str, Any] | None:
    """Read optional sibling `<stem>.speaker.meta.json` if present and valid."""
    try:
        name = path.name
        if not name.lower().endswith(SPEAKER_EMBED_SUFFIX):
            return None
        stem = name[: -len(SPEAKER_EMBED_SUFFIX)]
        sidecar = path.with_name(f"{stem}.speaker.meta.json")
        if not sidecar.is_file():
            return None
        parsed = json.loads(sidecar.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def normalize_model_generation(raw: str | None) -> str | None:
    s = str(raw or "").strip().lower()
    if not s:
        return None
    if "v5" in s:
        return "v5"
    if "v4" in s:
        return "v4.1"
    return None


def expected_generation_for_engine(engine: str | None) -> str | None:
    spec = try_get_engine_spec(engine)
    if spec is not None:
        return spec.generation
    return None


def detect_speaker_embed_generation(
    path: Path | None, filename: str | None = None
) -> tuple[str | None, str | None]:
    """Return `(generation, source_detail)` from sidecar meta first, then filename heuristic."""
    if path is not None:
        sidecar = read_speaker_sidecar_meta(path)
        if sidecar is not None:
            raw_gen = sidecar.get("model_generation")
            gen = normalize_model_generation(raw_gen)
            if gen:
                return gen, f"meta: {raw_gen}"
    target_name = (filename or (path.name if path is not None else "") or "").strip().lower()
    if target_name:
        if _V5_HINT_RE.search(target_name):
            return "v5", f"ファイル名: {filename or (path.name if path else '')}"
        if _V4_HINT_RE.search(target_name):
            return "v4.1", f"ファイル名: {filename or (path.name if path else '')}"
    return None, None


def build_generation_mismatch_warning(
    engine: str | None,
    *,
    ref_kind: str,
    path: Path | None = None,
    filename: str | None = None,
    model_generation: str | None = None,
    voice_model: str | None = None,
) -> str | None:
    expected = expected_generation_for_engine(engine)
    if not expected:
        return None

    detected: str | None = None
    source_note: str | None = None
    if ref_kind == "speaker_embed":
        explicit_gen = normalize_model_generation(model_generation)
        if explicit_gen:
            detected = explicit_gen
            source_note = f"meta: {model_generation}"
        else:
            detected, source_note = detect_speaker_embed_generation(path, filename)
    elif ref_kind == "voice_gguf":
        detected = normalize_model_generation(voice_model) or normalize_model_generation(
            model_generation
        )
        if detected:
            source_note = voice_model or model_generation

    if not detected or detected == expected:
        return None

    spec = try_get_engine_spec(engine)
    eng_label = spec.label if spec is not None else (engine or "unknown")
    detail = f"（{source_note}）" if source_note else ""
    if ref_kind == "voice_gguf":
        return (
            f"この .voice.gguf は {detected} 系モデル向けとして作成されており、"
            f"現在の {eng_label} ではモデル不一致エラーになる可能性があります{detail}。"
        )
    return (
        f"世代違いの可能性があります: 指定された .speaker.safetensors は {detected} 系用、"
        f"現在の選択エンジンは {eng_label}（{expected} 系）です{detail}。"
    )


def _gguf_read_str(f) -> str:
    raw_len = f.read(8)
    if len(raw_len) < 8:
        raise ValueError("GGUF ヘッダが途中で終了しています。")
    n = struct.unpack("<Q", raw_len)[0]
    data = f.read(n)
    if len(data) < n:
        raise ValueError("GGUF 文字列データが途中で終了しています。")
    return data.decode("utf-8", errors="replace")


def _gguf_read_val(f, val_type: int) -> Any:
    if val_type == 8:
        return _gguf_read_str(f)
    if val_type == 9:
        raw_hdr = f.read(12)
        if len(raw_hdr) < 12:
            raise ValueError("GGUF 配列ヘッダが途中で終了しています。")
        elem_type, count = struct.unpack("<IQ", raw_hdr)
        return [_gguf_read_val(f, elem_type) for _ in range(count)]
    fmt_info = _GGUF_SCALAR_FORMATS.get(val_type)
    if fmt_info is None:
        raise ValueError(f"未対応の GGUF メタデータ型です: {val_type}")
    fmt, sz = fmt_info
    raw_val = f.read(sz)
    if len(raw_val) < sz:
        raise ValueError("GGUF スカラー値が途中で終了しています。")
    return struct.unpack("<" + fmt, raw_val)[0]


def inspect_voice_gguf(path: Path) -> dict[str, Any]:
    """Validate a `.voice.gguf` header and extract voice metadata without loading full tensors."""
    try:
        with path.open("rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError("有効な GGUF ファイルではありません（マジックヘッダ不一致）。")
            hdr = f.read(20)
            if len(hdr) < 20:
                raise ValueError("GGUF ヘッダが破損しています。")
            ver, n_tensors, n_kv = struct.unpack("<IQQ", hdr)
            if ver not in (2, 3):
                raise ValueError(f"未対応の GGUF バージョンです: {ver}")

            meta: dict[str, Any] = {}
            wanted_kv = {
                "general.architecture",
                "irodori-tts-voice.source",
                "irodori-tts-voice.model",
                "irodori-tts-voice.codec_sha256",
            }
            for _ in range(n_kv):
                k = _gguf_read_str(f)
                vt_bytes = f.read(4)
                if len(vt_bytes) < 4:
                    raise ValueError("GGUF メタデータ型が途中で終了しています。")
                vt = struct.unpack("<I", vt_bytes)[0]
                v = _gguf_read_val(f, vt)
                if k in wanted_kv:
                    meta[k] = v

            arch = meta.get("general.architecture")
            if arch != "irodori-tts-voice":
                raise ValueError(
                    f"Irodori-TTS 用の .voice.gguf ではありません（general.architecture={arch!r}）。"
                )

            tensors: dict[str, tuple[int, ...]] = {}
            for _ in range(n_tensors):
                tname = _gguf_read_str(f)
                nd_bytes = f.read(4)
                if len(nd_bytes) < 4:
                    raise ValueError("GGUF テンソル情報が途中で終了しています。")
                n_dims = struct.unpack("<I", nd_bytes)[0]
                dim_bytes = f.read(8 * n_dims)
                if len(dim_bytes) < 8 * n_dims:
                    raise ValueError("GGUF テンソル形状が途中で終了しています。")
                dims = struct.unpack(f"<{n_dims}Q", dim_bytes)
                tail = f.read(12)
                if len(tail) < 12:
                    raise ValueError("GGUF テンソルメタが途中で終了しています。")
                if tname in ("speaker", "latent"):
                    tensors[tname] = tuple(int(d) for d in dims)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f".voice.gguf の読み込みに失敗しました: {exc}") from exc

    voice_source = str(meta.get("irodori-tts-voice.source") or "references")
    voice_model = str(meta.get("irodori-tts-voice.model") or "").strip() or None
    out: dict[str, Any] = {
        "voice_source": voice_source,
        "voice_model": voice_model,
        "model_generation": normalize_model_generation(voice_model),
        "codec_sha256": meta.get("irodori-tts-voice.codec_sha256"),
    }
    if "speaker" in tensors and len(tensors["speaker"]) >= 2:
        out["speaker_dim"] = int(tensors["speaker"][0])
        out["num_tokens"] = int(tensors["speaker"][1])
    elif "latent" in tensors and len(tensors["latent"]) >= 2:
        out["latent_dim"] = int(tensors["latent"][0])
        out["latent_frames"] = int(tensors["latent"][1])
    else:
        raise ValueError(".voice.gguf に必須テンソル（speaker または latent）が含まれていません。")
    return out


def _detect_ref_kind(filename: str) -> RefKind:
    lower = (filename or "").strip().lower()
    if lower.endswith(".wav"):
        return "wav"
    if lower.endswith(SPEAKER_EMBED_SUFFIX):
        return "speaker_embed"
    if lower.endswith(VOICE_GGUF_SUFFIX):
        return "voice_gguf"
    raise ValueError(
        "対応している参照ファイル形式は .wav / .speaker.safetensors / .voice.gguf のみです。"
    )


def _suffix_for_kind(kind: RefKind) -> str:
    if kind == "wav":
        return ".wav"
    if kind == "speaker_embed":
        return SPEAKER_EMBED_SUFFIX
    return VOICE_GGUF_SUFFIX


def _sanitize_ref_id(ref_id: str) -> str:
    safe = "".join(c for c in (ref_id or "") if c.isalnum() or c in "-_")
    if not safe:
        raise ValueError("Invalid ref_id")
    return safe


def _meta_path(ref_id: str) -> Path:
    return TEMP_REFS_DIR / f"{_sanitize_ref_id(ref_id)}.meta.json"


def _inspect_wav(path: Path) -> dict[str, Any]:
    try:
        info = sf.info(str(path))
    except Exception as exc:
        raise ValueError(f"WAVファイルの読み込みに失敗しました: {exc}") from exc
    if info.samplerate <= 0 or info.frames <= 0:
        raise ValueError("WAVファイルに有効な音声データが含まれていません（0秒または無効なヘッダ）。")
    duration_sec = float(info.frames) / float(info.samplerate)
    silence_info: dict[str, Any] = {}
    try:
        silence_info = inspect_ref_wav_silences(path)
    except Exception:
        silence_info = {}
    return {
        "sample_rate": int(info.samplerate),
        "duration_sec": round(duration_sec, 3),
        "channels": int(info.channels),
        "max_internal_silence_sec": silence_info.get("max_internal_silence_sec", 0.0),
        "silence_warning": silence_info.get("warning"),
    }


def _inspect_speaker_embed(
    path: Path, *, sidecar_source_path: Path | None = None
) -> dict[str, Any]:
    try:
        raw = load_safetensors_file(str(path), device="cpu")
    except Exception as exc:
        raise ValueError(f".speaker.safetensors の読み込みに失敗しました: {exc}") from exc
    if not isinstance(raw, dict) or "speaker_embedding" not in raw:
        raise ValueError(
            ".speaker.safetensors に必須キー 'speaker_embedding' が含まれていません。"
        )
    tensor = raw["speaker_embedding"]
    if not isinstance(tensor, torch.Tensor):
        raise ValueError("'speaker_embedding' がテンソルではありません。")
    if tensor.ndim == 3 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != 2:
        raise ValueError(
            f"'speaker_embedding' の次元数が不正です（期待: 2D (tokens, dim) / 実際: {tuple(tensor.shape)}）。"
        )
    if int(tensor.shape[0]) <= 0 or int(tensor.shape[1]) <= 0:
        raise ValueError("'speaker_embedding' のトークン数または次元数が 0 です。")
    if not torch.isfinite(tensor).all():
        raise ValueError("'speaker_embedding' に NaN または Inf が含まれています。")
    sidecar = read_speaker_sidecar_meta(sidecar_source_path or path)
    model_generation = (
        str(sidecar.get("model_generation")).strip()
        if sidecar and sidecar.get("model_generation")
        else None
    )
    return {
        "num_tokens": int(tensor.shape[0]),
        "speaker_dim": int(tensor.shape[1]),
        "tensor_shape": [int(x) for x in tensor.shape],
        "dtype": str(tensor.dtype).replace("torch.", ""),
        "model_generation": model_generation,
    }


def _public_ref_dict(meta: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in meta.items() if k != "file_path"}
    out["audio_url"] = f"/api/references/{meta['ref_id']}/audio" if meta.get("kind") == "wav" else None
    return out


def cleanup_old_refs(max_items: int = MAX_REF_ITEMS) -> None:
    if not TEMP_REFS_DIR.exists():
        return
    metas = sorted(
        TEMP_REFS_DIR.glob("*.meta.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old_meta in metas[max_items:]:
        try:
            data = json.loads(old_meta.read_text(encoding="utf-8"))
            file_path_str = data.get("file_path")
            if file_path_str:
                Path(file_path_str).unlink(missing_ok=True)
        except Exception:
            pass
        try:
            old_meta.unlink(missing_ok=True)
        except OSError:
            pass


def save_uploaded_reference(filename: str, data: bytes) -> dict[str, Any]:
    if not data:
        raise ValueError("アップロードされたファイルが空です。")
    if len(data) > MAX_REF_UPLOAD_BYTES:
        raise ValueError(
            f"ファイルサイズが上限（{MAX_REF_UPLOAD_BYTES // (1024 * 1024)}MB）を超えています。"
        )
    clean_name = Path((filename or "").strip()).name or "reference"
    kind = _detect_ref_kind(clean_name)
    suffix = _suffix_for_kind(kind)
    ref_id = uuid.uuid4().hex[:14]

    TEMP_REFS_DIR.mkdir(parents=True, exist_ok=True)
    target = TEMP_REFS_DIR / f"{ref_id}{suffix}"
    target.write_bytes(data)

    try:
        if kind == "wav":
            details = _inspect_wav(target)
        elif kind == "speaker_embed":
            details = _inspect_speaker_embed(target)
        else:
            details = inspect_voice_gguf(target)
    except Exception:
        target.unlink(missing_ok=True)
        raise

    sha256 = hashlib.sha256(data).hexdigest()
    meta: dict[str, Any] = {
        "ref_id": ref_id,
        "kind": kind,
        "filename": clean_name,
        "file_path": str(target),
        "size_bytes": len(data),
        "sha256": sha256,
        "source": "upload",
        "library_item_id": None,
        "created_ts": time.time(),
        **details,
    }
    _meta_path(ref_id).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    cleanup_old_refs()
    return _public_ref_dict(meta)


def create_reference_from_file(
    src_path: Path,
    *,
    filename: str,
    kind: RefKind,
    source: Literal["upload", "library"],
    library_item_id: str | None = None,
) -> dict[str, Any]:
    if not src_path.is_file():
        raise FileNotFoundError(f"参照ファイルが見つかりません: {src_path}")
    raw_bytes = src_path.read_bytes()
    if not raw_bytes:
        raise ValueError("参照ファイルが空です。")
    if len(raw_bytes) > MAX_REF_UPLOAD_BYTES:
        raise ValueError(
            f"ファイルサイズが上限（{MAX_REF_UPLOAD_BYTES // (1024 * 1024)}MB）を超えています。"
        )

    suffix = _suffix_for_kind(kind)
    ref_id = uuid.uuid4().hex[:14]
    TEMP_REFS_DIR.mkdir(parents=True, exist_ok=True)
    target = TEMP_REFS_DIR / f"{ref_id}{suffix}"
    shutil.copy2(src_path, target)

    try:
        if kind == "wav":
            details = _inspect_wav(target)
        elif kind == "speaker_embed":
            details = _inspect_speaker_embed(target, sidecar_source_path=src_path)
        else:
            details = inspect_voice_gguf(target)
    except Exception:
        target.unlink(missing_ok=True)
        raise

    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    meta: dict[str, Any] = {
        "ref_id": ref_id,
        "kind": kind,
        "filename": Path(filename).name or src_path.name,
        "file_path": str(target),
        "size_bytes": len(raw_bytes),
        "sha256": sha256,
        "source": source,
        "library_item_id": library_item_id,
        "created_ts": time.time(),
        **details,
    }
    _meta_path(ref_id).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    cleanup_old_refs()
    return _public_ref_dict(meta)


def create_reference_from_library(item_id: str) -> dict[str, Any]:
    wav_path, display_name = get_library_audio_path(item_id)
    return create_reference_from_file(
        wav_path,
        filename=display_name,
        kind="wav",
        source="library",
        library_item_id=item_id,
    )


def restore_reference_from_library_item(item_id: str) -> dict[str, Any]:
    item = get_library_item(item_id)
    ref_kind = item.get("ref_kind")
    if ref_kind not in ("wav", "speaker_embed", "voice_gguf"):
        raise ValueError("このライブラリ項目には参照ファイル情報が記録されていません。")

    ref_filename = item.get("ref_filename")
    ref_source = item.get("ref_source")
    ref_library_id = item.get("ref_library_id")

    if ref_kind == "wav" and ref_source == "library" and ref_library_id:
        try:
            wav_path, display_name = get_library_audio_path(ref_library_id)
            return create_reference_from_file(
                wav_path,
                filename=ref_filename or display_name,
                kind="wav",
                source="library",
                library_item_id=ref_library_id,
            )
        except FileNotFoundError:
            pass

    # Look up persisted original reference in library/_refs/ (prioritized for speaker_embed / voice_gguf)
    saved_path: Path | None = None
    ref_saved_file = item.get("ref_saved_file")
    if ref_saved_file:
        candidate = LIBRARY_REFS_DIR / Path(str(ref_saved_file)).name
        if candidate.is_file():
            saved_path = candidate
    if saved_path is None and item.get("ref_saved_path"):
        candidate = Path(str(item["ref_saved_path"])).resolve()
        try:
            candidate.relative_to(LIBRARY_REFS_DIR.resolve())
            if candidate.is_file():
                saved_path = candidate
        except ValueError:
            pass

    if saved_path is not None:
        return create_reference_from_file(
            saved_path,
            filename=ref_filename or saved_path.name,
            kind=ref_kind,
            source="library" if ref_source == "library" else "upload",
            library_item_id=item_id if ref_kind in ("speaker_embed", "voice_gguf") else ref_library_id,
        )

    if ref_kind == "wav" and ref_source == "library":
        raise FileNotFoundError("参照元のライブラリWAVが見つかりません（削除された可能性があります）。")
    raise FileNotFoundError("保存された参照元ファイルが library/_refs/ に見つかりません。")


def get_reference_file_path(ref_id: str) -> tuple[Path, dict[str, Any]]:
    mpath = _meta_path(ref_id)
    if not mpath.is_file():
        raise FileNotFoundError(f"参照ファイルが見つかりません（期限切れまたは削除済み）: {ref_id}")
    meta = json.loads(mpath.read_text(encoding="utf-8"))
    fpath = Path(meta["file_path"])
    if not fpath.is_file():
        raise FileNotFoundError(f"参照ファイル本体が見つかりません: {ref_id}")
    return fpath, meta


def delete_reference(ref_id: str) -> None:
    mpath = _meta_path(ref_id)
    if mpath.is_file():
        try:
            meta = json.loads(mpath.read_text(encoding="utf-8"))
            fpath_str = meta.get("file_path")
            if fpath_str:
                Path(fpath_str).unlink(missing_ok=True)
        except Exception:
            pass
        mpath.unlink(missing_ok=True)
