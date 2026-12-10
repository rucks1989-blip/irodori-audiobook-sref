from __future__ import annotations

import hashlib
import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Literal

import soundfile as sf
import torch
from safetensors.torch import load_file as load_safetensors_file

from .config import LIBRARY_REFS_DIR, TEMP_REFS_DIR
from .engines.base import RefKind
from .library_store import get_library_audio_path, get_library_item
from .sref_preprocess import inspect_ref_wav_silences

MAX_REF_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MiB
MAX_REF_ITEMS = 30
SPEAKER_EMBED_SUFFIX = ".speaker.safetensors"


def _detect_ref_kind(filename: str) -> RefKind:
    lower = (filename or "").strip().lower()
    if lower.endswith(".wav"):
        return "wav"
    if lower.endswith(SPEAKER_EMBED_SUFFIX):
        return "speaker_embed"
    raise ValueError(
        "対応している参照ファイル形式は .wav または .speaker.safetensors のみです。"
    )


def _suffix_for_kind(kind: RefKind) -> str:
    return ".wav" if kind == "wav" else SPEAKER_EMBED_SUFFIX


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


def _inspect_speaker_embed(path: Path) -> dict[str, Any]:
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
    return {
        "num_tokens": int(tensor.shape[0]),
        "speaker_dim": int(tensor.shape[1]),
        "tensor_shape": [int(x) for x in tensor.shape],
        "dtype": str(tensor.dtype).replace("torch.", ""),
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
        details = _inspect_wav(target) if kind == "wav" else _inspect_speaker_embed(target)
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
        details = _inspect_wav(target) if kind == "wav" else _inspect_speaker_embed(target)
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
    if ref_kind not in ("wav", "speaker_embed"):
        raise ValueError("このライブラリ項目には参照ファイル情報が記録されていません。")

    ref_filename = item.get("ref_filename")
    ref_source = item.get("ref_source")
    ref_library_id = item.get("ref_library_id")

    if ref_source == "library" and ref_library_id:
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

    # Fallback or external upload stored in library/_refs/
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
            source="upload" if ref_source != "library" else "library",
            library_item_id=ref_library_id,
        )

    if ref_source == "library":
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
