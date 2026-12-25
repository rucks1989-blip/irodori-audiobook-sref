from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .audio_merger import find_ffmpeg, merge_project_audio
from .batch_project import (
    inspect_cast_ref_wav_warning,
    is_cast_entry_assigned,
    load_project_summary,
    output_paths,
    resolve_cast_to_request,
    resolve_project_dir,
    save_cast,
)
from .batch_runner import BatchJobManager, JobConflictError
from .config import (
    FRONTEND_DIR,
    HF_CACHE_DIR,
    ROOT_DIR,
    SREF_V5_WEIGHTS_DIR,
    TEMP_DIR,
    TEMP_SREF_EXPORTS_DIR,
    ensure_runtime_dirs,
    load_config,
    record_recent_project,
    update_config,
)
from .engines.base import EngineId, GenerateRequestData
from .engines.manager import EngineManager
from .engines.registry import export_pytorch_catalog
from .library_store import (
    delete_library_item,
    get_library_audio_path,
    list_library,
    save_to_library,
    update_library_item,
)
from .native_dialog import browse_file_dialog, browse_folder_dialog
from .process_guard import (
    acquire_single_instance_lock,
    find_conflict_processes,
    get_gpu_processes,
    get_gpu_status,
    kill_processes,
)
from .project_inherit import (
    apply_inherit_cast,
    build_inherit_preview,
    list_inherit_source_candidates,
)
from .ref_store import (
    SPEAKER_EMBED_SUFFIX,
    VOICE_GGUF_SUFFIX,
    cleanup_old_refs,
    create_reference_from_file,
    create_reference_from_library,
    delete_reference,
    get_reference_file_path,
    restore_reference_from_library_item,
    save_uploaded_reference,
)
from .sref_prior import (
    DEFAULT_GACHA_TEMPERATURE,
    GENDER_BANDS,
    MAX_GACHA_TEMPERATURE,
    MEASURED_BAND_F0_HZ,
    MIN_GACHA_TEMPERATURE,
    clamp_gacha_temperature,
    inspect_sref_latent,
    pick_band_sref_seed,
    pick_diverse_contrast_sref,
    pick_diverse_sref,
    pick_diverse_srefs_bulk,
    resolve_gguf_path_for_engine,
)
from .sref_pytorch import export_sref_speaker_safetensors
from .temp_store import cleanup_old_temp, wav_path_for

ensure_runtime_dirs()
engine_manager = EngineManager()
batch_manager = BatchJobManager(engine_manager)


@asynccontextmanager
async def lifespan(_: FastAPI):
    cleanup_old_temp()
    cleanup_old_refs()
    yield
    batch_manager.cancel()
    engine_manager.unload_all()


app = FastAPI(title="koe-seed", version="1.0.0", lifespan=lifespan)


class KillProcessesBody(BaseModel):
    pids: list[int] = Field(default_factory=list)


class GenerateBody(BaseModel):
    engine: EngineId = "v5-small"
    text: str
    voice_caption: str | None = None
    style_caption: str | None = None
    sref: str | None = None
    ref_id: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class GachaBody(BaseModel):
    engine: Literal["v4.1-sref", "v5-sref", "v5-pytorch"] = "v4.1-sref"
    text: str
    style_caption: str | None = None
    seeds: list[int] = Field(default_factory=list)
    temperature: float = 1.0
    params: dict[str, Any] = Field(default_factory=dict)


class PyTorchDownloadBody(BaseModel):
    kind: Literal["model", "decoder", "sref", "all"] = "all"
    asset_id: str | None = None


class PyTorchSrefExportBody(BaseModel):
    sref: str
    prior_mode: Literal["p2_gmm_compat", "p2_gmm_demo", "p3c_flow"] = "p2_gmm_compat"
    filename: str | None = None
    set_as_ref: bool = False


class LibraryCreateBody(BaseModel):
    generation_id: str
    name: str
    gender: Literal["male", "female", "other"] = "other"
    favorite: bool = False
    memo: str = ""
    save_as_wav_ref: bool = False
    save_as_speaker_embed: bool = False
    embed_prior_mode: Literal["p2_gmm_compat", "p2_gmm_demo", "p3c_flow"] = "p2_gmm_compat"
    clear_style_caption: bool = False
    voice_make_state: dict[str, Any] | None = None
    source_character_id: str | None = None
    source_character_name: str | None = None


class SrefInspectBody(BaseModel):
    sref: str
    engine: Literal["v4.1-sref", "v5-sref", "v5-pytorch"] = "v5-sref"


class SrefPickSeedBody(BaseModel):
    engine: Literal["v4.1-sref", "v5-sref", "v5-pytorch"] = "v5-sref"
    band: int | None = None
    temperature: float = 1.0
    exclude_seeds: list[int] = Field(default_factory=list)


class LibraryUpdateBody(BaseModel):
    name: str | None = None
    gender: Literal["male", "female", "other"] | None = None
    favorite: bool | None = None
    memo: str | None = None


class BatchProjectLoadBody(BaseModel):
    project_dir: str


class BatchCastSaveBody(BaseModel):
    project_dir: str
    characters: dict[str, dict[str, Any]] = Field(default_factory=dict)
    voice_stable: dict[str, bool] | None = None


class BatchPreviewLineBody(BaseModel):
    project_dir: str
    character_id: str
    cast: dict[str, Any]
    text: str
    line_id: str | None = None
    line_type: str | None = None
    voice_stable: bool | None = None


class BatchJobStartBody(BaseModel):
    project_dir: str
    mode: Literal["range", "characters", "all", "retry_errors"] = "all"
    start_line: int | None = None
    end_line: int | None = None
    character_ids: list[str] = Field(default_factory=list)
    skip_existing: bool = True
    overwrite: bool = False


class BatchMergeBody(BaseModel):
    project_dir: str
    scope: Literal["all", "range"] = "all"
    start_line: int | None = None
    end_line: int | None = None
    silence_sec: float = 0.35
    output_format: Literal["wav", "m4a", "both"] = "wav"
    split_by_source_file: bool = False
    filename_prefix: str = "merged"


class BatchBrowseFolderBody(BaseModel):
    initial_dir: str | None = None
    title: str | None = None


class BatchProjectInheritPreviewBody(BaseModel):
    project_dir: str
    source_project_dir: str
    max_candidates: int = Field(default=5, ge=1, le=20)


class InheritApprovalItem(BaseModel):
    target_character_id: str
    source_character_id: str


class BatchProjectInheritApplyBody(BaseModel):
    project_dir: str
    source_project_dir: str
    approvals: list[InheritApprovalItem] = Field(default_factory=list)


class BatchBrowseFileBody(BaseModel):
    initial_path: str | None = None
    project_dir: str | None = None
    engine: EngineId = "v4.1-sref"


class SrefBulkTarget(BaseModel):
    character_id: str
    gender: Literal["male", "female", "unknown"] = "unknown"


class BatchSrefBulkAssignBody(BaseModel):
    engine: Literal["v4.1-sref", "v5-sref", "v5-pytorch"] = "v4.1-sref"
    temperature: float = DEFAULT_GACHA_TEMPERATURE
    existing_srefs: list[str] = Field(default_factory=list)
    targets: list[SrefBulkTarget] = Field(default_factory=list)


class BatchSrefGachaOneBody(BaseModel):
    engine: Literal["v4.1-sref", "v5-sref", "v5-pytorch"] = "v4.1-sref"
    gender: Literal["male", "female", "unknown"] = "unknown"
    mode: Literal["standard", "contrast"] = "standard"
    temperature: float = DEFAULT_GACHA_TEMPERATURE
    existing_srefs: list[str] = Field(default_factory=list)
    exclude_srefs: list[str] = Field(default_factory=list)


@app.get("/api/config")
def api_get_config() -> dict[str, Any]:
    return load_config().model_dump(mode="json")


@app.patch("/api/config")
def api_patch_config(patch: dict[str, Any]) -> dict[str, Any]:
    try:
        updated = update_config(patch)
        return updated.model_dump(mode="json")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/system/status")
def api_system_status() -> dict[str, Any]:
    cfg = load_config()
    return {
        "gpu": get_gpu_status(),
        "engine_status": engine_manager.status(),
        "default_engine": cfg.default_engine,
        "auto_unload_on_switch": cfg.auto_unload_on_switch,
    }


@app.get("/api/system/vram-check")
def api_vram_check() -> dict[str, Any]:
    cfg = load_config()
    matches = find_conflict_processes(cfg.vram_conflict_processes)
    return {
        "has_conflict": len(matches) > 0,
        "monitored": cfg.vram_conflict_processes,
        "processes": matches,
    }


@app.post("/api/system/kill-processes")
def api_kill_processes(body: KillProcessesBody) -> dict[str, Any]:
    cfg = load_config()
    pids = body.pids
    if not pids:
        pids = [p["pid"] for p in find_conflict_processes(cfg.vram_conflict_processes)]
    result = kill_processes(pids, wait_after_sec=cfg.vram_release_wait_sec)
    remaining = find_conflict_processes(cfg.vram_conflict_processes)
    return {**result, "remaining": remaining}


@app.get("/api/system/gpu-processes")
def api_gpu_processes() -> dict[str, Any]:
    cfg = load_config()
    return {
        "processes": get_gpu_processes(cfg.vram_conflict_processes),
        "monitored": cfg.vram_conflict_processes,
    }


@app.post("/api/engines/unload")
def api_unload_engines() -> dict[str, Any]:
    return engine_manager.unload_all()


@app.get("/api/pytorch/assets")
def api_pytorch_assets() -> dict[str, Any]:
    cfg = load_config()
    return {
        **engine_manager.pytorch_engine.inspect_assets(cfg),
        "catalog": export_pytorch_catalog(),
        "config": cfg.v5_pytorch.model_dump(mode="json"),
    }


@app.post("/api/pytorch/download")
def api_pytorch_download(body: PyTorchDownloadBody) -> dict[str, Any]:
    try:
        return engine_manager.pytorch_engine.start_download(body.kind, body.asset_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/pytorch/download/status")
def api_pytorch_download_status() -> dict[str, Any]:
    return engine_manager.pytorch_engine.download_status()


def _safe_export_stem(raw: str | None, sref_str: str) -> str:
    base = (raw or "").strip()
    if base.lower().endswith(SPEAKER_EMBED_SUFFIX):
        base = base[: -len(SPEAKER_EMBED_SUFFIX)]
    if base.lower().endswith(".safetensors"):
        base = base[: -len(".safetensors")]
    if not base:
        sanitized = "".join(c if c.isalnum() or c in "-_" else "_" for c in sref_str)
        base = sanitized.strip("_")[:48] or "sref_voice"
    else:
        base = "".join(c if c.isalnum() or c in "-_" else "_" for c in base).strip("_")[:60] or "sref_voice"
    return f"{base}{SPEAKER_EMBED_SUFFIX}"


@app.post("/api/pytorch/sref/export")
async def api_pytorch_sref_export(body: PyTorchSrefExportBody) -> dict[str, Any]:
    TEMP_SREF_EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    filename = _safe_export_stem(body.filename, body.sref)
    out_path = TEMP_SREF_EXPORTS_DIR / filename
    try:
        result = await asyncio.to_thread(
            export_sref_speaker_safetensors,
            body.sref,
            out_path,
            prior_mode=body.prior_mode,
            download=True,
            write_sidecar=True,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    resp: dict[str, Any] = {
        **result,
        "download_url": f"/api/pytorch/sref/download/{quote(out_path.name)}",
    }
    if body.set_as_ref:
        ref_meta = create_reference_from_file(
            out_path,
            filename=out_path.name,
            kind="speaker_embed",
            source="upload",
        )
        resp["ref"] = ref_meta
    return resp


@app.get("/api/pytorch/sref/download/{filename}")
def api_pytorch_sref_download(filename: str):
    clean = Path(filename).name
    if not clean or clean != filename or not clean.lower().endswith(SPEAKER_EMBED_SUFFIX):
        raise HTTPException(status_code=400, detail="不正なファイル名です。")
    root = TEMP_SREF_EXPORTS_DIR.resolve()
    target = (root / clean).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="不正なファイルパスです。") from exc
    if not target.is_file():
        raise HTTPException(status_code=404, detail="エクスポート済みファイルが見つかりません。")
    encoded = quote(clean, safe="")
    headers = {
        "Content-Disposition": (
            f"attachment; filename=\"speaker.speaker.safetensors\"; filename*=UTF-8''{encoded}"
        )
    }
    return FileResponse(target, media_type="application/octet-stream", headers=headers)


class LocalReferenceBody(BaseModel):
    path: str


@app.post("/api/references/from-local-path")
def api_reference_from_local_path(body: LocalReferenceBody) -> dict[str, Any]:
    cleaned = (body.path or "").strip().strip('"').strip("'")
    if not cleaned:
        raise HTTPException(status_code=400, detail="ファイルパスが未指定です。")
    target = Path(cleaned).expanduser().resolve()
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"参照ファイルが見つかりません: {target}")
    lower = target.name.lower()
    if lower.endswith(".wav"):
        kind = "wav"
    elif lower.endswith(SPEAKER_EMBED_SUFFIX):
        kind = "speaker_embed"
    elif lower.endswith(VOICE_GGUF_SUFFIX):
        kind = "voice_gguf"
    else:
        raise HTTPException(
            status_code=400,
            detail="対応している参照ファイル形式は .wav / .speaker.safetensors / .voice.gguf のみです。",
        )
    try:
        return create_reference_from_file(
            target,
            filename=target.name,
            kind=kind,  # type: ignore[arg-type]
            source="upload",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/references/voice-cache-status")
def api_voice_cache_status(
    engine: EngineId = Query(...),
    ref_id: str | None = Query(default=None),
    ref_path: str | None = Query(default=None),
    project_dir: str | None = Query(default=None),
) -> dict[str, Any]:
    if ref_id:
        try:
            rpath, rmeta = get_reference_file_path(ref_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if rmeta.get("kind") != "speaker_embed":
            return {"cached": True, "needs_conversion": False, "cache_bucket": None, "cache_filename": None}
        return engine_manager.inspect_voice_cache(engine, rpath, rmeta.get("sha256"))

    if ref_path:
        cleaned = ref_path.strip().strip('"').strip("'")
        p = Path(cleaned).expanduser()
        if not p.is_absolute() and project_dir:
            p = (Path(project_dir).expanduser().resolve() / p).resolve()
        else:
            p = p.resolve()
        if not p.name.lower().endswith(SPEAKER_EMBED_SUFFIX):
            return {"cached": True, "needs_conversion": False, "cache_bucket": None, "cache_filename": None}
        if not p.is_file():
            raise HTTPException(status_code=404, detail=f"参照ファイルが見つかりません: {p}")
        return engine_manager.inspect_voice_cache(engine, p)

    raise HTTPException(status_code=400, detail="ref_id または ref_path を指定してください。")


@app.post("/api/references/upload")
async def api_upload_reference(request: Request, filename: str = Query(...)) -> dict[str, Any]:
    data = await request.body()
    try:
        return save_uploaded_reference(filename, data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/references/from-library/{item_id}")
def api_reference_from_library(item_id: str) -> dict[str, Any]:
    try:
        return create_reference_from_library(item_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/references/restore-from-item/{item_id}")
def api_restore_reference_from_item(item_id: str) -> dict[str, Any]:
    try:
        return restore_reference_from_library_item(item_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/references/{ref_id}/audio")
def api_get_reference_audio(ref_id: str):
    try:
        path, meta = get_reference_file_path(ref_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if meta.get("kind") != "wav":
        raise HTTPException(status_code=400, detail="この参照ファイルは WAV ではありません。")
    return FileResponse(path, media_type="audio/wav", filename=meta.get("filename") or path.name)


@app.delete("/api/references/{ref_id}")
def api_delete_reference(ref_id: str) -> dict[str, Any]:
    try:
        delete_reference(ref_id)
        return {"deleted": True, "ref_id": ref_id}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/generate")
async def api_generate(body: GenerateBody) -> dict[str, Any]:
    ref_path: str | None = None
    ref_kind = None
    ref_filename: str | None = None
    ref_source: str | None = None
    ref_library_id: str | None = None
    ref_sha256: str | None = None
    voice_caption = body.voice_caption
    sref = body.sref

    if body.ref_id:
        try:
            rpath, rmeta = get_reference_file_path(body.ref_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        ref_path = str(rpath)
        ref_kind = rmeta.get("kind")
        ref_filename = rmeta.get("filename")
        ref_source = rmeta.get("source")
        ref_library_id = rmeta.get("library_item_id")
        ref_sha256 = rmeta.get("sha256")
        voice_caption = None
        sref = None

    req = GenerateRequestData(
        engine=body.engine,
        text=body.text,
        voice_caption=voice_caption,
        style_caption=body.style_caption,
        sref=sref,
        ref_path=ref_path,
        ref_kind=ref_kind,
        ref_filename=ref_filename,
        ref_source=ref_source,
        ref_library_id=ref_library_id,
        ref_sha256=ref_sha256,
        params=body.params,
    )
    try:
        res = await asyncio.to_thread(engine_manager.generate, req)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "generation_id": res.generation_id,
        "engine": res.engine,
        "model_id": res.model_id,
        "audio_url": f"/api/temp/{res.generation_id}.wav",
        "sample_rate": res.sample_rate,
        "duration_sec": res.duration_sec,
        "elapsed_sec": res.elapsed_sec,
        "used_params": res.used_params,
        "sref": sref,
        "voice_caption": voice_caption,
        "style_caption": body.style_caption,
        "ref_kind": ref_kind,
        "ref_filename": ref_filename,
        "ref_source": ref_source,
    }


@app.post("/api/generate/gacha")
async def api_generate_gacha(body: GachaBody, request: Request):
    seeds = body.seeds[:30]
    if not seeds:
        raise HTTPException(status_code=400, detail="シードリストが空です。")
    temp = float(body.temperature)

    async def stream():
        total = len(seeds)
        for idx, seed_val in enumerate(seeds):
            if await request.is_disconnected():
                break
            sref_str = f"sref:{int(seed_val)}"
            if abs(temp - 1.0) > 1e-4:
                sref_str += f"?t={temp:.2f}"
            req = GenerateRequestData(
                engine=body.engine,
                text=body.text,
                style_caption=body.style_caption,
                sref=sref_str,
                params=body.params,
            )
            try:
                res = await asyncio.to_thread(engine_manager.generate, req)
                event = {
                    "type": "item",
                    "index": idx,
                    "total": total,
                    "seed": int(seed_val),
                    "sref": sref_str,
                    "generation_id": res.generation_id,
                    "engine": res.engine,
                    "model_id": res.model_id,
                    "audio_url": f"/api/temp/{res.generation_id}.wav",
                    "sample_rate": res.sample_rate,
                    "duration_sec": res.duration_sec,
                    "elapsed_sec": res.elapsed_sec,
                    "used_params": res.used_params,
                }
            except Exception as exc:
                event = {
                    "type": "error",
                    "index": idx,
                    "total": total,
                    "seed": int(seed_val),
                    "sref": sref_str,
                    "detail": str(exc),
                }
            yield json.dumps(event, ensure_ascii=False) + "\n"
        yield json.dumps({"type": "done", "total": total}, ensure_ascii=False) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.get("/api/temp/{gen_id}.wav")
def api_get_temp_wav(gen_id: str):
    try:
        path = wav_path_for(gen_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Audio file not found")
    return FileResponse(path, media_type="audio/wav", filename=path.name)


@app.get("/api/library")
def api_list_library(
    gender: str = Query(default="all"),
    favorite: bool = Query(default=False),
    q: str = Query(default=""),
) -> dict[str, Any]:
    items = list_library(gender=gender, favorite=favorite, query=q)
    return {"items": items}


@app.post("/api/library")
def api_save_library(body: LibraryCreateBody) -> dict[str, Any]:
    try:
        item = save_to_library(
            generation_id=body.generation_id,
            name=body.name,
            gender=body.gender,
            favorite=body.favorite,
            memo=body.memo,
            save_as_wav_ref=body.save_as_wav_ref,
            save_as_speaker_embed=body.save_as_speaker_embed,
            embed_prior_mode=body.embed_prior_mode,
            clear_style_caption=body.clear_style_caption,
            voice_make_state=body.voice_make_state,
            source_character_id=body.source_character_id,
            source_character_name=body.source_character_name,
        )
        return {"item": item}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.patch("/api/library/{item_id}")
def api_update_library(item_id: str, body: LibraryUpdateBody) -> dict[str, Any]:
    try:
        item = update_library_item(
            item_id,
            name=body.name,
            gender=body.gender,
            favorite=body.favorite,
            memo=body.memo,
        )
        return {"item": item}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/library/{item_id}")
def api_delete_library(item_id: str) -> dict[str, Any]:
    try:
        delete_library_item(item_id)
        return {"deleted": True, "id": item_id}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/library/{item_id}/audio")
def api_library_audio(item_id: str, download: bool = Query(default=False)):
    try:
        path, filename = get_library_audio_path(item_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    headers = {}
    if download:
        encoded = quote(filename, safe="")
        headers["Content-Disposition"] = (
            f"attachment; filename=\"koe_reference.wav\"; filename*=UTF-8''{encoded}"
        )
    return FileResponse(path, media_type="audio/wav", headers=headers)


# ---------- Batch Audiobook Endpoints ----------


@app.get("/api/batch/capabilities")
def api_batch_capabilities() -> dict[str, Any]:
    cfg = load_config()
    return {
        "ffmpeg_available": bool(find_ffmpeg()),
        "recent_projects": cfg.recent_projects,
        "sref_settings": {
            "strip_outer_brackets": cfg.sref.strip_outer_brackets,
            "auto_clean_ref_wav": cfg.sref.auto_clean_ref_wav,
            "split_mode": cfg.sref.split_mode,
            "client_sentence_split": cfg.sref.client_sentence_split,
            "sentence_pause_sec": cfg.sref.sentence_pause_sec,
            "strip_trailing_period": cfg.sref.strip_trailing_period,
            "default_duration_scale": cfg.sref.default_duration_scale,
            "keep_tail": cfg.sref.keep_tail,
            "tail_guard_enabled": cfg.sref.tail_guard_enabled,
        },
        "v5_sref_settings": {
            "strip_outer_brackets": cfg.v5_sref.strip_outer_brackets,
            "auto_clean_ref_wav": cfg.v5_sref.auto_clean_ref_wav,
            "client_sentence_split": cfg.v5_sref.client_sentence_split,
            "auto_split_multi_sentence": cfg.v5_sref.auto_split_multi_sentence,
            "sentence_pause_sec": cfg.v5_sref.sentence_pause_sec,
            "strip_trailing_period": cfg.v5_sref.strip_trailing_period,
            "default_duration_scale": cfg.v5_sref.default_duration_scale,
            "keep_tail": cfg.v5_sref.keep_tail,
            "tail_guard_enabled": cfg.v5_sref.tail_guard_enabled,
        },
        "pdd_settings": {
            "codec_decoder": cfg.v5_pdd4_gpu.codec_decoder,
            "codec_decoder_choices": ["w384-48k", "w768-48k", "original"],
            "strip_outer_brackets": cfg.v5_pdd4_gpu.strip_outer_brackets,
            "auto_clean_ref_wav": cfg.v5_pdd4_gpu.auto_clean_ref_wav,
            "auto_split_multi_sentence": cfg.v5_pdd4_gpu.auto_split_multi_sentence,
            "default_duration_scale": cfg.v5_pdd4_gpu.default_duration_scale,
            "tail_guard_enabled": cfg.v5_pdd4_gpu.tail_guard_enabled,
        },
        "pytorch_settings": {
            **cfg.v5_pytorch.model_dump(mode="json"),
            "catalog": export_pytorch_catalog(),
        },
    }


@app.post("/api/batch/browse-folder")
async def api_batch_browse_folder(body: BatchBrowseFolderBody) -> dict[str, Any]:
    cfg = load_config()
    try:
        kwargs: dict[str, Any] = {
            "initial_dir": body.initial_dir,
            "recent_projects": cfg.recent_projects,
        }
        if body.title and body.title.strip():
            kwargs["title"] = body.title.strip()
        return await asyncio.to_thread(browse_folder_dialog, **kwargs)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/batch/browse-file")
async def api_batch_browse_file(body: BatchBrowseFileBody) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(
            browse_file_dialog,
            initial_path=body.initial_path,
            project_dir=body.project_dir,
            engine=body.engine,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/batch/project/load")
def api_batch_project_load(body: BatchProjectLoadBody) -> dict[str, Any]:
    try:
        project_dir = resolve_project_dir(body.project_dir)
        summary = load_project_summary(project_dir)
        recent = record_recent_project(str(project_dir))
        summary["recent_projects"] = recent
        summary["ffmpeg_available"] = bool(find_ffmpeg())
        return summary
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/batch/project/cast")
def api_batch_project_cast(body: BatchCastSaveBody) -> dict[str, Any]:
    try:
        project_dir = resolve_project_dir(body.project_dir)
        saved = save_cast(project_dir, body.characters, voice_stable=body.voice_stable)
        assigned_count = sum(
            1 for v in saved["characters"].values() if is_cast_entry_assigned(v)
        )
        ref_wav_warnings: dict[str, dict[str, Any]] = {}
        for cid, entry in saved["characters"].items():
            warn = inspect_cast_ref_wav_warning(entry, project_dir)
            if warn:
                ref_wav_warnings[cid] = warn
        return {
            "saved": True,
            "cast_file": str(project_dir / "koe_seed_cast.json"),
            "updated_at": saved.get("updated_at"),
            "voice_stable": saved.get("voice_stable"),
            "assigned_characters": assigned_count,
            "characters": saved["characters"],
            "ref_wav_warnings": ref_wav_warnings,
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/batch/project/inherit-sources")
def api_batch_project_inherit_sources(exclude_dir: str = Query(default="")) -> dict[str, Any]:
    cfg = load_config()
    sources = list_inherit_source_candidates(
        exclude_dir.strip() or None,
        cfg.recent_projects,
    )
    return {"sources": sources}


@app.post("/api/batch/project/inherit-preview")
def api_batch_project_inherit_preview(body: BatchProjectInheritPreviewBody) -> dict[str, Any]:
    try:
        target_dir = resolve_project_dir(body.project_dir)
        source_dir = resolve_project_dir(body.source_project_dir)
        return build_inherit_preview(
            target_dir,
            source_dir,
            max_candidates=body.max_candidates,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/batch/project/inherit-apply")
def api_batch_project_inherit_apply(body: BatchProjectInheritApplyBody) -> dict[str, Any]:
    try:
        target_dir = resolve_project_dir(body.project_dir)
        source_dir = resolve_project_dir(body.source_project_dir)
        approvals = [
            {
                "target_character_id": item.target_character_id,
                "source_character_id": item.source_character_id,
            }
            for item in body.approvals
        ]
        return apply_inherit_cast(target_dir, source_dir, approvals)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/batch/sref-bands")
def api_batch_sref_bands() -> dict[str, Any]:
    engines: dict[str, Any] = {}
    for eng in ("v4.1-sref", "v5-sref", "v5-pytorch"):
        if eng == "v5-pytorch":
            npz_ok = (SREF_V5_WEIGHTS_DIR / "P2_gmm.npz").is_file()
            try:
                gguf_ok = resolve_gguf_path_for_engine("v5-sref").is_file()
            except Exception:
                gguf_ok = False
            available = npz_ok or gguf_ok
        else:
            try:
                gguf = resolve_gguf_path_for_engine(eng)
                available = gguf.is_file()
            except Exception:
                available = False
        engines[eng] = {
            "available": available,
            "bands": {g: list(bs) for g, bs in GENDER_BANDS[eng].items()},
            "measured_f0_hz": MEASURED_BAND_F0_HZ.get(eng, {}),
        }
    return {
        "default_temperature": DEFAULT_GACHA_TEMPERATURE,
        "min_temperature": MIN_GACHA_TEMPERATURE,
        "max_temperature": MAX_GACHA_TEMPERATURE,
        "engines": engines,
    }


@app.post("/api/batch/sref/assign-bulk")
def api_batch_sref_assign_bulk(body: BatchSrefBulkAssignBody) -> dict[str, Any]:
    try:
        temp = clamp_gacha_temperature(body.temperature)
        targets = [{"character_id": t.character_id, "gender": t.gender} for t in body.targets]
        assignments = pick_diverse_srefs_bulk(
            engine=body.engine,
            targets=targets,
            temperature=temp,
            existing_srefs=body.existing_srefs,
        )
        return {
            "engine": body.engine,
            "temperature": temp,
            "assignments": assignments,
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/batch/sref/gacha-one")
def api_batch_sref_gacha_one(body: BatchSrefGachaOneBody) -> dict[str, Any]:
    try:
        if body.mode == "contrast":
            return pick_diverse_contrast_sref(
                engine=body.engine,
                gender=body.gender,
                temperature=body.temperature,
                existing_srefs=body.existing_srefs,
                exclude_srefs=body.exclude_srefs,
            )
        return pick_diverse_sref(
            engine=body.engine,
            gender=body.gender,
            temperature=body.temperature,
            existing_srefs=body.existing_srefs,
            exclude_srefs=body.exclude_srefs,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/sref/inspect")
def api_sref_inspect(body: SrefInspectBody) -> dict[str, Any]:
    try:
        return inspect_sref_latent(body.sref, engine=body.engine)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/sref/pick-seed")
def api_sref_pick_seed(body: SrefPickSeedBody) -> dict[str, Any]:
    try:
        return pick_band_sref_seed(
            engine=body.engine,
            band=body.band,
            temperature=body.temperature,
            exclude_seeds=body.exclude_seeds,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/batch/preview-line")
async def api_batch_preview_line(body: BatchPreviewLineBody) -> dict[str, Any]:
    try:
        project_dir = resolve_project_dir(body.project_dir)
        req = resolve_cast_to_request(
            body.cast,
            text=body.text,
            project_dir=project_dir,
            output_path=None,
            line_type=body.line_type,
        )
        if body.voice_stable is not None:
            req.params["voice_stable"] = bool(body.voice_stable)
        res = await asyncio.to_thread(engine_manager.generate, req)
        return {
            "character_id": body.character_id,
            "line_id": body.line_id,
            "generation_id": res.generation_id,
            "engine": res.engine,
            "model_id": res.model_id,
            "audio_url": f"/api/temp/{res.generation_id}.wav",
            "sample_rate": res.sample_rate,
            "duration_sec": res.duration_sec,
            "elapsed_sec": res.elapsed_sec,
            "used_params": res.used_params,
            "sref": req.sref,
            "voice_caption": req.voice_caption,
            "style_caption": req.style_caption,
            "text": req.text,
            "ref_kind": req.ref_kind,
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/batch/jobs/start")
def api_batch_jobs_start(body: BatchJobStartBody) -> dict[str, Any]:
    try:
        return batch_manager.start_job(
            body.project_dir,
            mode=body.mode,
            start_line=body.start_line,
            end_line=body.end_line,
            character_ids=body.character_ids,
            skip_existing=body.skip_existing,
            overwrite=body.overwrite,
        )
    except JobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/batch/jobs/cancel")
def api_batch_jobs_cancel() -> dict[str, Any]:
    return batch_manager.cancel()


@app.get("/api/batch/jobs/status")
def api_batch_jobs_status() -> dict[str, Any]:
    return batch_manager.snapshot()


@app.get("/api/batch/jobs/events")
async def api_batch_jobs_events(request: Request):
    async def event_stream():
        snap = batch_manager.snapshot()
        last_ver = snap.get("version", 0)
        yield f"data: {json.dumps(snap, ensure_ascii=False)}\n\n"
        while True:
            if await request.is_disconnected():
                break
            snap = await asyncio.to_thread(batch_manager.wait_for_update, last_ver, 1.0)
            last_ver = snap.get("version", last_ver)
            yield f"data: {json.dumps(snap, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/batch/merge")
async def api_batch_merge(body: BatchMergeBody) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(
            merge_project_audio,
            body.project_dir,
            scope=body.scope,
            start_line=body.start_line,
            end_line=body.end_line,
            silence_sec=body.silence_sec,
            output_format=body.output_format,
            split_by_source_file=body.split_by_source_file,
            filename_prefix=body.filename_prefix,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/batch/merged-file")
def api_batch_merged_file(
    project_dir: str = Query(...),
    filename: str = Query(...),
    download: bool = Query(default=False),
):
    try:
        pdir = resolve_project_dir(project_dir)
        _, _, merged_dir, _ = output_paths(pdir)
        clean_name = Path(filename).name
        if not clean_name or clean_name != filename or clean_name in (".", ".."):
            raise ValueError("不正なファイル名です。")
        merged_root = merged_dir.resolve()
        target = (merged_root / clean_name).resolve()
        target.relative_to(merged_root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if not target.is_file():
        raise HTTPException(status_code=404, detail="結合済みファイルが見つかりません。")

    suffix = target.suffix.lower()
    media_type = "audio/mp4" if suffix == ".m4a" else "audio/wav"
    headers = {}
    if download:
        encoded = quote(target.name, safe="")
        headers["Content-Disposition"] = (
            f"attachment; filename=\"merged{suffix}\"; filename*=UTF-8''{encoded}"
        )
    return FileResponse(target, media_type=media_type, headers=headers)


if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


def _bind_available_socket(host: str, preferred_port: int) -> tuple[socket.socket, int]:
    for port in range(preferred_port, preferred_port + 100):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind((host, port))
            return sock, port
        except OSError:
            sock.close()
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind((host, 0))
    return sock, int(sock.getsockname()[1])


def main() -> None:
    os.environ["HF_HOME"] = str(HF_CACHE_DIR)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
    lock = acquire_single_instance_lock(ROOT_DIR, TEMP_DIR / ".koe-seed.instance.json")
    if not lock.acquired:
        existing = lock.read_existing_info()
        print("=" * 60, flush=True)
        print("  koe-seed はすでに起動しています（二重起動を防止しました）。", flush=True)
        if existing:
            print(f"  PID        : {existing.get('pid', '-')}", flush=True)
            print(f"  Access URL : {existing.get('url', '-')}", flush=True)
        print("  すでに開いているブラウザ、または上記の URL をご利用ください。", flush=True)
        print("=" * 60, flush=True)
        sys.exit(2)

    try:
        cfg = load_config()
        sock, port = _bind_available_socket(cfg.host, cfg.port)
        sock.close()
        url = f"http://{cfg.host}:{port}"
        lock.write_info(url=url, host=cfg.host, port=port)
        print("=" * 60, flush=True)
        print("  koe-seed (Irodori-TTS Voice Studio & Catalog)", flush=True)
        print(f"  Access URL : {url}", flush=True)
        if port != cfg.port:
            print(f"  (Port {cfg.port} was busy; switched automatically to {port})", flush=True)
        print("  Browser auto-open is DISABLED. Open the URL manually.", flush=True)
        print("=" * 60, flush=True)
        uvicorn.run(app, host=cfg.host, port=port, log_level="info")
    finally:
        lock.release()


if __name__ == "__main__":
    main()
