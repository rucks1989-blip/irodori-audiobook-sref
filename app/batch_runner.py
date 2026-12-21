from __future__ import annotations

import inspect
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from .batch_project import (
    is_cast_entry_assigned,
    is_valid_wav_file,
    line_wav_path,
    load_batch_errors,
    load_batch_warnings,
    load_or_init_cast,
    load_raw_characters,
    load_raw_lines,
    output_paths,
    resolve_cast_to_request,
    resolve_project_dir,
    save_batch_errors,
    save_batch_warnings,
)
from .config import load_config
from .engines.manager import EngineManager
from .engines.pytorch_engine import pytorch_group_key_for_cast
from .engines.registry import all_engine_specs


class JobConflictError(RuntimeError):
    """Raised when attempting to start a batch job while another is running."""


class BatchJobManager:
    """Executes audiobook line generation jobs in engine-grouped order with safe cancel."""

    def __init__(self, engine_manager: EngineManager) -> None:
        self._engine_manager = engine_manager
        self._lock = threading.Lock()
        self._update_cond = threading.Condition(self._lock)
        self._cancel_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._version: int = 0
        self._state: dict[str, Any] = self._idle_state()

    @staticmethod
    def _idle_state() -> dict[str, Any]:
        return {
            "job_id": None,
            "status": "idle",  # idle | running | cancelling | completed | cancelled | failed
            "project_dir": None,
            "mode": None,
            "total": 0,
            "completed": 0,
            "error_count": 0,
            "skipped_existing": 0,
            "skipped_unassigned": 0,
            "unassigned_speakers": [],
            "current_line_id": None,
            "current_line_index": None,
            "current_speaker_id": None,
            "current_speaker_name": None,
            "current_engine": None,
            "current_text_preview": None,
            "started_at": None,
            "finished_at": None,
            "elapsed_sec": 0.0,
            "errors": [],
            "tail_retry_lines": 0,
            "tail_retry_attempts": 0,
            "warning_count": 0,
            "warnings": [],
            "last_line_elapsed_sec": None,
            "last_line_duration_sec": None,
            "engine_timings": {},
            "last_message": "",
            "_started_mono": None,
        }

    def _bump_locked(self) -> None:
        self._version += 1
        self._update_cond.notify_all()

    def _snapshot_locked(self) -> dict[str, Any]:
        out = {k: v for k, v in self._state.items() if not k.startswith("_")}
        mono = self._state.get("_started_mono")
        if mono is not None and out["status"] in ("running", "cancelling"):
            out["elapsed_sec"] = round(time.perf_counter() - mono, 2)
        out["version"] = self._version
        return out

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()

    def wait_for_update(self, last_version: int, timeout: float = 1.0) -> dict[str, Any]:
        with self._update_cond:
            if self._version == last_version:
                self._update_cond.wait(timeout=timeout)
            return self._snapshot_locked()

    def start_job(
        self,
        project_dir_raw: str,
        *,
        mode: Literal["range", "characters", "all", "retry_errors"] = "all",
        start_line: int | None = None,
        end_line: int | None = None,
        character_ids: list[str] | None = None,
        skip_existing: bool = True,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        project_dir = resolve_project_dir(project_dir_raw)
        _, raw_chars = load_raw_characters(project_dir)
        _, raw_lines = load_raw_lines(project_dir)
        if not raw_lines:
            raise ValueError("lines.json に生成対象の行がありません。")

        _, lines_dir, _, _ = output_paths(project_dir)
        lines_dir.mkdir(parents=True, exist_ok=True)

        char_names: dict[str, str] = {}
        for ch in raw_chars:
            cid = str(ch.get("character_id") or "").strip()
            if cid:
                char_names[cid] = str(ch.get("display_name") or cid)

        cast_doc = load_or_init_cast(project_dir, raw_chars)
        cast_chars: dict[str, dict[str, Any]] = cast_doc["characters"]
        voice_stable_cfg = (
            cast_doc.get("voice_stable")
            if isinstance(cast_doc.get("voice_stable"), dict)
            else {"narration": False, "dialogue": False}
        )
        existing_errors_list = load_batch_errors(project_dir)
        existing_error_ids = {str(e.get("line_id") or "") for e in existing_errors_list if e.get("line_id")}
        existing_warnings_list = load_batch_warnings(project_dir)

        # Select target lines in original lines.json order
        selected_indices: list[int] = []
        total_lines = len(raw_lines)
        if mode == "range":
            s = max(1, int(start_line or 1))
            e = min(total_lines, int(end_line or total_lines))
            if s > e:
                raise ValueError(f"開始行（{s}）は終了行（{e}）以下を指定してください。")
            selected_indices = list(range(s - 1, e))
        elif mode == "characters":
            target_set = {str(cid).strip() for cid in (character_ids or []) if str(cid).strip()}
            if not target_set:
                raise ValueError("キャラ別生成では対象キャラを1人以上チェックしてください。")
            for i, line in enumerate(raw_lines):
                sid = str(line.get("speaker_id") or "").strip() or "narrator"
                if sid in target_set:
                    selected_indices.append(i)
        elif mode == "retry_errors":
            if not existing_error_ids:
                raise ValueError("再試行対象の失敗行（batch_errors.json）はありません。")
            for i, line in enumerate(raw_lines):
                lid = str(line.get("line_id") or "").strip()
                if lid and lid in existing_error_ids:
                    selected_indices.append(i)
        else:  # "all"
            selected_indices = list(range(total_lines))

        if not selected_indices:
            raise ValueError("指定条件に一致する行がありません。")

        effective_skip = bool(skip_existing) and not bool(overwrite)
        if mode == "retry_errors":
            effective_skip = False

        skipped_existing = 0
        skipped_unassigned = 0
        unassigned_speakers: set[str] = set()
        queues_by_engine: dict[str, list[dict[str, Any]]] = {
            spec.engine_id: [] for spec in sorted(all_engine_specs(), key=lambda s: s.batch_order)
        }

        for idx in selected_indices:
            line = raw_lines[idx]
            lid = str(line.get("line_id") or "").strip()
            if not lid:
                continue
            text = str(line.get("text") or "").strip()
            if not text:
                continue
            sid = str(line.get("speaker_id") or "").strip() or "narrator"
            sname = char_names.get(sid) or str(line.get("speaker_name") or "").strip() or sid
            cast_entry = cast_chars.get(sid)

            if not is_cast_entry_assigned(cast_entry):
                skipped_unassigned += 1
                unassigned_speakers.add(sid)
                continue

            out_wav = line_wav_path(lines_dir, lid)
            if effective_skip and is_valid_wav_file(out_wav):
                skipped_existing += 1
                continue

            assert cast_entry is not None
            raw_type = str(line.get("type") or "").strip().lower()
            line_type = (
                raw_type
                if raw_type in ("narration", "dialogue")
                else ("narration" if sid == "narrator" else "dialogue")
            )
            task = {
                "line_index": idx + 1,
                "line_id": lid,
                "speaker_id": sid,
                "speaker_name": sname,
                "line_type": line_type,
                "voice_stable": bool(
                    voice_stable_cfg.get("narration", False)
                    if line_type == "narration"
                    else voice_stable_cfg.get("dialogue", False)
                ),
                "engine": cast_entry["engine"],
                "text": text,
                "cast": cast_entry,
                "output_wav": out_wav,
            }
            queues_by_engine.setdefault(cast_entry["engine"], []).append(task)

        ordered_queue: list[dict[str, Any]] = []
        engine_summary_parts: list[str] = []
        app_cfg = load_config()
        for eid, q_items in queues_by_engine.items():
            if q_items:
                if eid == "v5-pytorch":
                    q_items.sort(
                        key=lambda t: pytorch_group_key_for_cast(app_cfg, t.get("cast"))
                    )
                ordered_queue.extend(q_items)
                engine_summary_parts.append(f"{eid} {len(q_items)}件")
        if not ordered_queue and skipped_existing == 0:
            raise ValueError(
                "対象範囲に声割当済みの有効な行がありません。キャスティング一覧で声を割り当ててください。"
            )

        with self._lock:
            if self._state["status"] in ("running", "cancelling"):
                raise JobConflictError("現在別のバッチ生成ジョブが実行中です。")

            self._cancel_event.clear()
            now_iso = datetime.now(timezone.utc).astimezone().isoformat()
            job_id = uuid.uuid4().hex[:12]

            if not ordered_queue:
                self._state = {
                    **self._idle_state(),
                    "job_id": job_id,
                    "status": "completed",
                    "project_dir": str(project_dir),
                    "mode": mode,
                    "total": 0,
                    "completed": 0,
                    "error_count": 0,
                    "skipped_existing": skipped_existing,
                    "skipped_unassigned": skipped_unassigned,
                    "unassigned_speakers": sorted(unassigned_speakers),
                    "started_at": now_iso,
                    "finished_at": now_iso,
                    "elapsed_sec": 0.0,
                    "errors": existing_errors_list,
                    "warning_count": len(existing_warnings_list),
                    "warnings": existing_warnings_list,
                    "last_message": f"すべて生成済みのためスキップしました（{skipped_existing}件）。",
                }
                self._bump_locked()
                return self._snapshot_locked()

            self._state = {
                **self._idle_state(),
                "job_id": job_id,
                "status": "running",
                "project_dir": str(project_dir),
                "mode": mode,
                "total": len(ordered_queue),
                "completed": 0,
                "error_count": 0,
                "skipped_existing": skipped_existing,
                "skipped_unassigned": skipped_unassigned,
                "unassigned_speakers": sorted(unassigned_speakers),
                "started_at": now_iso,
                "errors": [],
                "warning_count": len(existing_warnings_list),
                "warnings": list(existing_warnings_list),
                "last_message": (
                    f"開始: 生成対象 {len(ordered_queue)}件"
                    f"（{' → '.join(engine_summary_parts)}）"
                ),
                "_started_mono": time.perf_counter(),
            }
            self._bump_locked()

            worker = threading.Thread(
                target=self._run_job,
                args=(job_id, project_dir, ordered_queue, existing_errors_list, existing_warnings_list),
                daemon=True,
            )
            self._worker = worker
            worker.start()
            return self._snapshot_locked()

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            if self._state["status"] == "running":
                self._cancel_event.set()
                self._state["status"] = "cancelling"
                self._state["last_message"] = "停止要求を受け付けました。現在処理中の1行完了後に安全停止します..."
                self._bump_locked()
            return self._snapshot_locked()

    def _run_job(
        self,
        job_id: str,
        project_dir: Path,
        ordered_queue: list[dict[str, Any]],
        initial_errors: list[dict[str, Any]],
        initial_warnings: list[dict[str, Any]],
    ) -> None:
        sha256_cache: dict[tuple[str, int, int], str] = {}
        errors_by_id: dict[str, dict[str, Any]] = {
            str(e["line_id"]): e for e in initial_errors if e.get("line_id")
        }
        warnings_by_id: dict[str, dict[str, Any]] = {
            str(w["line_id"]): w for w in initial_warnings if w.get("line_id")
        }
        job_errors: list[dict[str, Any]] = []
        cancelled = False

        try:
            for task in ordered_queue:
                if self._cancel_event.is_set():
                    cancelled = True
                    break

                lid = task["line_id"]
                with self._lock:
                    if self._state.get("job_id") != job_id:
                        return
                    self._state["current_line_id"] = lid
                    self._state["current_line_index"] = task["line_index"]
                    self._state["current_speaker_id"] = task["speaker_id"]
                    self._state["current_speaker_name"] = task["speaker_name"]
                    self._state["current_engine"] = task["engine"]
                    preview = task["text"]
                    self._state["current_text_preview"] = (
                        preview[:48] + "..." if len(preview) > 48 else preview
                    )
                    self._bump_locked()

                try:
                    req = resolve_cast_to_request(
                        task["cast"],
                        text=task["text"],
                        project_dir=project_dir,
                        output_path=str(task["output_wav"]),
                        line_type=task.get("line_type"),
                        sha256_cache=sha256_cache,
                    )
                    if task.get("voice_stable"):
                        req.params["voice_stable"] = True

                    def _on_gen_status(msg: str) -> None:
                        with self._lock:
                            if self._state.get("job_id") == job_id:
                                self._state["last_message"] = (
                                    f"[{lid}] {task['speaker_name']}: {msg}"
                                )
                                self._bump_locked()

                    gen_fn = self._engine_manager.generate
                    try:
                        supports_on_status = "on_status" in inspect.signature(gen_fn).parameters
                    except (TypeError, ValueError):
                        supports_on_status = False
                    if supports_on_status:
                        res = gen_fn(req, on_status=_on_gen_status)
                    else:
                        res = gen_fn(req)
                    up = res.used_params or {}
                    retries = int(up.get("tail_retry_count") or 0)
                    suspect = bool(up.get("tail_cut_suspect"))
                    long_dialogue_split = bool(up.get("long_dialogue_split"))

                    if suspect or long_dialogue_split:
                        reasons: list[str] = []
                        if suspect:
                            reasons.append("リトライ後も末尾50msの音圧が高く語尾切れ疑いが残存しています")
                        if long_dialogue_split:
                            char_cnt = up.get("long_dialogue_char_count") or len(task["text"])
                            seg_cnt = up.get("sentence_count") or 1
                            reasons.append(
                                f"120文字超えの長台詞（{char_cnt}文字）のため安全対策として{seg_cnt}分割しました"
                            )
                        warn_record = {
                            "line_id": lid,
                            "line_index": task["line_index"],
                            "speaker_id": task["speaker_id"],
                            "speaker_name": task["speaker_name"],
                            "engine": task["engine"],
                            "text_preview": task["text"][:80],
                            "warning_type": (
                                "tail_cut_and_long_dialogue_split"
                                if (suspect and long_dialogue_split)
                                else ("tail_cut" if suspect else "long_dialogue_split")
                            ),
                            "tail_retry_count": retries,
                            "tail_last_50ms_db": up.get("tail_last_50ms_db"),
                            "tail_utterance_median_db": up.get("tail_utterance_median_db"),
                            "long_dialogue_split": long_dialogue_split,
                            "long_dialogue_char_count": up.get("long_dialogue_char_count"),
                            "sentence_count": up.get("sentence_count"),
                            "reason": " / ".join(reasons),
                            "timestamp": datetime.now(timezone.utc).astimezone().isoformat(),
                        }
                        warnings_by_id[lid] = warn_record
                        try:
                            save_batch_warnings(project_dir, list(warnings_by_id.values()))
                        except Exception:
                            pass
                    elif lid in warnings_by_id:
                        warnings_by_id.pop(lid, None)
                        try:
                            save_batch_warnings(project_dir, list(warnings_by_id.values()))
                        except Exception:
                            pass

                    with self._lock:
                        self._state["completed"] += 1
                        self._state["last_line_elapsed_sec"] = round(float(res.elapsed_sec), 3)
                        self._state["last_line_duration_sec"] = round(float(res.duration_sec), 3)
                        timings = self._state.setdefault("engine_timings", {})
                        eid = str(task["engine"])
                        t_entry = timings.get(eid) or {
                            "count": 0,
                            "total_elapsed_sec": 0.0,
                            "total_audio_sec": 0.0,
                            "avg_sec_per_line": 0.0,
                            "rtfx": 0.0,
                        }
                        t_entry["count"] = int(t_entry["count"]) + 1
                        t_entry["total_elapsed_sec"] = round(
                            float(t_entry["total_elapsed_sec"]) + float(res.elapsed_sec), 3
                        )
                        t_entry["total_audio_sec"] = round(
                            float(t_entry["total_audio_sec"]) + float(res.duration_sec), 3
                        )
                        t_entry["avg_sec_per_line"] = round(
                            t_entry["total_elapsed_sec"] / max(1, int(t_entry["count"])), 3
                        )
                        t_entry["rtfx"] = (
                            round(t_entry["total_audio_sec"] / t_entry["total_elapsed_sec"], 2)
                            if t_entry["total_elapsed_sec"] > 0
                            else 0.0
                        )
                        timings[eid] = t_entry
                        if retries > 0:
                            self._state["tail_retry_lines"] += 1
                            self._state["tail_retry_attempts"] += retries
                        self._state["warning_count"] = len(warnings_by_id)
                        self._state["warnings"] = list(warnings_by_id.values())
                    dec_note = f"/{up['codec_decoder']}" if up.get("codec_decoder") else ""
                    rtfx_val = round(res.duration_sec / res.elapsed_sec, 2) if res.elapsed_sec > 0 else 0.0
                    print(
                        f"[batch] {lid} ({task['engine']}{dec_note}) "
                        f"audio={res.duration_sec:.2f}s elapsed={res.elapsed_sec:.2f}s rtfx={rtfx_val:.2f}x",
                        flush=True,
                    )
                    if lid in errors_by_id:
                        errors_by_id.pop(lid, None)
                        save_batch_errors(project_dir, list(errors_by_id.values()))
                except Exception as exc:
                    err_record = {
                        "line_id": lid,
                        "line_index": task["line_index"],
                        "speaker_id": task["speaker_id"],
                        "speaker_name": task["speaker_name"],
                        "engine": task["engine"],
                        "text_preview": task["text"][:80],
                        "error": str(exc),
                        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(),
                    }
                    errors_by_id[lid] = err_record
                    job_errors.append(err_record)
                    try:
                        save_batch_errors(project_dir, list(errors_by_id.values()))
                    except Exception:
                        pass
                    with self._lock:
                        self._state["error_count"] += 1
                        self._state["errors"] = list(job_errors)
                        self._bump_locked()

                if self._cancel_event.is_set():
                    cancelled = True
                    break
        finally:
            with self._lock:
                if self._state.get("job_id") == job_id:
                    mono = self._state.get("_started_mono")
                    elapsed = round(time.perf_counter() - mono, 2) if mono is not None else 0.0
                    self._state["elapsed_sec"] = elapsed
                    self._state["_started_mono"] = None
                    self._state["finished_at"] = datetime.now(timezone.utc).astimezone().isoformat()
                    self._state["current_line_id"] = None
                    self._state["current_line_index"] = None
                    self._state["current_speaker_id"] = None
                    self._state["current_speaker_name"] = None
                    self._state["current_engine"] = None
                    self._state["current_text_preview"] = None
                    self._state["status"] = "cancelled" if cancelled else "completed"
                    retry_note = (
                        f" / 語尾リトライ {self._state['tail_retry_lines']}行"
                        if self._state.get("tail_retry_lines")
                        else ""
                    )
                    warn_note = (
                        f" / 語尾注意 {self._state['warning_count']}行"
                        if self._state.get("warning_count")
                        else ""
                    )
                    timings = self._state.get("engine_timings") or {}
                    timing_parts = [
                        f"{eid}: 平均{t['avg_sec_per_line']:.2f}s (RTFx {t['rtfx']:.1f}x)"
                        for eid, t in timings.items()
                        if t.get("count")
                    ]
                    timing_note = f" / {' | '.join(timing_parts)}" if timing_parts else ""
                    if cancelled:
                        self._state["last_message"] = (
                            f"安全停止しました（完了 {self._state['completed']}件 / 失敗 {self._state['error_count']}件{retry_note}{warn_note}{timing_note}）。"
                        )
                    else:
                        self._state["last_message"] = (
                            f"バッチ生成完了（完了 {self._state['completed']}件 / 失敗 {self._state['error_count']}件{retry_note}{warn_note}{timing_note}）。"
                        )
                    self._bump_locked()
