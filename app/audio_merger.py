from __future__ import annotations

import math
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .batch_project import (
    is_valid_wav_file,
    line_wav_path,
    load_or_init_cast,
    load_raw_characters,
    load_raw_lines,
    output_paths,
    resolve_project_dir,
)
from .library_store import safe_filename

DEFAULT_MAX_WAV_PART_BYTES = int(3.8 * 1024 * 1024 * 1024)  # 3.8 GiB
WAV_HEADER_OVERHEAD_BYTES = 128


def find_ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


def _build_atempo_filter(speed: float) -> str:
    """Build an ffmpeg atempo filter chain supporting any speed in [0.5, 2.0] and beyond."""
    val = float(speed)
    filters: list[str] = []
    while val > 2.0:
        filters.append("atempo=2.0")
        val /= 2.0
    while val < 0.5:
        filters.append("atempo=0.5")
        val /= 0.5
    filters.append(f"atempo={val:.6f}")
    return ",".join(filters)


def _read_line_audio(
    wav_path: Path,
    *,
    target_sr: int,
    target_ch: int,
    speed: float,
    ffmpeg_bin: str | None,
) -> np.ndarray:
    if abs(speed - 1.0) > 1e-3:
        if not ffmpeg_bin:
            raise RuntimeError(
                "キャラ別再生速度倍率（1.0x 以外）を適用するには ffmpeg が必要です。"
            )
        cmd = [
            ffmpeg_bin,
            "-v",
            "error",
            "-i",
            str(wav_path),
            "-filter:a",
            _build_atempo_filter(speed),
            "-ar",
            str(target_sr),
            "-ac",
            str(target_ch),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "pipe:1",
        ]
        res = subprocess.run(cmd, capture_output=True, check=False)
        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg 速度変更に失敗しました ({wav_path.name}): {err}")
        arr = np.frombuffer(res.stdout, dtype=np.float32)
        if arr.size == 0:
            return np.zeros((0, target_ch), dtype=np.float32)
        frames = arr.size // target_ch
        arr = arr[: frames * target_ch].reshape((frames, target_ch))
        return np.clip(arr, -1.0, 1.0)

    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if data.shape[0] == 0:
        return np.zeros((0, target_ch), dtype=np.float32)

    if data.shape[1] != target_ch:
        if target_ch == 1:
            data = np.mean(data, axis=1, keepdims=True, dtype=np.float32)
        elif data.shape[1] == 1:
            data = np.repeat(data, target_ch, axis=1)
        elif data.shape[1] > target_ch:
            data = data[:, :target_ch]
        else:
            pad = np.repeat(data[:, -1:], target_ch - data.shape[1], axis=1)
            data = np.concatenate([data, pad], axis=1)

    if sr != target_sr and sr > 0:
        g = math.gcd(int(sr), int(target_sr))
        up = int(target_sr) // g
        down = int(sr) // g
        data = resample_poly(data, up, down, axis=0).astype(np.float32, copy=False)

    return np.clip(data, -1.0, 1.0)


def _group_lines_by_source_file(
    entries: list[dict[str, Any]],
) -> list[tuple[str, str, list[dict[str, Any]]]]:
    """Group contiguous runs of lines with the same source_file."""
    groups: list[tuple[str, str, list[dict[str, Any]]]] = []
    for item in entries:
        sf_name = str(item.get("source_file") or "").strip()
        if not groups or groups[-1][0] != sf_name:
            groups.append((sf_name, "", [item]))
        else:
            groups[-1][2].append(item)

    result: list[tuple[str, str, list[dict[str, Any]]]] = []
    for idx, (sf_name, _, grp_items) in enumerate(groups, start=1):
        stem_src = Path(sf_name).stem if sf_name else "unknown"
        slug = f"ch{idx:02d}_{safe_filename(stem_src)}"
        result.append((sf_name, slug, grp_items))
    return result


def _encode_m4a(
    wav_parts: list[Path],
    out_m4a: Path,
    ffmpeg_bin: str,
) -> None:
    tmp_m4a = out_m4a.with_name(f".{out_m4a.stem}.{uuid.uuid4().hex[:8]}.tmp.m4a")
    concat_list_path: Path | None = None
    try:
        if len(wav_parts) == 1:
            cmd = [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                str(wav_parts[0]),
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(tmp_m4a),
            ]
        else:
            concat_list_path = out_m4a.with_name(f".concat_{uuid.uuid4().hex[:8]}.txt")
            lines = []
            for wp in wav_parts:
                escaped = str(wp.resolve()).replace("'", "'\\''")
                lines.append(f"file '{escaped}'")
            concat_list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            cmd = [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list_path),
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(tmp_m4a),
            ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg M4A 変換に失敗しました: {res.stderr.strip()}")
        tmp_m4a.replace(out_m4a)
    except Exception:
        tmp_m4a.unlink(missing_ok=True)
        raise
    finally:
        if concat_list_path is not None:
            concat_list_path.unlink(missing_ok=True)


def merge_project_audio(
    project_dir_raw: str,
    *,
    scope: Literal["all", "range"] = "all",
    start_line: int | None = None,
    end_line: int | None = None,
    silence_sec: float = 0.35,
    output_format: Literal["wav", "m4a", "both"] = "wav",
    split_by_source_file: bool = False,
    filename_prefix: str = "merged",
    max_part_bytes: int = DEFAULT_MAX_WAV_PART_BYTES,
) -> dict[str, Any]:
    project_dir = resolve_project_dir(project_dir_raw)
    _, raw_chars = load_raw_characters(project_dir)
    _, raw_lines = load_raw_lines(project_dir)
    if not raw_lines:
        raise ValueError("lines.json に行がありません。")

    cast_doc = load_or_init_cast(project_dir, raw_chars)
    cast_chars = cast_doc["characters"]
    _, lines_dir, merged_dir, _ = output_paths(project_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = find_ffmpeg()
    if output_format in ("m4a", "both") and not ffmpeg_bin:
        raise RuntimeError("M4A 出力には ffmpeg が必要ですが、見つかりませんでした。")

    total_lines = len(raw_lines)
    if scope == "range":
        s = max(1, int(start_line or 1))
        e = min(total_lines, int(end_line or total_lines))
        if s > e:
            raise ValueError(f"開始行（{s}）は終了行（{e}）以下を指定してください。")
        scoped_lines = raw_lines[s - 1 : e]
    else:
        scoped_lines = raw_lines

    clean_prefix = safe_filename(filename_prefix or "merged")
    silence_sec = max(0.0, min(10.0, float(silence_sec)))
    max_part_bytes = max(4096, int(max_part_bytes))

    # Collect existing WAV entries in exact lines.json order
    available_entries: list[dict[str, Any]] = []
    missing_lines: list[str] = []
    first_wav_info: sf.Info | None = None

    for line in scoped_lines:
        lid = str(line.get("line_id") or "").strip()
        if not lid:
            continue
        try:
            wpath = line_wav_path(lines_dir, lid)
        except ValueError:
            missing_lines.append(lid)
            continue
        if not is_valid_wav_file(wpath):
            missing_lines.append(lid)
            continue
        if first_wav_info is None:
            first_wav_info = sf.info(str(wpath))
        sid = str(line.get("speaker_id") or "").strip() or "narrator"
        speed = float((cast_chars.get(sid) or {}).get("playback_speed") or 1.0)
        available_entries.append(
            {
                "line_id": lid,
                "speaker_id": sid,
                "source_file": line.get("source_file"),
                "wav_path": wpath,
                "speed": speed,
            }
        )

    if not available_entries or first_wav_info is None:
        raise ValueError("結合可能な生成済み WAV ファイルが対象範囲内にありません。")

    target_sr = int(first_wav_info.samplerate) if first_wav_info.samplerate > 0 else 48000
    target_ch = int(first_wav_info.channels) if first_wav_info.channels > 0 else 1
    bytes_per_frame = target_ch * 2  # PCM_16
    silence_frames = int(round(silence_sec * target_sr))
    silence_chunk = (
        np.zeros((silence_frames, target_ch), dtype=np.float32) if silence_frames > 0 else None
    )

    if split_by_source_file:
        unit_groups = [
            (sf_name, f"{clean_prefix}_{slug}", grp_entries)
            for sf_name, slug, grp_entries in _group_lines_by_source_file(available_entries)
        ]
    else:
        unit_groups = [("", clean_prefix, available_entries)]

    output_files: list[dict[str, Any]] = []
    total_merged_lines = 0
    speed_adjusted_lines = 0

    for chapter_name, base_name, grp_entries in unit_groups:
        wav_parts: list[dict[str, Any]] = []
        part_num = 1
        first_part_path = merged_dir / f"{base_name}.wav"
        current_path = first_part_path
        writer: sf.SoundFile | None = None
        current_pcm_bytes = 0
        current_frames = 0
        current_lines_in_part = 0

        def _open_part(path: Path) -> sf.SoundFile:
            return sf.SoundFile(
                str(path),
                mode="w",
                samplerate=target_sr,
                channels=target_ch,
                subtype="PCM_16",
                format="WAV",
            )

        def _close_part() -> None:
            nonlocal writer, current_pcm_bytes, current_frames, current_lines_in_part
            if writer is not None:
                writer.close()
                writer = None
                wav_parts.append(
                    {
                        "path": current_path,
                        "frames": current_frames,
                        "line_count": current_lines_in_part,
                    }
                )
            current_pcm_bytes = 0
            current_frames = 0
            current_lines_in_part = 0

        writer = _open_part(current_path)
        try:
            for item_idx, item in enumerate(grp_entries):
                audio = _read_line_audio(
                    item["wav_path"],
                    target_sr=target_sr,
                    target_ch=target_ch,
                    speed=item["speed"],
                    ffmpeg_bin=ffmpeg_bin,
                )
                if abs(item["speed"] - 1.0) > 1e-3:
                    speed_adjusted_lines += 1

                include_silence = (item_idx > 0) and (silence_chunk is not None)
                chunk_frames = audio.shape[0] + (silence_frames if include_silence else 0)
                incoming_bytes = chunk_frames * bytes_per_frame

                if (
                    current_pcm_bytes > 0
                    and (current_pcm_bytes + incoming_bytes + WAV_HEADER_OVERHEAD_BYTES)
                    > max_part_bytes
                ):
                    _close_part()
                    if part_num == 1:
                        # Rename initial single file to *_part01.wav upon rollover
                        renamed_first = merged_dir / f"{base_name}_part01.wav"
                        if renamed_first.exists():
                            renamed_first.unlink()
                        first_part_path.replace(renamed_first)
                        wav_parts[0]["path"] = renamed_first
                    part_num += 1
                    current_path = merged_dir / f"{base_name}_part{part_num:02d}.wav"
                    writer = _open_part(current_path)
                    # Do not lead a new part file with silence
                    include_silence = False
                    incoming_bytes = audio.shape[0] * bytes_per_frame

                if include_silence and silence_chunk is not None:
                    writer.write(silence_chunk)
                    current_frames += silence_frames
                    current_pcm_bytes += silence_frames * bytes_per_frame

                writer.write(audio)
                current_frames += audio.shape[0]
                current_pcm_bytes += audio.shape[0] * bytes_per_frame
                current_lines_in_part += 1
                total_merged_lines += 1
        finally:
            if writer is not None:
                _close_part()

        part_paths = [p["path"] for p in wav_parts]
        total_group_frames = sum(p["frames"] for p in wav_parts)
        total_group_lines = sum(p["line_count"] for p in wav_parts)

        if output_format in ("wav", "both"):
            for p_info in wav_parts:
                wp: Path = p_info["path"]
                dur = round(float(p_info["frames"]) / float(target_sr), 3)
                output_files.append(
                    {
                        "filename": wp.name,
                        "path": str(wp),
                        "format": "wav",
                        "size_bytes": wp.stat().st_size,
                        "duration_sec": dur,
                        "line_count": p_info["line_count"],
                        "chapter": chapter_name or None,
                        "audio_url": (
                            f"/api/batch/merged-file?project_dir={quote(str(project_dir), safe='')}"
                            f"&filename={quote(wp.name, safe='')}"
                        ),
                    }
                )

        if output_format in ("m4a", "both"):
            assert ffmpeg_bin is not None
            m4a_path = merged_dir / f"{base_name}.m4a"
            _encode_m4a(part_paths, m4a_path, ffmpeg_bin)
            dur = round(float(total_group_frames) / float(target_sr), 3)
            output_files.append(
                {
                    "filename": m4a_path.name,
                    "path": str(m4a_path),
                    "format": "m4a",
                    "size_bytes": m4a_path.stat().st_size,
                    "duration_sec": dur,
                    "line_count": total_group_lines,
                    "chapter": chapter_name or None,
                    "audio_url": (
                        f"/api/batch/merged-file?project_dir={quote(str(project_dir), safe='')}"
                        f"&filename={quote(m4a_path.name, safe='')}"
                    ),
                }
            )
            if output_format == "m4a":
                for wp in part_paths:
                    wp.unlink(missing_ok=True)

    return {
        "project_dir": str(project_dir),
        "merged_dir": str(merged_dir),
        "files": output_files,
        "total_lines_in_scope": len(scoped_lines),
        "merged_lines": total_merged_lines,
        "missing_lines_count": len(missing_lines),
        "missing_lines_sample": missing_lines[:20],
        "speed_adjusted_lines": speed_adjusted_lines,
        "split_by_source_file": bool(split_by_source_file),
        "sample_rate": target_sr,
        "channels": target_ch,
        "ffmpeg_available": bool(ffmpeg_bin),
    }
