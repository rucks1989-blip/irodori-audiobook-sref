from __future__ import annotations

import hashlib
import io
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

_OUTER_BRACKET_PAIRS: tuple[tuple[str, str], ...] = (
    ("「", "」"),
    ("『", "』"),
    ("（", "）"),
    ("【", "】"),
    ("(", ")"),
)

_CLOSING_MARKS = frozenset("」』）】【)］｝\"'”’〕〉》]")
_JP_SENTENCE_ENDERS = frozenset("。｡！？．")
_ASCII_SENTENCE_ENDERS = frozenset(".!?")

_SILENCE_INSPECT_CACHE: dict[tuple[str, int, int, float, float], dict[str, Any]] = {}
_SILENCE_INSPECT_CACHE_MAX = 256


def strip_outer_brackets(text: str) -> str:
    """Remove matching outer bracket pairs enclosing the entire text (non-destructive helper)."""
    cur = (text or "").strip()
    while len(cur) >= 2:
        pair = next((p for p in _OUTER_BRACKET_PAIRS if p[0] == cur[0] and p[1] == cur[-1]), None)
        if pair is None:
            break
        open_ch, close_ch = pair
        depth = 0
        encloses_all = True
        for idx, ch in enumerate(cur):
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
            if depth == 0 and idx + 1 < len(cur):
                encloses_all = False
                break
        if not encloses_all or depth != 0:
            break
        inner = cur[1:-1].strip()
        if not inner:
            break
        cur = inner
    return cur


def split_japanese_sentences(text: str) -> list[str]:
    """Split Japanese/mixed text into sentence pieces while keeping closing quotes attached."""
    raw = (text or "").strip()
    if not raw:
        return []

    pieces: list[str] = []
    n = len(raw)
    start = 0
    i = 0

    while i < n:
        ch = raw[i]
        end = 0
        if ch in ("\r", "\n"):
            end = i + 1
        elif ch in _JP_SENTENCE_ENDERS or ch in _ASCII_SENTENCE_ENDERS:
            anywhere = False
            j = i
            while j < n:
                d = raw[j]
                if d in _JP_SENTENCE_ENDERS:
                    anywhere = True
                    j += 1
                elif d in _ASCII_SENTENCE_ENDERS or d in _CLOSING_MARKS:
                    j += 1
                else:
                    break
            if anywhere or j == n or raw[j].isspace():
                end = j
            else:
                i = j
                continue

        if end > 0:
            seg = raw[start:end].strip()
            if seg:
                pieces.append(seg)
            start = end
            i = end
        else:
            i += 1

    tail = raw[start:].strip()
    if tail:
        pieces.append(tail)

    return pieces if pieces else [raw]


def strip_trailing_japanese_period(text: str) -> str:
    """Optionally strip trailing '。' / '｡' from a sentence piece (keeps non-empty fallback)."""
    cur = (text or "").strip()
    stripped = cur.rstrip("。｡").strip()
    return stripped if stripped else cur


_LONG_SENTENCE_ENDERS = frozenset("。！？｡")
_LONG_CLAUSE_ENDERS = frozenset("、，")
_LONG_CLOSING_ATTACH = frozenset("」』）】")


def _split_by_max_chars(text: str, max_chars: int) -> list[str]:
    limit = max(1, int(max_chars))
    remaining = (text or "").strip()
    if not remaining:
        return []
    chunks: list[str] = []
    while len(remaining) > limit:
        window = remaining[:limit]
        cut = -1
        for idx in range(len(window) - 1, -1, -1):
            if window[idx] in _LONG_SENTENCE_ENDERS:
                cut = idx + 1
                while (
                    cut < limit
                    and cut < len(remaining)
                    and remaining[cut] in _LONG_CLOSING_ATTACH
                ):
                    cut += 1
                break
        if cut <= 0:
            for idx in range(len(window) - 1, -1, -1):
                if window[idx] in _LONG_CLAUSE_ENDERS:
                    cut = idx + 1
                    break
        if cut <= 0:
            cut = limit

        piece = remaining[:cut].strip()
        if piece:
            chunks.append(piece)
        remaining = remaining[cut:].lstrip()

    if remaining:
        chunks.append(remaining)
    return chunks


def split_long_japanese_text(
    text: str,
    *,
    line_type: str | None = None,
    max_chars: int = 110,
    dialogue_emergency_chars: int = 120,
) -> tuple[list[str], bool]:
    """Split text using the 110-char rule (narration/unspecified <=110, dialogue <=120 unless emergency)."""
    clean = (text or "").strip()
    if not clean:
        return [], False

    is_dialogue = str(line_type or "").strip().lower() == "dialogue"
    if is_dialogue:
        if len(clean) <= int(dialogue_emergency_chars):
            return [clean], False
        chunks = _split_by_max_chars(clean, max_chars)
        return chunks, len(chunks) > 1

    if len(clean) <= int(max_chars):
        return [clean], False
    chunks = _split_by_max_chars(clean, max_chars)
    return (chunks if chunks else [clean]), False


_SCOPE_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")


def has_scope_tags(text: str) -> bool:
    """Return True if text contains v5 scope/annotation tags like <whisper>...</whisper>."""
    return bool(_SCOPE_TAG_RE.search(text or ""))


def _rms_db(samples: np.ndarray) -> float:
    if samples.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(samples))))
    if rms <= 1e-9:
        return -120.0
    return 20.0 * math.log10(rms)


def inspect_tail_cutoff(
    data: np.ndarray,
    sr: int,
    *,
    last50_thresh_db: float = -28.0,
    rel_thresh_db: float = 14.0,
) -> dict[str, Any]:
    """Inspect final 50ms RMS and trailing silence to detect abrupt tail-cutting."""
    if sr <= 0 or data.size == 0:
        return {
            "utterance_median_db": -120.0,
            "last_50ms_db": -120.0,
            "trailing_silence_sec": 0.0,
            "is_tail_cut": False,
        }
    mono = np.mean(data, axis=1).astype(np.float32, copy=False) if data.ndim > 1 else data.astype(np.float32, copy=False)
    win = max(1, int(round(sr * 0.02)))
    n_wins = max(1, len(mono) // win)
    win_dbs = [_rms_db(mono[i * win : (i + 1) * win]) for i in range(n_wins)]
    active_dbs = [d for d in win_dbs if d > -45.0]
    utt_db = float(np.median(active_dbs)) if active_dbs else -120.0
    last_50ms_samples = max(1, int(round(sr * 0.05)))
    last_50ms_db = _rms_db(mono[-last_50ms_samples:])

    trailing_silent_wins = 0
    for d in reversed(win_dbs):
        if d < -40.0:
            trailing_silent_wins += 1
        else:
            break
    trailing_silence_sec = round(trailing_silent_wins * 0.02, 3)

    is_tail_cut = bool(
        last_50ms_db > float(last50_thresh_db)
        and last_50ms_db > (utt_db - abs(float(rel_thresh_db)))
    )
    return {
        "utterance_median_db": round(utt_db, 1),
        "last_50ms_db": round(last_50ms_db, 1),
        "trailing_silence_sec": trailing_silence_sec,
        "is_tail_cut": is_tail_cut,
    }


def _detect_speech_windows(
    mono: np.ndarray, sr: int, threshold_db: float, win_sec: float = 0.02
) -> tuple[np.ndarray, int]:
    win_samples = max(1, int(round(sr * win_sec)))
    num_wins = max(1, (len(mono) + win_samples - 1) // win_samples)
    thresh_amp = float(10.0 ** (float(threshold_db) / 20.0))
    is_speech = np.zeros(num_wins, dtype=bool)
    for w in range(num_wins):
        seg = mono[w * win_samples : (w + 1) * win_samples]
        if seg.size == 0:
            continue
        rms = float(np.sqrt(np.mean(np.square(seg))))
        if rms >= thresh_amp:
            is_speech[w] = True
    return is_speech, win_samples


def inspect_ref_wav_silences(
    wav_path: Path,
    *,
    threshold_db: float = -38.0,
    warn_sec: float = 0.60,
) -> dict[str, Any]:
    """Read-only inspection of leading, trailing, and internal silences in a reference WAV."""
    path = Path(wav_path)
    st = path.stat()
    cache_key = (
        str(path.resolve()),
        int(st.st_mtime_ns),
        int(st.st_size),
        float(threshold_db),
        float(warn_sec),
    )
    cached = _SILENCE_INSPECT_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached)

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr <= 0 or data.shape[0] == 0:
        out = {
            "duration_sec": 0.0,
            "leading_silence_sec": 0.0,
            "trailing_silence_sec": 0.0,
            "max_internal_silence_sec": 0.0,
            "long_silence_count": 0,
            "has_long_internal_silence": False,
            "warning": None,
        }
        return out

    mono = np.mean(data, axis=1)
    dur = float(len(mono)) / float(sr)
    is_speech, win_samples = _detect_speech_windows(mono, sr, threshold_db)
    win_sec = float(win_samples) / float(sr)
    speech_idx = np.where(is_speech)[0]

    if speech_idx.size == 0:
        out = {
            "duration_sec": round(dur, 3),
            "leading_silence_sec": round(dur, 3),
            "trailing_silence_sec": 0.0,
            "max_internal_silence_sec": 0.0,
            "long_silence_count": 0,
            "has_long_internal_silence": False,
            "warning": None,
        }
    else:
        first_w = int(speech_idx[0])
        last_w = int(speech_idx[-1])
        lead_sec = first_w * win_sec
        trail_sec = max(0.0, dur - (last_w + 1) * win_sec)

        max_internal = 0.0
        long_count = 0
        w = first_w
        while w <= last_w:
            if not is_speech[w]:
                end_w = w
                while end_w <= last_w and not is_speech[end_w]:
                    end_w += 1
                span_sec = (end_w - w) * win_sec
                if span_sec > max_internal:
                    max_internal = span_sec
                if span_sec >= warn_sec:
                    long_count += 1
                w = end_w
            else:
                w += 1

        has_long = max_internal >= warn_sec
        warning = (
            f"参照WAV内に長い中無音（最大 {max_internal:.2f}秒）が含まれています。"
            "自動クリーン化ON時は無音圧縮して推論します。"
            if has_long
            else None
        )
        out = {
            "duration_sec": round(dur, 3),
            "leading_silence_sec": round(lead_sec, 3),
            "trailing_silence_sec": round(trail_sec, 3),
            "max_internal_silence_sec": round(max_internal, 3),
            "long_silence_count": long_count,
            "has_long_internal_silence": has_long,
            "warning": warning,
        }

    if len(_SILENCE_INSPECT_CACHE) >= _SILENCE_INSPECT_CACHE_MAX:
        _SILENCE_INSPECT_CACHE.clear()
    _SILENCE_INSPECT_CACHE[cache_key] = dict(out)
    return out


def _apply_edge_fade(chunk: np.ndarray, fade_samples: int, fade_in: bool, fade_out: bool) -> np.ndarray:
    if chunk.shape[0] == 0 or fade_samples <= 0:
        return chunk
    out = chunk.copy()
    n = min(fade_samples, out.shape[0])
    if fade_in and n > 1:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
        out[:n] *= ramp
    if fade_out and n > 1:
        ramp = np.linspace(1.0, 0.0, n, dtype=np.float32)[:, None]
        out[-n:] *= ramp
    return out


def clean_ref_wav_bytes(
    wav_path: Path,
    *,
    threshold_db: float = -38.0,
    max_internal_silence_sec: float = 0.50,
    target_internal_silence_sec: float = 0.22,
    edge_pad_sec: float = 0.05,
) -> tuple[bytes, dict[str, Any]]:
    """Non-destructively trim edge silences and compress long internal silences into WAV bytes."""
    path = Path(wav_path)
    orig_bytes = path.read_bytes()
    data, sr = sf.read(io.BytesIO(orig_bytes), dtype="float32", always_2d=True)
    if sr <= 0 or data.shape[0] == 0:
        digest = hashlib.sha256(orig_bytes).hexdigest()
        return orig_bytes, {
            "cleaned": False,
            "orig_duration_sec": 0.0,
            "cleaned_duration_sec": 0.0,
            "compressed_spans": 0,
            "sha256": digest,
        }

    orig_dur = float(data.shape[0]) / float(sr)
    mono = np.mean(data, axis=1)
    is_speech, win_samples = _detect_speech_windows(mono, sr, threshold_db)
    speech_idx = np.where(is_speech)[0]
    if speech_idx.size == 0:
        digest = hashlib.sha256(orig_bytes).hexdigest()
        return orig_bytes, {
            "cleaned": False,
            "orig_duration_sec": round(orig_dur, 3),
            "cleaned_duration_sec": round(orig_dur, 3),
            "compressed_spans": 0,
            "sha256": digest,
        }

    first_w = int(speech_idx[0])
    last_w = int(speech_idx[-1])
    pad_samples = max(0, int(round(edge_pad_sec * sr)))
    fade_samples = max(1, int(round(0.010 * sr)))
    max_sil_wins = max(1, int(round(max_internal_silence_sec * sr / win_samples)))
    target_sil_samples = max(0, int(round(target_internal_silence_sec * sr)))

    start_sample = max(0, first_w * win_samples - pad_samples)
    end_sample = min(data.shape[0], (last_w + 1) * win_samples + pad_samples)

    # Identify internal silence spans (>= max_sil_wins) between first_w and last_w
    compress_ranges: list[tuple[int, int]] = []
    w = first_w
    while w <= last_w:
        if not is_speech[w]:
            end_w = w
            while end_w <= last_w and not is_speech[end_w]:
                end_w += 1
            if (end_w - w) >= max_sil_wins:
                s0 = max(start_sample, w * win_samples)
                s1 = min(end_sample, end_w * win_samples)
                if s1 > s0:
                    compress_ranges.append((s0, s1))
            w = end_w
        else:
            w += 1

    chunks: list[np.ndarray] = []
    cursor = start_sample
    compressed_spans = 0
    edge_sil_pad = min(int(round(0.04 * sr)), target_sil_samples // 2)
    mid_zero_samples = max(0, target_sil_samples - 2 * edge_sil_pad)
    channels = data.shape[1]

    for s0, s1 in compress_ranges:
        if s0 > cursor:
            seg_end = min(end_sample, s0 + edge_sil_pad)
            seg = _apply_edge_fade(
                data[cursor:seg_end],
                fade_samples,
                fade_in=(cursor == start_sample and start_sample > 0),
                fade_out=True,
            )
            chunks.append(seg)
            if mid_zero_samples > 0:
                chunks.append(np.zeros((mid_zero_samples, channels), dtype=np.float32))
            compressed_spans += 1
        cursor = max(start_sample, s1 - edge_sil_pad)

    if cursor < end_sample:
        tail_seg = _apply_edge_fade(
            data[cursor:end_sample],
            fade_samples,
            fade_in=(cursor > start_sample or start_sample > 0),
            fade_out=(end_sample < data.shape[0]),
        )
        chunks.append(tail_seg)

    if not chunks:
        digest = hashlib.sha256(orig_bytes).hexdigest()
        return orig_bytes, {
            "cleaned": False,
            "orig_duration_sec": round(orig_dur, 3),
            "cleaned_duration_sec": round(orig_dur, 3),
            "compressed_spans": 0,
            "sha256": digest,
        }

    cleaned_arr = np.clip(np.concatenate(chunks, axis=0), -1.0, 1.0)
    cleaned_dur = float(cleaned_arr.shape[0]) / float(sr)
    if cleaned_dur < 0.5:
        digest = hashlib.sha256(orig_bytes).hexdigest()
        return orig_bytes, {
            "cleaned": False,
            "orig_duration_sec": round(orig_dur, 3),
            "cleaned_duration_sec": round(orig_dur, 3),
            "compressed_spans": 0,
            "sha256": digest,
        }

    # If nothing meaningfully changed (< 0.05s removed and 0 internal spans), return original bytes
    if compressed_spans == 0 and (orig_dur - cleaned_dur) < 0.05:
        digest = hashlib.sha256(orig_bytes).hexdigest()
        return orig_bytes, {
            "cleaned": False,
            "orig_duration_sec": round(orig_dur, 3),
            "cleaned_duration_sec": round(orig_dur, 3),
            "compressed_spans": 0,
            "sha256": digest,
        }

    buf = io.BytesIO()
    sf.write(buf, cleaned_arr, sr, subtype="PCM_16", format="WAV")
    cleaned_bytes = buf.getvalue()
    digest = hashlib.sha256(cleaned_bytes).hexdigest()
    return cleaned_bytes, {
        "cleaned": True,
        "orig_duration_sec": round(orig_dur, 3),
        "cleaned_duration_sec": round(cleaned_dur, 3),
        "compressed_spans": compressed_spans,
        "sha256": digest,
    }


def join_sentence_wavs(
    wav_chunks: list[bytes],
    *,
    pause_sec: float = 0.30,
    edge_silence_thresh: float = 0.005,
    max_edge_pad_sec: float = 0.04,
) -> bytes:
    """Join per-sentence WAV byte chunks with controlled inter-sentence silence."""
    if not wav_chunks:
        raise ValueError("No WAV chunks to join.")
    if len(wav_chunks) == 1:
        return wav_chunks[0]

    decoded: list[np.ndarray] = []
    target_sr = 0
    target_ch = 1

    for idx, raw in enumerate(wav_chunks):
        data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        if idx == 0:
            target_sr = int(sr) if sr > 0 else 48000
            target_ch = int(data.shape[1]) if data.shape[1] > 0 else 1
        else:
            if data.shape[1] != target_ch:
                if target_ch == 1:
                    data = np.mean(data, axis=1, keepdims=True, dtype=np.float32)
                elif data.shape[1] == 1:
                    data = np.repeat(data, target_ch, axis=1)
                else:
                    data = data[:, :target_ch]
            if sr != target_sr and sr > 0:
                g = math.gcd(int(sr), target_sr)
                data = resample_poly(data, target_sr // g, int(sr) // g, axis=0).astype(
                    np.float32, copy=False
                )
        decoded.append(data)

    pad_samples = max(0, int(round(max_edge_pad_sec * target_sr)))
    fade_samples = max(1, int(round(0.010 * target_sr)))
    pause_samples = max(0, int(round(max(0.0, float(pause_sec)) * target_sr)))
    pause_chunk = (
        np.zeros((pause_samples, target_ch), dtype=np.float32) if pause_samples > 0 else None
    )

    out_parts: list[np.ndarray] = []
    num_chunks = len(decoded)
    for idx, chunk in enumerate(decoded):
        mono_abs = np.max(np.abs(chunk), axis=1)
        nz = np.where(mono_abs >= edge_silence_thresh)[0]
        s0 = 0
        s1 = chunk.shape[0]
        trim_start = idx > 0
        trim_end = idx + 1 < num_chunks
        if nz.size > 0:
            if trim_start:
                s0 = max(0, int(nz[0]) - pad_samples)
            if trim_end:
                s1 = min(chunk.shape[0], int(nz[-1]) + 1 + pad_samples)
        trimmed = chunk[s0:s1]
        if trimmed.shape[0] == 0:
            trimmed = chunk
        trimmed = _apply_edge_fade(
            trimmed,
            fade_samples,
            fade_in=(trim_start and s0 > 0),
            fade_out=(trim_end and s1 < chunk.shape[0]),
        )
        if idx > 0 and pause_chunk is not None:
            out_parts.append(pause_chunk)
        out_parts.append(trimmed)

    merged = np.clip(np.concatenate(out_parts, axis=0), -1.0, 1.0)
    buf = io.BytesIO()
    sf.write(buf, merged, target_sr, subtype="PCM_16", format="WAV")
    return buf.getvalue()


def apply_peak_headroom(wav_bytes: bytes, *, max_peak_db: float | None = -1.0) -> bytes:
    """Proportionally attenuate WAV only when its peak exceeds max_peak_db."""
    if max_peak_db is None:
        return wav_bytes
    info = sf.info(io.BytesIO(wav_bytes))
    data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
    if data.size == 0 or sr <= 0:
        return wav_bytes
    peak = float(np.max(np.abs(data)))
    limit = float(10.0 ** (float(max_peak_db) / 20.0))
    if peak <= limit or peak <= 1e-9:
        return wav_bytes
    scaled = np.clip(data * (limit / peak), -1.0, 1.0)
    subtype = info.subtype if info.subtype in {"PCM_16", "PCM_24", "PCM_32", "FLOAT"} else "PCM_16"
    buf = io.BytesIO()
    sf.write(buf, scaled, int(sr), subtype=subtype, format="WAV")
    return buf.getvalue()
