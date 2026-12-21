from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from .config import LIBRARY_DIR, ROOT_DIR

_DIALOG_CHILD_SCRIPT = r"""
import json
import os
import sys
import tkinter as tk
from tkinter import filedialog

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

cfg = json.loads(sys.argv[1])
mode = cfg.get("mode", "folder")
initialdir = cfg.get("initialdir") or ""
title = cfg.get("title") or ""
filetypes = cfg.get("filetypes") or []

root = tk.Tk()
root.withdraw()
try:
    root.attributes("-topmost", True)
except Exception:
    pass
root.update_idletasks()
try:
    root.lift()
    root.focus_force()
except Exception:
    pass

selected = ""
try:
    if mode == "folder":
        selected = filedialog.askdirectory(
            parent=root,
            initialdir=initialdir if initialdir and os.path.isdir(initialdir) else None,
            title=title or "フォルダを選択",
            mustexist=True,
        )
    else:
        selected = filedialog.askopenfilename(
            parent=root,
            initialdir=initialdir if initialdir and os.path.isdir(initialdir) else None,
            title=title or "ファイルを選択",
            filetypes=[tuple(ft) for ft in filetypes] if filetypes else [("すべてのファイル", "*.*")],
        )
finally:
    try:
        root.destroy()
    except Exception:
        pass

selected = (selected or "").strip()
if selected:
    selected = os.path.normpath(selected)
    print(json.dumps({"path": selected, "cancelled": False}, ensure_ascii=False))
else:
    print(json.dumps({"path": None, "cancelled": True}, ensure_ascii=False))
"""


def _clean_path(raw: str | None) -> str:
    return (raw or "").strip().strip('"').strip("'")


def resolve_initial_folder(
    initial_dir: str | None,
    recent_projects: list[str] | None,
    fallback_dir: Path = ROOT_DIR,
) -> str:
    cleaned = _clean_path(initial_dir)
    if cleaned:
        try:
            p = Path(cleaned).expanduser()
            if p.is_dir():
                return str(p.resolve())
            if p.parent.is_dir():
                return str(p.parent.resolve())
        except OSError:
            pass

    for rec in recent_projects or []:
        rec_clean = _clean_path(rec)
        if not rec_clean:
            continue
        try:
            rp = Path(rec_clean).expanduser()
            if rp.parent.is_dir():
                return str(rp.parent.resolve())
            if rp.is_dir():
                return str(rp.resolve())
        except OSError:
            continue

    return str(fallback_dir.resolve()) if fallback_dir.is_dir() else str(ROOT_DIR)


def _resolve_initial_file_dir(
    initial_path: str | None,
    project_dir: str | None,
) -> str:
    cleaned = _clean_path(initial_path)
    if cleaned:
        try:
            p = Path(cleaned).expanduser()
            if p.is_file():
                return str(p.parent.resolve())
            if p.is_dir():
                return str(p.resolve())
            if p.parent.is_dir():
                return str(p.parent.resolve())
        except OSError:
            pass

    pdir_clean = _clean_path(project_dir)
    if pdir_clean:
        try:
            pp = Path(pdir_clean).expanduser()
            if pp.is_dir():
                return str(pp.resolve())
        except OSError:
            pass

    if LIBRARY_DIR.is_dir():
        return str(LIBRARY_DIR.resolve())
    return str(ROOT_DIR.resolve())


def _run_dialog_subprocess(payload: dict[str, Any], timeout_sec: int = 300) -> dict[str, Any]:
    env = {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    arg_json = json.dumps(payload, ensure_ascii=True)
    try:
        res = subprocess.run(
            [sys.executable, "-c", _DIALOG_CHILD_SCRIPT, arg_json],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=creationflags,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"path": None, "cancelled": True}

    if res.returncode != 0:
        err = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"ダイアログの起動に失敗しました: {err or f'exit={res.returncode}'}")

    lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
    if not lines:
        return {"path": None, "cancelled": True}
    try:
        parsed = json.loads(lines[-1])
        path_val = parsed.get("path")
        cancelled = bool(parsed.get("cancelled", not bool(path_val)))
        return {"path": path_val, "cancelled": cancelled}
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ダイアログ結果の解析に失敗しました: {lines[-1]}") from exc


def browse_folder_dialog(
    *,
    initial_dir: str | None = None,
    recent_projects: list[str] | None = None,
    title: str = "プロジェクトフォルダを選択（characters.json / lines.json）",
) -> dict[str, Any]:
    init_dir = resolve_initial_folder(initial_dir, recent_projects, ROOT_DIR)
    return _run_dialog_subprocess(
        {
            "mode": "folder",
            "initialdir": init_dir,
            "title": title,
        }
    )


def browse_file_dialog(
    *,
    initial_path: str | None = None,
    project_dir: str | None = None,
    engine: str = "v4.1-sref",
    title: str | None = None,
) -> dict[str, Any]:
    init_dir = _resolve_initial_file_dir(initial_path, project_dir)
    if engine in ("v5-small", "v5-pytorch"):
        filetypes = [
            ["参照音声 / 話者ファイル", "*.wav *.safetensors"],
            ["WAV ファイル", "*.wav"],
            ["Speaker Inversion (*.speaker.safetensors)", "*.safetensors"],
            ["すべてのファイル", "*.*"],
        ]
        default_title = "参照ファイルを選択（.wav / .speaker.safetensors）"
    else:
        filetypes = [
            ["参照音声 / 話者ファイル", "*.wav *.safetensors *.gguf"],
            ["WAV ファイル", "*.wav"],
            ["Speaker Inversion (*.speaker.safetensors)", "*.safetensors"],
            ["speech.cpp Voice (*.voice.gguf)", "*.gguf"],
            ["すべてのファイル", "*.*"],
        ]
        default_title = "参照ファイルを選択（.wav / .speaker.safetensors / .voice.gguf）"

    return _run_dialog_subprocess(
        {
            "mode": "file",
            "initialdir": init_dir,
            "title": title or default_title,
            "filetypes": filetypes,
        }
    )
