"""Shared ASR utilities: OpenCC conversion, replacements, hallucination filter, low-confidence tagging."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Callable

from moonshot.schemas import TranscriptSegment, WordToken
from moonshot.utils import atomic_write, fmt_ts, save_json

HALLUCINATIONS = (
    "請不吝點贊",
    "請不吝點讚",
    "明鏡與點點",
    "點點欄目",
    "字幕由",
    "字幕志願者",
    "以下是臺灣中文",
    "以下是台灣中文",
    "感謝觀看",
    "請訂閱",
)


def add_nvidia_dll_dirs() -> None:
    """Register pip-installed nvidia CUDA/cuDNN DLL folders on Windows and disable flaky HF Xet."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if os.name != "nt":
        return
    for base in map(Path, sys.path):
        nv = base / "nvidia"
        if nv.is_dir():
            for b in nv.glob("*/bin"):
                try:
                    os.add_dll_directory(str(b))
                except OSError:
                    pass
                os.environ["PATH"] = str(b) + os.pathsep + os.environ.get("PATH", "")


def make_text_fixer(cfg: dict[str, Any]) -> Callable[[str], str]:
    acfg = cfg.get("asr", {})
    mode = acfg.get("chinese_convert", "s2twp")
    conv: Callable[[str], str] = lambda s: s
    if mode:
        try:
            import opencc
            for name in (mode, f"{mode}.json"):
                try:
                    conv = opencc.OpenCC(name).convert
                    break
                except Exception:
                    continue
        except ImportError:
            pass

    reps = [
        (k, v)
        for k, v in (acfg.get("text_replacements") or {}).items()
        if k and not str(k).startswith("_")
    ]

    def fix(text: str) -> str:
        s = conv(text)
        for k, v in reps:
            s = s.replace(k, v)
        return s

    fix.conv = conv  # type: ignore[attr-defined]
    fix.reps = reps  # type: ignore[attr-defined]
    return fix


def is_hallucination(text: str) -> bool:
    t = text.strip()
    if not t:
        return True
    return any(h in t for h in HALLUCINATIONS)


def save_transcript(
    segments: list[TranscriptSegment],
    json_path: Path,
    txt_path: Path,
    backend: str,
    model_name: str,
    duration: float,
) -> dict[str, Any]:
    payload = {
        "backend": backend,
        "model": model_name,
        "duration": round(duration, 2),
        "segment_count": len(segments),
        "low_confidence_count": sum(1 for s in segments if s.low_confidence),
        "segments": [s.to_dict() for s in segments],
    }
    save_json(payload, json_path)
    with atomic_write(txt_path) as f:
        for s in segments:
            tags = ""
            if s.events or s.emotions:
                tags = " [" + ",".join(s.events + s.emotions) + "]"
            warn = " (?)" if s.low_confidence else ""
            f.write(f"[{fmt_ts(s.start)}]{tags}{warn} {s.text}\n")
    return payload
