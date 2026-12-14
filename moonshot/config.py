"""Configuration loading, deep merge, and scratch/workdir path management."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from moonshot.utils import PROJECT_ROOT, load_json, safe_name

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.example.json"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def find_config(start_dir: Path | str | None = None) -> Path | None:
    candidates: list[Path] = []
    if start_dir:
        d = Path(start_dir).resolve()
        if d.is_file():
            d = d.parent
        candidates.extend([d / "config.json", d.parent / "config.json", d.parent.parent / "config.json"])
    candidates.append(PROJECT_ROOT / "config.json")
    for p in candidates:
        if p.exists():
            return p
    return None


def load_config(config_path: Path | str | None = None, hint_dir: Path | str | None = None) -> dict[str, Any]:
    base = load_json(DEFAULT_CONFIG_PATH)
    cfg_file = Path(config_path) if config_path else find_config(hint_dir)
    if cfg_file and cfg_file.exists():
        user_cfg = load_json(cfg_file)
        merged = deep_merge(base, user_cfg)
        merged["_config_path"] = str(cfg_file.resolve())
        return merged
    base["_config_path"] = None
    return base


def default_workdir(video_path: Path | str, cfg: dict[str, Any]) -> Path:
    vp = Path(video_path).resolve()
    scratch = cfg.get("scratch_dir")
    stem = safe_name(vp.stem, max_len=48)
    if scratch:
        return Path(scratch) / stem
    return vp.parent / f"{stem}_moonshot"


def work_paths(workdir: Path | str) -> dict[str, Path]:
    w = Path(workdir).resolve()
    w.mkdir(parents=True, exist_ok=True)
    (w / "logs").mkdir(exist_ok=True)
    (w / "proxies").mkdir(exist_ok=True)
    (w / "frames").mkdir(exist_ok=True)
    (w / "clips").mkdir(exist_ok=True)
    (w / "speaker_samples").mkdir(exist_ok=True)
    return {
        "dir": w,
        "logs": w / "logs",
        "proxies": w / "proxies",
        "frames": w / "frames",
        "clips": w / "clips",
        "speaker_samples": w / "speaker_samples",
        "meta": w / "project_meta.json",
        "audio_16k": w / "audio_16k.wav",
        "vocals_16k": w / "vocals_16k.wav",
        "chat": w / "chat.jsonl",
        "chat_meta": w / "chat_meta.json",
        "layout": w / "auto_layout.json",
        "transcript": w / "transcript.json",
        "transcript_txt": w / "transcript.txt",
        "topic_map": w / "topic_map.json",
        "candidates": w / "candidates.json",
        "verified": w / "candidates_verified.json",
        "speakers": w / "speakers.json",
        "speaker_map": w / "speaker_map.json",
        "review_state": w / "review_state.json",
        "selections": w / "selections.json",
        "manifest": w / "manifest.json",
        "otio": w / "timeline.otio",
        "premiere_xml": w / "premiere_fallback.xml",
        "publish_notes": w / "publish_notes.md",
    }
