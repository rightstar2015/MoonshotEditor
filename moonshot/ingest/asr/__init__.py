"""Pluggable ASR dispatcher: prefers SenseVoice when installed, falls back to faster-whisper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from moonshot.ingest.asr import sensevoice, whisper_backend
from moonshot.ingest.asr.base import save_transcript


def run_asr(
    wav_path: Path | str,
    paths: dict[str, Path],
    cfg: dict[str, Any],
    duration: float,
    audio_db: np.ndarray | None = None,
    offset: float = 0.0,
) -> dict[str, Any]:
    backend = cfg.get("asr", {}).get("backend", "auto")

    if backend == "sensevoice" or (backend == "auto" and sensevoice.is_available()):
        segs, model_name = sensevoice.transcribe_sensevoice(wav_path, cfg, offset=offset)
        used = "sensevoice"
    elif whisper_backend.is_available():
        segs, model_name = whisper_backend.transcribe_whisper(
            wav_path, cfg, audio_db=audio_db, offset=offset
        )
        used = "faster-whisper"
    else:
        raise RuntimeError("找不到可用的 ASR 後端，請安裝 funasr (SenseVoice) 或 faster-whisper。")

    return save_transcript(
        segs,
        json_path=paths["transcript"],
        txt_path=paths["transcript_txt"],
        backend=used,
        model_name=model_name,
        duration=duration,
    )
