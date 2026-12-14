"""SenseVoice ASR backend (FunASR): fast Chinese ASR with native emotion & acoustic event tags."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from moonshot.ingest.asr.base import is_hallucination, make_text_fixer
from moonshot.schemas import TranscriptSegment

TAG_RE = re.compile(r"<\|([A-Z_]+)\|>")
EMOTION_TAGS = {"HAPPY", "SAD", "ANGRY", "FEARFUL", "DISGUSTED", "SURPRISED"}
EVENT_TAGS = {"LAUGHTER", "APPLAUSE", "CRY", "COUGH", "SNEEZE", "BGM"}


def is_available() -> bool:
    try:
        import funasr  # noqa: F401
        return True
    except ImportError:
        return False


def transcribe_sensevoice(
    wav_path: Path | str,
    cfg: dict[str, Any],
    offset: float = 0.0,
) -> tuple[list[TranscriptSegment], str]:
    from funasr import AutoModel

    acfg = cfg.get("asr", {})
    model_name = acfg.get("sensevoice_model", "iic/SenseVoiceSmall")
    fixer = make_text_fixer(cfg)

    model = AutoModel(
        model=model_name,
        vad_model="fsmn-vad",
        vad_kwargs={"max_single_segment_time": 30000},
        device="cuda:0" if acfg.get("device", "auto") != "cpu" else "cpu",
        disable_update=True,
    )
    res = model.generate(
        input=str(wav_path),
        cache={},
        language="zh",
        use_itn=True,
        batch_size_s=60,
        merge_vad=True,
        merge_length_s=15,
    )
    segments: list[TranscriptSegment] = []
    for item in res or []:
        raw_text = item.get("text", "")
        tags = TAG_RE.findall(raw_text)
        emotions = [t for t in tags if t in EMOTION_TAGS]
        events = [t for t in tags if t in EVENT_TAGS]
        clean = fixer(TAG_RE.sub("", raw_text).strip())
        if not clean or is_hallucination(clean):
            continue
        ts = item.get("timestamp") or []
        if ts and isinstance(ts[0], (list, tuple)):
            start = ts[0][0] / 1000.0 + offset
            end = ts[-1][1] / 1000.0 + offset
        else:
            start = offset
            end = offset + 3.0
        segments.append(
            TranscriptSegment(
                start=round(start, 3),
                end=round(end, 3),
                text=clean,
                emotions=emotions,
                events=events,
            )
        )
    return segments, model_name
