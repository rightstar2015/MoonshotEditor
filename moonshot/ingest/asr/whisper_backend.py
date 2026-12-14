"""faster-whisper ASR backend with CUDA DLL auto-setup, low-confidence flagging, and acoustic energy hints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from moonshot.ingest.asr.base import add_nvidia_dll_dirs, is_hallucination, make_text_fixer
from moonshot.schemas import TranscriptSegment, WordToken


def is_available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except ImportError:
        return False


def transcribe_whisper(
    wav_path: Path | str,
    cfg: dict[str, Any],
    audio_db: np.ndarray | None = None,
    offset: float = 0.0,
    model_override: str | None = None,
) -> tuple[list[TranscriptSegment], str]:
    add_nvidia_dll_dirs()
    from faster_whisper import WhisperModel

    acfg = cfg.get("asr", {})
    model_name = model_override or acfg.get("whisper_model", "large-v3-turbo")
    device = acfg.get("device", "auto")
    compute = acfg.get("compute_type", "auto")
    if compute == "auto":
        try:
            import ctranslate2
            has_gpu = ctranslate2.get_cuda_device_count() > 0
        except Exception:
            has_gpu = False
        compute = "float16" if has_gpu else "int8"
        if device == "auto":
            device = "cuda" if has_gpu else "cpu"

    fixer = make_text_fixer(cfg)
    model = WhisperModel(model_name, device=device, compute_type=compute)

    hotwords = [h for h in (acfg.get("hotwords") or []) if h]
    streamer = cfg.get("streamer_name", "")
    if streamer and "範例" not in streamer and streamer not in hotwords:
        hotwords.insert(0, streamer)

    kwargs: dict[str, Any] = dict(
        language="zh" if str(cfg.get("language", "zh-TW")).startswith("zh") else cfg.get("language"),
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
        condition_on_previous_text=False,
        beam_size=5,
    )
    if hotwords:
        kwargs["hotwords"] = " ".join(hotwords[:3])

    logprob_lim = float(acfg.get("low_confidence_logprob", -0.85))
    nospeech_lim = float(acfg.get("low_confidence_no_speech", 0.45))

    # Baseline loudness for lightweight excitement/scream event tagging
    med_db = float(np.median(audio_db)) if audio_db is not None and len(audio_db) else -30.0
    p92_db = float(np.percentile(audio_db, 92)) if audio_db is not None and len(audio_db) else -12.0

    raw_segs, _info = model.transcribe(str(wav_path), **kwargs)
    segments: list[TranscriptSegment] = []

    for seg in raw_segs:
        text = fixer(seg.text.strip())
        if not text or is_hallucination(text):
            continue
        if seg.compression_ratio > 2.4:
            continue
        if seg.no_speech_prob > 0.75 and seg.avg_logprob < -1.1:
            continue

        s_start = round(seg.start + offset, 3)
        s_end = round(seg.end + offset, 3)

        low_conf = False
        reasons: list[str] = []
        if seg.avg_logprob < logprob_lim:
            low_conf = True
            reasons.append(f"低信心({seg.avg_logprob:.2f})")
        if seg.no_speech_prob > nospeech_lim:
            low_conf = True
            reasons.append(f"疑似雜訊/BGM({seg.no_speech_prob:.2f})")

        words = [
            WordToken(
                start=round(w.start + offset, 3),
                end=round(w.end + offset, 3),
                word=fixer(w.word),
                prob=round(float(getattr(w, "probability", 1.0)), 3),
            )
            for w in (seg.words or [])
        ]

        events: list[str] = []
        emotions: list[str] = []
        if any(k in text for k in ("哈哈", "笑死", "呵呵", "哈哈哈")):
            events.append("LAUGHTER")
            emotions.append("HAPPY")
        if audio_db is not None and len(audio_db):
            a_i = max(0, int(seg.start))
            b_i = min(len(audio_db), max(a_i + 1, int(seg.end) + 1))
            peak_db = float(np.max(audio_db[a_i:b_i]))
            if peak_db >= max(med_db + 10.0, p92_db):
                events.append("LOUD_REACTION")
                emotions.append("SURPRISED")

        segments.append(
            TranscriptSegment(
                start=s_start,
                end=s_end,
                text=text,
                words=words,
                emotions=emotions,
                events=events,
                avg_logprob=round(float(seg.avg_logprob), 3),
                no_speech_prob=round(float(seg.no_speech_prob), 3),
                low_confidence=low_conf,
                low_confidence_reason="、".join(reasons),
            )
        )

    return segments, model_name
