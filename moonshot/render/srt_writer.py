"""Traditional Chinese SRT writer with jieba word-boundary wrapping and per-speaker track splitting."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from moonshot.utils import atomic_write, fmt_srt_ts, safe_name

TRAIL_PUNCT = re.compile(r"[，。、！？,.\!\?；;：:\s]+$")


def _wrap_line(text: str, max_chars: int) -> list[str]:
    clean = TRAIL_PUNCT.sub("", text.strip())
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]
    try:
        import jieba
        tokens = list(jieba.cut(clean))
    except ImportError:
        tokens = list(clean)

    lines: list[str] = []
    buf = ""
    for tok in tokens:
        if buf and len(buf) + len(tok) > max_chars:
            lines.append(TRAIL_PUNCT.sub("", buf.strip()))
            buf = tok
        else:
            buf += tok
    if buf.strip():
        lines.append(TRAIL_PUNCT.sub("", buf.strip()))
    return [ln for ln in lines if ln]


def _source_to_clip_time(clip_segs: list[dict[str, Any]], src_t: float) -> float | None:
    acc = 0.0
    for s in clip_segs:
        a, b = float(s["in"]), float(s["out"])
        if a <= src_t <= b:
            return acc + (src_t - a)
        acc += max(0.0, b - a)
    return None


def build_cues_for_clip(
    clip: dict[str, Any],
    transcript_segs: list[dict[str, Any]],
    max_chars: int = 12,
) -> list[dict[str, Any]]:
    clip_segs = clip.get("segments") or []
    if not clip_segs:
        return []
    cues: list[dict[str, Any]] = []
    for seg in transcript_segs:
        text = (seg.get("polished_text") or seg.get("text") or "").strip()
        if not text:
            continue
        s_a, s_b = float(seg["start"]), float(seg["end"])
        # Intersect with each clip segment
        acc = 0.0
        for cs in clip_segs:
            ca, cb = float(cs["in"]), float(cs["out"])
            ov_a, ov_b = max(s_a, ca), min(s_b, cb)
            if ov_b - ov_a >= 0.12:
                parts = _wrap_line(text, max_chars)
                if not parts:
                    continue
                total_len = sum(len(p) for p in parts) or 1
                cur_t = acc + (ov_a - ca)
                span = ov_b - ov_a
                for p in parts:
                    dur = span * (len(p) / total_len)
                    cues.append({
                        "start": round(cur_t, 3),
                        "end": round(cur_t + max(0.15, dur), 3),
                        "text": p,
                        "speaker": seg.get("speaker"),
                    })
                    cur_t += dur
            acc += max(0.0, cb - ca)
    return cues


def write_srt_file(cues: list[dict[str, Any]], path: Path) -> Path:
    lines: list[str] = []
    for i, c in enumerate(cues, 1):
        lines.append(str(i))
        lines.append(f"{fmt_srt_ts(c['start'])} --> {fmt_srt_ts(c['end'])}")
        lines.append(c["text"])
        lines.append("")
    # UTF-8 with BOM for Premiere Pro on Windows
    with atomic_write(path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines))
    return path


def export_clip_srts(
    clip: dict[str, Any],
    transcript_segs: list[dict[str, Any]],
    out_dir: Path,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    rcfg = cfg.get("render", {})
    max_chars = int(
        rcfg.get("max_chars_vertical", 10)
        if clip.get("format") == "vertical"
        else rcfg.get("max_chars_horizontal", 12)
    )
    cues = build_cues_for_clip(clip, transcript_segs, max_chars=max_chars)
    base_name = f"{clip['id']}_{safe_name(clip.get('title', 'clip'), 36)}"
    main_srt = write_srt_file(cues, out_dir / f"{base_name}.srt")

    # Per-speaker SRT tracks if speaker tags exist
    speaker_srts: dict[str, str] = {}
    has_speakers = any(c.get("speaker") for c in cues)
    if has_speakers:
        by_spk: dict[str, list[dict[str, Any]]] = {}
        for c in cues:
            spk = c.get("speaker") or "未確定"
            if spk in ("?", "overlap", "ignore"):
                spk = "未確定"
            by_spk.setdefault(spk, []).append(c)
        for spk, spk_cues in by_spk.items():
            p = write_srt_file(spk_cues, out_dir / f"{base_name}_{safe_name(spk, 20)}.srt")
            speaker_srts[spk] = str(p)

    return {"main_srt": str(main_srt), "speaker_srts": speaker_srts, "cue_count": len(cues)}
