"""Reduce & Rank stage: cross-topic selection into vertical Shorts & horizontal highlights."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from moonshot.schemas import CandidateClip, ClipNote, ClipSegment
from moonshot.utils import save_json


def _score_topic(t: dict[str, Any]) -> float:
    return (
        float(t.get("punchline_score", 5.0)) * 0.40
        + float(t.get("comedy_density", 5.0)) * 0.35
        + float(t.get("chat_intensity", 5.0)) * 0.25
    )


def run_reduce_rank(
    topic_map: dict[str, Any],
    paths: dict[str, Path],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    icfg = cfg.get("intelligence", {})
    max_v = int(icfg.get("max_vertical", 8))
    max_h = int(icfg.get("max_horizontal", 5))
    topics = topic_map.get("topics") or []

    scored = sorted(topics, key=_score_topic, reverse=True)
    clips: list[CandidateClip] = []
    v_cnt, h_cnt = 0, 0

    for t in scored:
        sc = _score_topic(t)
        conf = "高" if sc >= 7.5 else ("中" if sc >= 5.5 else "低")
        start = float(t["start"])
        end = float(t["end"])
        dur = end - start
        pref = t.get("suggested_format", "horizontal")
        title = t.get("title") or "未命名片段"
        summary = t.get("summary") or ""

        # Decide vertical Shorts candidate (18-45s punchy cut)
        if pref in ("vertical", "both") and v_cnt < max_v:
            v_cnt += 1
            v_end = min(end, start + 35.0) if dur > 42.0 else end
            clips.append(
                CandidateClip(
                    id=f"s{v_cnt:02d}",
                    format="vertical",
                    title=title,
                    header_title=title[:14],
                    summary=summary,
                    confidence=conf,
                    score=sc,
                    selected=(conf != "低"),
                    segments=[ClipSegment(start=start, end=v_end, crop="game")],
                    notes=[ClipNote(at=start, text=f"爆點主題：{title}")],
                )
            )

        # Decide horizontal highlight candidate (60-240s)
        if pref in ("horizontal", "both") and h_cnt < max_h and dur >= 35.0:
            h_cnt += 1
            clips.append(
                CandidateClip(
                    id=f"h{h_cnt:02d}",
                    format="horizontal",
                    title=title,
                    summary=summary,
                    confidence=conf,
                    score=sc,
                    selected=(conf != "低"),
                    segments=[ClipSegment(start=start, end=min(end, start + 240.0), crop="wide")],
                    notes=[ClipNote(at=start, text=f"話題起點：{title}")],
                )
            )

        if v_cnt >= max_v and h_cnt >= max_h:
            break

    # If vertical slots are still empty, carve punchy Shorts from top horizontal topics
    if v_cnt == 0 and scored:
        for t in scored[: min(3, max_v)]:
            v_cnt += 1
            st = float(t["start"])
            en = min(float(t["end"]), st + 32.0)
            sc = _score_topic(t)
            clips.append(
                CandidateClip(
                    id=f"s{v_cnt:02d}",
                    format="vertical",
                    title=t.get("title") or "精華短片",
                    header_title=(t.get("title") or "精華短片")[:14],
                    summary=t.get("summary") or "",
                    confidence="中",
                    score=sc,
                    selected=True,
                    segments=[ClipSegment(start=st, end=en, crop="game")],
                    notes=[ClipNote(at=st, text="由熱門話題切出直式短片")],
                )
            )

    payload = {
        "count": len(clips),
        "vertical_count": sum(1 for c in clips if c.format == "vertical"),
        "horizontal_count": sum(1 for c in clips if c.format == "horizontal"),
        "clips": [c.to_dict() for c in clips],
    }
    save_json(payload, paths["candidates"])
    return payload
