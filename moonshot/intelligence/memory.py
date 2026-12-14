"""Structured preference memory & distillation (replaces flat feedback_log.md)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from moonshot.utils import PROJECT_ROOT, load_json, save_json

MEMORY_PATH = PROJECT_ROOT / "references" / "memory.json"


def load_memory(path: Path = MEMORY_PATH) -> dict[str, Any]:
    if path.exists():
        return load_json(path)
    return {
        "version": 1,
        "sessions": [],
        "distilled_rules": [],
        "preferred_vertical_sec": [18, 35],
        "preferred_horizontal_sec": [90, 240],
        "rejected_patterns": [],
    }


def record_review_feedback(
    draft_clips: list[dict[str, Any]],
    final_clips: list[dict[str, Any]],
    stream_name: str,
    path: Path = MEMORY_PATH,
) -> dict[str, Any]:
    """Compare Single-Gate final selections against AI draft and update structured memory."""
    mem = load_memory(path)
    final_map = {c["id"]: c for c in final_clips if c.get("selected", True)}
    kept, dropped, trim_deltas = [], [], []

    for d in draft_clips:
        cid = d["id"]
        if cid in final_map:
            f = final_map[cid]
            kept.append({"id": cid, "format": d["format"], "title": f.get("title", d["title"])})
            d_segs = d.get("segments") or []
            f_segs = f.get("segments") or []
            if d_segs and f_segs:
                trim_deltas.append({
                    "in_delta": round(float(f_segs[0]["in"]) - float(d_segs[0]["in"]), 2),
                    "out_delta": round(float(f_segs[-1]["out"]) - float(d_segs[-1]["out"]), 2),
                })
        else:
            dropped.append({"id": cid, "format": d["format"], "title": d["title"]})

    mem["sessions"].append({
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stream": stream_name,
        "kept_count": len(kept),
        "dropped_count": len(dropped),
        "dropped_titles": [x["title"] for x in dropped[:10]],
        "avg_in_delta": round(sum(x["in_delta"] for x in trim_deltas) / len(trim_deltas), 2) if trim_deltas else 0.0,
        "avg_out_delta": round(sum(x["out_delta"] for x in trim_deltas) / len(trim_deltas), 2) if trim_deltas else 0.0,
    })
    mem["sessions"] = mem["sessions"][-30:]
    save_json(mem, path)
    return mem
