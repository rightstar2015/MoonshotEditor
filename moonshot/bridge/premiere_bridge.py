"""Premiere Pro 2024 Bridge job builder & command queue (shared with Clip Review 2.0 HTTP server)."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any


class PremiereBridgeQueue:
    """Thread-safe local command queue polled by the Premiere Pro 2024 CEP panel."""

    def __init__(self) -> None:
        self.pending: list[dict[str, Any]] = []
        self.results: dict[str, dict[str, Any]] = {}
        self.last_heartbeat: float = 0.0
        self.premiere_info: dict[str, Any] = {}

    def heartbeat(self, info: dict[str, Any] | None = None) -> None:
        self.last_heartbeat = time.time()
        if info:
            self.premiere_info = info

    def is_connected(self) -> bool:
        return (time.time() - self.last_heartbeat) < 8.0

    def enqueue_deliver_package(
        self,
        video_path: Path | str,
        clips: list[dict[str, Any]],
        manifest: dict[str, Any],
        cfg: dict[str, Any],
    ) -> dict[str, Any]:
        bcfg = cfg.get("premiere_bridge", {})
        scfg = cfg.get("speakers", {})
        job_id = f"job_{uuid.uuid4().hex[:8]}"
        job = {
            "job_id": job_id,
            "action": "deliver_package",
            "created_at": time.time(),
            "bin_name": f"MoonshotEditor_{time.strftime('%Y%m%d_%H%M')}",
            "source_video": str(Path(video_path).resolve()),
            "avatar_assets": scfg.get("avatar_assets") or {},
            "avatar_track_start": int(bcfg.get("avatar_track_start", 3)),
            "subtitle_track_start": int(bcfg.get("subtitle_track_start", 5)),
            "default_mogrt": bcfg.get("default_mogrt"),
            "clips": [],
        }
        m_clips = manifest.get("clips") or {}
        for c in clips:
            if not c.get("selected", True):
                continue
            mc = m_clips.get(c["id"], {})
            job["clips"].append({
                "id": c["id"],
                "format": c["format"],
                "title": c.get("title", c["id"]),
                "header_title": c.get("header_title", ""),
                "segments": c.get("segments") or [],
                "notes": c.get("notes") or [],
                "rendered_mp4": mc.get("mp4"),
                "main_srt": mc.get("main_srt"),
                "speaker_srts": mc.get("speaker_srts") or {},
            })
        self.pending.append(job)
        return job

    def pop_next(self) -> dict[str, Any] | None:
        return self.pending.pop(0) if self.pending else None

    def ack(self, job_id: str, ok: bool, detail: str = "") -> None:
        self.results[job_id] = {"ok": ok, "detail": detail, "ts": time.time()}
