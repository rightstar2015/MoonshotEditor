"""MoonshotEditor Zero-Touch Pre-Auto & Post-Auto Pipeline Orchestrator."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from moonshot.config import default_workdir, load_config, work_paths
from moonshot.ingest.asr import run_asr
from moonshot.ingest.auto_layout import run_auto_layout
from moonshot.ingest.chat import ingest_chat, load_chat_jsonl
from moonshot.ingest.media import compute_audio_energy_1s, extract_audio_16k, save_energy_csv
from moonshot.intelligence.map_topics import run_map_topics
from moonshot.intelligence.providers import IntelligenceProvider
from moonshot.intelligence.reduce_rank import run_reduce_rank
from moonshot.intelligence.subtitle_polish import polish_subtitles_for_clips
from moonshot.intelligence.verify_av import run_verify_av
from moonshot.render.ffmpeg_render import render_clip
from moonshot.render.otio_export import export_otio, export_premiere_xml_fallback
from moonshot.render.srt_writer import export_clip_srts
from moonshot.speakers.tri_modal import run_tri_modal_speakers
from moonshot.utils import load_json, probe_media, save_json, video_fingerprint


def _emit(step: str, status: str, **extra: Any) -> None:
    print("@@ " + json.dumps({"step": step, "status": status, **extra}, ensure_ascii=False), flush=True)


def run_pre_auto(
    video_path: Path | str,
    workdir: Path | str | None = None,
    config_path: Path | str | None = None,
    chat_file: Path | str | None = None,
    url: str | None = None,
    start: float | None = None,
    end: float | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Run 100% Zero-Touch Pre-Auto stage up to the Single-Gate Review boundary."""
    vp = Path(video_path).resolve()
    cfg = load_config(config_path, hint_dir=vp.parent)
    wdir = Path(workdir).resolve() if workdir else default_workdir(vp, cfg)
    paths = work_paths(wdir)

    _emit("probe", "start")
    t0 = time.time()
    media_info = probe_media(vp)
    fp = video_fingerprint(vp, start=start, end=end)
    eff_start = float(start or 0.0)
    eff_end = float(end) if end is not None else media_info["duration"]
    eff_dur = max(1.0, eff_end - eff_start)

    meta = {
        "source_video": str(vp),
        "fingerprint": fp,
        "media_info": media_info,
        "duration": media_info["duration"],
        "range": [eff_start, eff_end],
        "config_path": cfg.get("_config_path"),
    }
    save_json(meta, paths["meta"])
    _emit("probe", "done", sec=round(time.time() - t0, 2), duration=round(media_info["duration"], 1))

    # 1. Extract 16kHz audio + 1s energy
    if not paths["audio_16k"].exists() or force:
        _emit("audio", "start")
        t1 = time.time()
        extract_audio_16k(vp, paths["audio_16k"], start=start, end=end)
        _emit("audio", "done", sec=round(time.time() - t1, 2))
    else:
        _emit("audio", "skip")
    audio_db = compute_audio_energy_1s(paths["audio_16k"])
    save_energy_csv(audio_db, paths["dir"] / "audio_energy.csv", offset=eff_start)

    # 2. Auto-detect / fetch chat & auto-align chat_offset_sec
    if not paths["chat_meta"].exists() or force:
        _emit("chat", "start")
        t2 = time.time()
        chat_msgs, chat_meta = ingest_chat(
            vp, paths, cfg, duration=media_info["duration"], audio_db=audio_db, chat_file=chat_file, url=url
        )
        _emit("chat", "done", sec=round(time.time() - t2, 2), count=chat_meta["count"], offset=chat_meta["chat_offset_sec"])
    else:
        _emit("chat", "skip")
        chat_msgs = load_chat_jsonl(paths["chat"])
        chat_meta = load_json(paths["chat_meta"])

    # 3. Multimodal Auto-Layout (zero manual box calibration)
    if not paths["layout"].exists() or force:
        _emit("auto_layout", "start")
        t3 = time.time()
        layout = run_auto_layout(vp, paths, cfg, media_info, start=eff_start, end=eff_end)
        _emit("auto_layout", "done", sec=round(time.time() - t3, 2), corner=layout.get("avatar_corner"), warnings=len(layout.get("warnings") or []))
    else:
        _emit("auto_layout", "skip")
        layout = load_json(paths["layout"])

    # 4. Local GPU ASR (SenseVoice / faster-whisper)
    if not paths["transcript"].exists() or force:
        _emit("asr", "start")
        t4 = time.time()
        transcript = run_asr(paths["audio_16k"], paths, cfg, duration=eff_dur, audio_db=audio_db, offset=eff_start)
        _emit("asr", "done", sec=round(time.time() - t4, 2), backend=transcript["backend"], segments=transcript["segment_count"])
    else:
        _emit("asr", "skip")
        transcript = load_json(paths["transcript"])

    provider = IntelligenceProvider(cfg)

    # 5. Map-Reduce Topic Scanning (100% coverage, zero Antigravity quota burn)
    if not paths["topic_map"].exists() or force:
        _emit("map_topics", "start", provider=provider.active_backend)
        t5 = time.time()
        topic_map = run_map_topics(transcript, chat_msgs, chat_meta, paths, cfg, provider)
        _emit("map_topics", "done", sec=round(time.time() - t5, 2), topics=topic_map["topic_count"])
    else:
        _emit("map_topics", "skip")
        topic_map = load_json(paths["topic_map"])

    if not paths["candidates"].exists() or force:
        _emit("reduce_rank", "start")
        t6 = time.time()
        candidates = run_reduce_rank(topic_map, paths, cfg)
        _emit("reduce_rank", "done", sec=round(time.time() - t6, 2), clips=candidates["count"])
    else:
        _emit("reduce_rank", "skip")
        candidates = load_json(paths["candidates"])

    # 6. Proxy Clips + AV Verification + Exception Tagging
    if not paths["verified"].exists() or force:
        _emit("verify_av", "start")
        t7 = time.time()
        verified = run_verify_av(vp, candidates, transcript, layout, paths, cfg, provider)
        _emit("verify_av", "done", sec=round(time.time() - t7, 2), exceptions=verified["total_exceptions"])
    else:
        _emit("verify_av", "skip")
        verified = load_json(paths["verified"])

    # 7. Chat-assisted Subtitle Polishing
    _emit("subtitle_polish", "start")
    t8 = time.time()
    transcript = polish_subtitles_for_clips(verified["clips"], transcript, chat_msgs, chat_meta, paths, provider)
    _emit("subtitle_polish", "done", sec=round(time.time() - t8, 2), polished=transcript.get("polished_count", 0))

    # 8. Optional Tri-Modal Speaker Diarization
    _emit("speakers", "start")
    t9 = time.time()
    spk = run_tri_modal_speakers(vp, paths["audio_16k"], verified["clips"], transcript, paths, cfg, provider)
    _emit("speakers", "done", sec=round(time.time() - t9, 2), enabled=spk.get("enabled", False))

    return {
        "workdir": str(paths["dir"]),
        "provider": provider.active_backend,
        "clips_count": verified["count"],
        "exceptions_count": verified["total_exceptions"],
    }


def run_post_auto(workdir: Path | str, config_path: Path | str | None = None) -> dict[str, Any]:
    """Run 100% Zero-Touch Post-Auto render & OTIO/XML export from approved selections."""
    paths = work_paths(workdir)
    cfg = load_config(config_path, hint_dir=workdir)
    meta = load_json(paths["meta"])
    video_path = meta["source_video"]
    media_info = meta["media_info"]
    layout = load_json(paths["layout"]) if paths["layout"].exists() else {}
    transcript = load_json(paths["transcript"]) if paths["transcript"].exists() else {"segments": []}
    segs = transcript.get("segments") or []

    src_file = paths["selections"] if paths["selections"].exists() else (
        paths["review_state"] if paths["review_state"].exists() else paths["verified"]
    )
    clips = load_json(src_file).get("clips") or []
    selected = [c for c in clips if c.get("selected", True)]

    manifest_clips: dict[str, Any] = {}
    for clip in selected:
        mp4 = render_clip(video_path, clip, layout, paths["clips"], cfg, media_info)
        srt_info = export_clip_srts(clip, segs, paths["clips"], cfg)
        manifest_clips[clip["id"]] = {"mp4": str(mp4), **srt_info}

    manifest = {"source": video_path, "clips": manifest_clips}
    save_json(manifest, paths["manifest"])
    otio_path = export_otio(video_path, selected, manifest, media_info, paths["otio"])
    xml_path = export_premiere_xml_fallback(video_path, selected, media_info, paths["premiere_xml"])
    return {"rendered": len(selected), "manifest": str(paths["manifest"]), "otio": str(otio_path), "xml": str(xml_path)}
