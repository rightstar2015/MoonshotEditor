"""Stage 2 AV Verification: generate 480p proxy clips, verify with VLM/audio cues, and flag Single-Gate exceptions."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from moonshot.ingest.media import make_proxy_clip
from moonshot.intelligence.providers import IntelligenceProvider
from moonshot.utils import fmt_ts, need_tool, save_json


def _extract_clip_keyframes(video_path: Path | str, out_dir: Path, clip_id: str, start: float, end: float) -> list[Path]:
    need_tool("ffmpeg")
    dur = max(1.0, end - start)
    times = [start + dur * r for r in (0.15, 0.5, 0.85)]
    frames: list[Path] = []
    for i, t in enumerate(times, 1):
        fp = out_dir / f"{clip_id}_kf{i}.jpg"
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{t:.2f}",
            "-i", str(video_path),
            "-frames:v", "1",
            "-vf", "scale=640:-2",
            "-q:v", "4",
            str(fp),
        ]
        subprocess.run(cmd, check=True)
        if fp.exists():
            frames.append(fp)
    return frames


def run_verify_av(
    video_path: Path | str,
    candidates: dict[str, Any],
    transcript: dict[str, Any],
    layout: dict[str, Any],
    paths: dict[str, Path],
    cfg: dict[str, Any],
    provider: IntelligenceProvider,
) -> dict[str, Any]:
    icfg = cfg.get("intelligence", {})
    p_width = int(icfg.get("proxy_width", 854))
    p_fps = float(icfg.get("proxy_fps", 1.0))
    max_proxies = int(icfg.get("max_proxy_candidates", 15))
    segs = transcript.get("segments") or []

    layout_warnings = layout.get("warnings") or []
    verified_clips: list[dict[str, Any]] = []

    for idx, clip in enumerate(candidates.get("clips") or []):
        c = dict(clip)
        c_segs = c.get("segments") or []
        if not c_segs:
            continue
        a = float(c_segs[0]["in"])
        b = float(c_segs[-1]["out"])

        # Cut compact 480p proxy clip into scratch_dir/proxies/
        if idx < max_proxies:
            proxy_path = paths["proxies"] / f"{c['id']}_proxy.mp4"
            if not proxy_path.exists():
                make_proxy_clip(video_path, proxy_path, a, b, width=p_width, fps=p_fps)
            c["proxy_video"] = str(proxy_path)

        exceptions = list(c.get("exceptions") or [])
        local_segs = [s for s in segs if s["end"] >= a and s["start"] <= b]

        # Flag low-confidence subtitles inside this clip for Single-Gate Exception-Only review
        for s in local_segs:
            if s.get("low_confidence"):
                exceptions.append({
                    "kind": "low_conf_subtitle",
                    "severity": "warn",
                    "at": s["start"],
                    "clip_id": c["id"],
                    "message": f"字幕低信心（{s.get('low_confidence_reason', '語音模糊')}）：{s['text']}",
                    "suggestion": "請在審核頁快速確認或修正這句字幕",
                    "resolved": False,
                })

        # Flag layout warnings on vertical clips
        if c.get("format") == "vertical" and layout_warnings:
            exceptions.append({
                "kind": "layout_warning",
                "severity": "warn",
                "at": a,
                "clip_id": c["id"],
                "message": layout_warnings[0],
                "suggestion": "確認預覽裁切框是否切到模型或遊戲重點",
                "resolved": False,
            })

        # Trim sanity check: clip cut in the middle of a spoken sentence
        if local_segs:
            if local_segs[0]["start"] < a - 0.8:
                exceptions.append({
                    "kind": "trim_warning",
                    "severity": "warn",
                    "at": a,
                    "clip_id": c["id"],
                    "message": f"進點可能切在句子中間（原句起點 {fmt_ts(local_segs[0]['start'])}）",
                    "suggestion": "可一鍵對齊句子邊界",
                    "resolved": False,
                })

        # Optional VLM verification when local Ollama vision or Gemini API is active
        if provider.active_backend != "heuristic" and idx < max_proxies:
            kfs = _extract_clip_keyframes(video_path, paths["frames"], c["id"], a, b)
            txt_block = "\n".join(f"[{fmt_ts(s['start'])}] {s['text']}" for s in local_segs[:40])
            prompt = f"""檢視這個精華候選片段（{c['id']}，{fmt_ts(a)}–{fmt_ts(b)}，格式 {c['format']}）的關鍵幀與逐字稿。
請以 JSON 回覆：
{{
  "keep": true,
  "verdict": "一句話說明畫面與語氣是否夠精彩",
  "recommended_crop": "game | face | game_pip | wide",
  "better_title": "更吸睛的繁體中文標題（15字內）"
}}

逐字稿：
{txt_block}
"""
            res = provider.generate_json(prompt, images=kfs)
            if res:
                c["av_verified"] = True
                c["av_verdict"] = str(res.get("verdict") or "")
                if res.get("better_title"):
                    c["title"] = str(res["better_title"])[:40]
                rec_crop = res.get("recommended_crop")
                if c["format"] == "vertical" and rec_crop in ("game", "face", "game_pip", "wide"):
                    for seg_item in c["segments"]:
                        seg_item["crop"] = rec_crop
                if res.get("keep") is False:
                    c["selected"] = False
                    c["confidence"] = "低"
        else:
            # Local audio-event based dynamic crop suggestion
            has_loud = any("LOUD_REACTION" in (s.get("events") or []) or "LAUGHTER" in (s.get("events") or []) for s in local_segs)
            c["av_verified"] = False
            c["av_verdict"] = "偵測到高能量反應／笑聲" if has_loud else "待審核頁快速確認語氣"

        c["exceptions"] = exceptions
        verified_clips.append(c)

    out = {
        "provider": provider.active_backend,
        "count": len(verified_clips),
        "total_exceptions": sum(len(c.get("exceptions") or []) for c in verified_clips),
        "clips": verified_clips,
    }
    save_json(out, paths["verified"])
    return out
