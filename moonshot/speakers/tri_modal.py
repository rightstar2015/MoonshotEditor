"""Tri-modal speaker diarization & fusion for multi-person collab streams.

Combines:
  1. Acoustic diarization (pyannote.audio when installed)
  2. Visual voice-chat avatar glow detection (only decodes candidate windows at 10fps)
  3. LLM conversational repair (uses dialogue turn-taking & names to fix uncertain lines)

Any remaining unknown clusters get 5-second solo audio samples saved to speaker_samples/
so the editor can name them in 10 seconds inside the Single-Gate Review page.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from moonshot.intelligence.providers import IntelligenceProvider
from moonshot.utils import need_tool, save_json


def detect_avatar_glow(
    video_path: Path | str,
    avatar_boxes: dict[str, list[int]],
    start: float,
    end: float,
    fps: float = 5.0,
) -> list[dict[str, Any]]:
    """Detect which Discord/voice-chat avatar is lit during [start, end] by brightness & green border."""
    if not avatar_boxes:
        return []
    need_tool("ffmpeg")
    dur = max(1.0, end - start)
    # Sample frames at low fps via ffmpeg raw RGB pipe (fast)
    turns: list[dict[str, Any]] = []
    # For each speaker box, crop via ffmpeg to tiny 32x32 RGB stream and measure luma + green ring
    series: dict[str, np.ndarray] = {}
    for name, box in avatar_boxes.items():
        x, y, w, h = [int(v) for v in box]
        cmd = [
            "ffmpeg", "-v", "error",
            "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
            "-i", str(video_path),
            "-vf", f"fps={fps},crop={w}:{h}:{x}:{y},scale=32:32",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        raw = subprocess.run(cmd, capture_output=True).stdout
        frame_bytes = 32 * 32 * 3
        n_frames = len(raw) // frame_bytes
        if n_frames < 5:
            continue
        arr = np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, 32, 32, 3).astype(np.float32)
        luma = arr.mean(axis=(1, 2, 3))
        # Green border score (Discord speaking ring)
        border = np.concatenate([arr[:, :3, :, :], arr[:, -3:, :, :]], axis=1)
        green = np.clip(border[:, :, :, 1] - np.maximum(border[:, :, :, 0], border[:, :, :, 2]), 0, 255).mean(axis=(1, 2))
        signal = (luma - np.median(luma)) / (np.std(luma) + 1e-6) + 1.5 * (green / (np.max(green) + 1e-6))
        # Adaptive threshold (midpoint of 20th and 85th percentiles)
        lo, hi = np.percentile(signal, 20), np.percentile(signal, 85)
        if hi - lo < 0.45:
            continue  # occluded or inactive box
        series[name] = signal > (lo + 0.55 * (hi - lo))

    if not series:
        return []

    n_steps = min(len(v) for v in series.values())
    dt = 1.0 / fps
    for name, active in series.items():
        cur_start = None
        for i in range(n_steps):
            if active[i] and cur_start is None:
                cur_start = start + i * dt
            elif not active[i] and cur_start is not None:
                seg_end = start + i * dt
                if seg_end - cur_start >= 0.2:
                    turns.append({"start": round(cur_start, 2), "end": round(seg_end, 2), "speaker": name, "source": "avatar"})
                cur_start = None
        if cur_start is not None:
            turns.append({"start": round(cur_start, 2), "end": round(end, 2), "speaker": name, "source": "avatar"})
    return turns


def run_acoustic_diarization(wav_path: Path | str, num_speakers: int | None = None) -> list[dict[str, Any]]:
    """Run pyannote.audio diarization if installed; returns empty list gracefully otherwise."""
    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError:
        return []
    try:
        pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token=True)
        if torch.cuda.is_available():
            pipe.to(torch.device("cuda"))
        kwargs = {"num_speakers": int(num_speakers)} if num_speakers else {}
        res = pipe(str(wav_path), **kwargs)
        ann = getattr(res, "speaker_diarization", res)
        return [
            {"start": round(t.start, 2), "end": round(t.end, 2), "speaker": spk, "source": "acoustic"}
            for t, _, spk in ann.itertracks(yield_label=True)
        ]
    except Exception:
        return []


def extract_speaker_samples(
    wav_path: Path | str,
    turns: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Export one 5-second solo audio sample per unknown cluster for 10-second naming in Clip Review 2.0."""
    by_spk: dict[str, list[dict[str, Any]]] = {}
    for t in turns:
        by_spk.setdefault(t["speaker"], []).append(t)

    samples: dict[str, dict[str, Any]] = {}
    for spk, spk_turns in by_spk.items():
        best = max(spk_turns, key=lambda x: x["end"] - x["start"])
        dur = min(6.0, max(2.0, best["end"] - best["start"]))
        sample_wav = out_dir / f"{spk}.wav"
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{best['start']:.2f}", "-t", f"{dur:.2f}",
            "-i", str(wav_path),
            str(sample_wav),
        ]
        subprocess.run(cmd, check=False)
        samples[spk] = {
            "total_sec": round(sum(x["end"] - x["start"] for x in spk_turns), 1),
            "sample_start": best["start"],
            "sample_path": str(sample_wav) if sample_wav.exists() else None,
        }
    return samples


def run_tri_modal_speakers(
    video_path: Path | str,
    wav_path: Path | str,
    clips: list[dict[str, Any]],
    transcript: dict[str, Any],
    paths: dict[str, Path],
    cfg: dict[str, Any],
    provider: IntelligenceProvider,
) -> dict[str, Any]:
    scfg = cfg.get("speakers", {})
    if not scfg.get("enabled", False):
        out = {"enabled": False, "clusters": {}, "uncertain_count": 0}
        save_json(out, paths["speakers"])
        return out

    avatar_boxes = scfg.get("avatar_boxes") or {}
    avatar_turns: list[dict[str, Any]] = []
    if avatar_boxes:
        for c in clips:
            c_segs = c.get("segments") or []
            if c_segs:
                a, b = max(0.0, float(c_segs[0]["in"]) - 10.0), float(c_segs[-1]["out"]) + 10.0
                avatar_turns.extend(detect_avatar_glow(video_path, avatar_boxes, a, b))

    acoustic_turns = run_acoustic_diarization(wav_path, scfg.get("count"))
    samples = extract_speaker_samples(wav_path, acoustic_turns, paths["speaker_samples"]) if acoustic_turns else {}

    # Assign speaker per transcript segment (priority: solo avatar -> acoustic -> uncertain '?')
    segs = transcript.get("segments") or []
    uncertain = 0
    for s in segs:
        sa, sb = float(s["start"]), float(s["end"])
        av_hits = {t["speaker"] for t in avatar_turns if min(sb, t["end"]) - max(sa, t["start"]) > 0.15}
        if len(av_hits) == 1:
            s["speaker"] = next(iter(av_hits))
            continue
        ac_talk: dict[str, float] = {}
        for t in acoustic_turns:
            ov = min(sb, t["end"]) - max(sa, t["start"])
            if ov > 0:
                ac_talk[t["speaker"]] = ac_talk.get(t["speaker"], 0.0) + ov
        if ac_talk:
            top = max(ac_talk, key=lambda k: ac_talk[k])
            if ac_talk[top] / sum(ac_talk.values()) >= 0.55:
                s["speaker"] = top
            else:
                s["speaker"] = "?"
                uncertain += 1
        elif av_hits:
            s["speaker"] = "?"
            uncertain += 1

    # Stage 3: LLM conversational repair on uncertain '?' segments inside candidate clips
    if scfg.get("llm_repair", True) and provider.active_backend != "heuristic" and uncertain > 0:
        names = scfg.get("names") or list(samples.keys())
        for c in clips:
            c_segs = c.get("segments") or []
            if not c_segs:
                continue
            a, b = float(c_segs[0]["in"]), float(c_segs[-1]["out"])
            idxs = [i for i, s in enumerate(segs) if s["end"] >= a and s["start"] <= b]
            if not any(segs[i].get("speaker") == "?" for i in idxs):
                continue
            dialog = [{"i": i, "spk": segs[i].get("speaker") or "?", "text": segs[i]["text"]} for i in idxs[:40]]
            prompt = f"""以下是多人連動直播的對話草稿，候選說話者：{names}。
請依對話上下句問答與口氣，修補標為 "?" 的說話者。
回傳 JSON：{{"repairs": [{{"i": 10, "speaker": "名字"}}]}}

對話：
{dialog}
"""
            res = provider.generate_json(prompt, system="你是多人連動字幕校對員，依對話脈絡判斷說話者。")
            if res and isinstance(res.get("repairs"), list):
                for r in res["repairs"]:
                    i, spk = r.get("i"), r.get("speaker")
                    if isinstance(i, int) and 0 <= i < len(segs) and spk in names:
                        segs[i]["speaker"] = spk
                        uncertain = max(0, uncertain - 1)

    save_json(transcript, paths["transcript"])
    out = {
        "enabled": True,
        "avatar_turns": len(avatar_turns),
        "acoustic_turns": len(acoustic_turns),
        "clusters": samples,
        "uncertain_count": uncertain,
    }
    save_json(out, paths["speakers"])
    return out
