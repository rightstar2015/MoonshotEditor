"""Single-pass FFmpeg renderer: vertical template / horizontal cuts + -14 LUFS loudness normalization."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from moonshot.utils import need_tool, safe_name


def _resolve_crop(crop: str | list[int] | None, presets: dict[str, list[int]], src_w: int, src_h: int) -> list[int]:
    if isinstance(crop, list) and len(crop) == 4:
        return [int(x) for x in crop]
    if isinstance(crop, str) and crop in presets:
        return [int(x) for x in presets[crop]]
    return [0, 0, src_w, src_h]


def render_clip(
    video_path: Path | str,
    clip: dict[str, Any],
    layout: dict[str, Any],
    out_dir: Path,
    cfg: dict[str, Any],
    media_info: dict[str, Any],
) -> Path:
    need_tool("ffmpeg")
    rcfg = cfg.get("render", {})
    lcfg = cfg.get("auto_layout", {})
    presets = layout.get("presets") or lcfg.get("fallback_presets") or {}
    src_w, src_h = int(media_info["width"]), int(media_info["height"])
    target_lufs = float(rcfg.get("target_lufs", -14.0))
    fade_s = float(rcfg.get("fade_ms", 12)) / 1000.0

    segs = clip.get("segments") or []
    if not segs:
        raise ValueError(f"Clip {clip['id']} has no segments")

    base_name = f"{clip['id']}_{safe_name(clip.get('title', 'clip'), 36)}"
    out_mp4 = out_dir / f"{base_name}.mp4"
    tmp_mp4 = out_mp4.with_suffix(".part.mp4")

    cmd = ["ffmpeg", "-y", "-v", "error"]
    for s in segs:
        a, b = float(s["in"]), float(s["out"])
        cmd += ["-ss", f"{a:.3f}", "-t", f"{max(0.1, b - a):.3f}", "-i", str(video_path)]

    is_vert = clip.get("format") == "vertical"
    tpl_png = lcfg.get("template_png")
    has_tpl = is_vert and tpl_png and Path(tpl_png).exists()
    if has_tpl:
        cmd += ["-i", str(tpl_png)]

    v_w, v_h = rcfg.get("vertical_size", [1080, 1920])
    box = lcfg.get("content_box", [0, 376, 1080, 1168])
    bx, by, bw, bh = [int(x) for x in box]

    filters: list[str] = []
    v_labels: list[str] = []
    a_labels: list[str] = []

    for i, s in enumerate(segs):
        dur = max(0.1, float(s["out"]) - float(s["in"]))
        if is_vert:
            cx, cy, cw, ch = _resolve_crop(s.get("crop"), presets, src_w, src_h)
            filters.append(
                f"[{i}:v]crop={cw}:{ch}:{cx}:{cy},"
                f"scale={bw}:{bh}:force_original_aspect_ratio=increase,"
                f"crop={bw}:{bh},setsar=1[v{i}]"
            )
        else:
            filters.append(f"[{i}:v]setsar=1[v{i}]")
        v_labels.append(f"[v{i}]")

        fade_out_st = max(0.0, dur - fade_s)
        filters.append(
            f"[{i}:a]afade=t=in:st=0:d={fade_s:.3f},afade=t=out:st={fade_out_st:.3f}:d={fade_s:.3f}[a{i}]"
        )
        a_labels.append(f"[a{i}]")

    n = len(segs)
    if n > 1:
        filters.append(f"{''.join(v_labels)}concat=n={n}:v=1:a=0[vcat]")
        filters.append(f"{''.join(a_labels)}concat=n={n}:v=0:a=1[acat]")
    else:
        filters.append("[v0]copy[vcat]")
        filters.append("[a0]acopy[acat]")

    if is_vert:
        filters.append(f"color=c=black:s={v_w}x{v_h}[bg]")
        filters.append(f"[bg][vcat]overlay={bx}:{by}:shortest=1[vcomp]")
        if has_tpl:
            filters.append(f"[vcomp][{n}:v]overlay=0:0:shortest=1[vout]")
        else:
            filters.append("[vcomp]copy[vout]")
    else:
        filters.append("[vcat]copy[vout]")

    filters.append(f"[acat]loudnorm=I={target_lufs}:TP=-1.5:LRA=11[aout]")

    cmd += [
        "-filter_complex", ";".join(filters),
        "-map", "[vout]",
        "-map", "[aout]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",
        str(tmp_mp4),
    ]
    subprocess.run(cmd, check=True)
    tmp_mp4.replace(out_mp4)
    return out_mp4
