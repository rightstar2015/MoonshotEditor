"""Zero-touch Auto-Layout: detect game region and Live2D avatar face region automatically."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from moonshot.ingest.media import extract_sample_frames
from moonshot.utils import save_json


def _clamp_box(x: int, y: int, w: int, h: int, img_w: int, img_h: int) -> list[int]:
    w = max(64, min(int(w), img_w))
    h = max(64, min(int(h), img_h))
    x = max(0, min(int(x), img_w - w))
    y = max(0, min(int(y), img_h - h))
    # Even dimensions for H.264 compatibility
    w = w - (w % 2)
    h = h - (h % 2)
    return [x, y, w, h]


def _detect_regions_from_frames(frame_paths: list[Path], img_w: int, img_h: int) -> dict[str, Any]:
    """Use temporal variance & corner motion density across sampled frames to find game & Live2D face."""
    # Downscale to 320x180 for fast, noise-resistant spatial analysis
    sw, sh = 320, 180
    stack = []
    for fp in frame_paths:
        with Image.open(fp) as im:
            arr = np.asarray(im.convert("RGB").resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32)
            stack.append(arr)
    imgs = np.stack(stack, axis=0)  # (N, H, W, 3)

    # Temporal standard deviation per pixel (high in dynamic game/avatar areas, low in static overlays)
    t_std = np.std(imgs, axis=0).mean(axis=2)  # (H, W)
    active_mask = t_std > max(6.0, float(np.percentile(t_std, 45)))

    # Active bounding box of dynamic content
    ys, xs = np.where(active_mask)
    if len(xs) > 100:
        gx0, gx1 = int(np.percentile(xs, 3)), int(np.percentile(xs, 97))
        gy0, gy1 = int(np.percentile(ys, 3)), int(np.percentile(ys, 97))
    else:
        gx0, gy0, gx1, gy1 = 0, 0, sw, sh

    sx, sy = img_w / sw, img_h / sh
    active_box = _clamp_box(
        int(gx0 * sx), int(gy0 * sy),
        int((gx1 - gx0) * sx), int((gy1 - gy0) * sy),
        img_w, img_h,
    )

    # Check 4 corner quadrants (typical Vtuber Live2D avatar placements)
    # Bottom-right and bottom-left are most common in gaming/chatting streams.
    corners = {
        "bottom_right": (int(sw * 0.68), int(sh * 0.42), sw, sh),
        "bottom_left": (0, int(sh * 0.42), int(sw * 0.32), sh),
        "top_right": (int(sw * 0.72), 0, sw, int(sh * 0.48)),
        "top_left": (0, 0, int(sw * 0.28), int(sh * 0.48)),
    }
    # A Vtuber avatar has consistent colorful edges (high spatial gradient) + moderate temporal motion
    mean_img = imgs.mean(axis=0)
    gx_grad = np.abs(np.diff(mean_img, axis=1, prepend=mean_img[:, :1, :])).mean(axis=2)
    gy_grad = np.abs(np.diff(mean_img, axis=0, prepend=mean_img[:1, :, :])).mean(axis=2)
    edge_map = gx_grad + gy_grad

    best_corner = "bottom_right"
    best_score = -1.0
    for name, (x0, y0, x1, y1) in corners.items():
        # Bias slightly toward bottom corners where Live2D models almost always stand
        prior = 1.25 if "bottom" in name else 0.85
        patch_edge = float(edge_map[y0:y1, x0:x1].mean())
        patch_motion = float(t_std[y0:y1, x0:x1].mean())
        score = prior * (patch_edge * 0.6 + min(patch_motion, 35.0) * 0.4)
        if score > best_score:
            best_score = score
            best_corner = name

    cx0, cy0, cx1, cy1 = corners[best_corner]
    # Target near-square crop for Shorts content window (1080x1168 aspect ~0.92)
    face_box = _clamp_box(
        int(cx0 * sx), int(cy0 * sy),
        int((cx1 - cx0) * sx), int((cy1 - cy0) * sy),
        img_w, img_h,
    )

    # Game box: center-weighted near-square region inside active_box, avoiding the avatar corner if full-screen
    ax, ay, aw, ah = active_box
    target_w = min(aw, int(ah * 1.15))
    if "right" in best_corner:
        game_x = ax
    elif "left" in best_corner:
        game_x = ax + max(0, aw - target_w)
    else:
        game_x = ax + max(0, (aw - target_w) // 2)
    game_box = _clamp_box(game_x, ay, target_w, ah, img_w, img_h)

    # Detect if multiple distinct layouts exist (high frame-to-frame global histogram difference)
    diffs = [float(np.abs(imgs[i] - imgs[i - 1]).mean()) for i in range(1, len(imgs))]
    layout_shift = max(diffs) if diffs else 0.0
    warnings: list[str] = []
    confidence = 0.82
    if best_score < 8.0:
        confidence = 0.55
        warnings.append("Live2D 臉部框信心偏低，建議在審核頁快速確認裁切框")
    if layout_shift > 55.0:
        warnings.append("偵測到直播中段有大幅畫面版型切換（如雜談切遊戲），請留意部分片段的裁切")

    return {
        "presets": {
            "game": game_box,
            "face": face_box,
            "game_pip": [0, 0, img_w, img_h],
            "wide": [0, 0, img_w, img_h],
        },
        "avatar_corner": best_corner,
        "confidence": round(confidence, 2),
        "warnings": warnings,
    }


def _draw_preview(sample_frame: Path, presets: dict[str, list[int]], out_path: Path) -> None:
    with Image.open(sample_frame).convert("RGB") as im:
        draw = ImageDraw.Draw(im)
        colors = {"game": "#22c55e", "face": "#f59e0b"}
        for name, col in colors.items():
            box = presets.get(name)
            if not box:
                continue
            x, y, w, h = box
            draw.rectangle([x, y, x + w, y + h], outline=col, width=6)
            draw.rectangle([x, max(0, y - 34), x + 160, y], fill=col)
            draw.text((x + 10, max(2, y - 28)), name.upper(), fill="#000000")
        im.save(out_path, quality=85)


def run_auto_layout(
    video_path: Path | str,
    paths: dict[str, Path],
    cfg: dict[str, Any],
    media_info: dict[str, Any],
    start: float = 0.0,
    end: float | None = None,
) -> dict[str, Any]:
    """Run zero-touch Auto-Layout and write auto_layout.json + preview image."""
    lcfg = cfg.get("auto_layout", {})
    img_w = int(media_info["width"])
    img_h = int(media_info["height"])

    if not lcfg.get("enabled", True):
        result = {
            "presets": lcfg.get("fallback_presets", {}),
            "avatar_corner": "manual",
            "confidence": 1.0,
            "warnings": [],
            "preview_image": None,
        }
        save_json(result, paths["layout"])
        return result

    samples = extract_sample_frames(
        video_path,
        paths["frames"],
        duration=media_info["duration"],
        count=int(lcfg.get("sample_count", 8)),
        start=start,
        end=end,
    )
    frame_paths = [p for _, p in samples]
    if not frame_paths:
        result = {
            "presets": lcfg.get("fallback_presets", {}),
            "avatar_corner": "fallback",
            "confidence": 0.4,
            "warnings": ["無法抽取代表幀，已退回預設裁切框"],
            "preview_image": None,
        }
        save_json(result, paths["layout"])
        return result

    detected = _detect_regions_from_frames(frame_paths, img_w, img_h)
    preview_path = paths["frames"] / "auto_layout_preview.jpg"
    _draw_preview(frame_paths[len(frame_paths) // 2], detected["presets"], preview_path)
    detected["preview_image"] = str(preview_path)
    detected["sample_frames"] = [{"t": round(t, 2), "path": str(p)} for t, p in samples]
    save_json(detected, paths["layout"])
    return detected
