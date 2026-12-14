"""Zero-touch YouTube live chat auto-detection, parsing, and automatic offset alignment."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from moonshot.utils import atomic_write, save_json

YT_ID_RE = re.compile(r"\[([A-Za-z0-9_-]{11})\]")


def find_local_chat_file(video_path: Path | str) -> Path | None:
    """Automatically locate a matching .live_chat.json next to the video."""
    vp = Path(video_path).resolve()
    parent = vp.parent
    direct = vp.with_suffix(".live_chat.json")
    if direct.exists():
        return direct
    alt = parent / f"{vp.stem}.live_chat.json"
    if alt.exists():
        return alt
    # Match by YouTube [VIDEO_ID] tag in filename
    m = YT_ID_RE.search(vp.name)
    if m:
        vid = m.group(1)
        for cand in parent.glob(f"*{vid}*live_chat*.json"):
            return cand
    # Fallback: any single live_chat.json in the same folder
    cands = list(parent.glob("*.live_chat.json"))
    if len(cands) == 1:
        return cands[0]
    return None


def fetch_chat_from_url(url: str, out_dir: Path, cookies_from_browser: str | None = None) -> Path | None:
    """Download YouTube live_chat.json via yt-dlp when no local file exists."""
    out_tmpl = str(out_dir / "fetched_chat.%(ext)s")
    cmd = [
        "yt-dlp",
        "--skip-download",
        "--write-subs",
        "--sub-langs", "live_chat",
        "-o", out_tmpl,
    ]
    if cookies_from_browser:
        cmd += ["--cookies-from-browser", cookies_from_browser]
    cmd.append(url)
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if res.returncode != 0:
        return None
    for p in out_dir.glob("fetched_chat*.json"):
        return p
    return None


def _extract_runs_text(runs: list[dict[str, Any]] | None) -> str:
    if not runs:
        return ""
    parts: list[str] = []
    for r in runs:
        if "text" in r:
            parts.append(r["text"])
        elif "emoji" in r:
            em = r["emoji"]
            sc = (em.get("shortcuts") or [""])[0]
            parts.append(sc or em.get("emojiId", ""))
    return "".join(parts).strip()


def parse_live_chat_json(raw_path: Path | str) -> list[dict[str, Any]]:
    """Parse yt-dlp live_chat.json (JSONL) into normalized chat events."""
    messages: list[dict[str, Any]] = []
    with open(raw_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            replay = obj.get("replayChatItemAction") or {}
            msec = replay.get("videoOffsetTimeMsec")
            if msec is None:
                continue
            t = float(msec) / 1000.0
            if t < 0:
                continue
            for act in replay.get("actions") or []:
                item = (act.get("addChatItemAction") or {}).get("item") or {}
                if "liveChatTextMessageRenderer" in item:
                    r = item["liveChatTextMessageRenderer"]
                    txt = _extract_runs_text((r.get("message") or {}).get("runs"))
                    if txt:
                        messages.append({
                            "t": round(t, 2),
                            "author": (r.get("authorName") or {}).get("simpleText", ""),
                            "text": txt,
                            "type": "text",
                            "amount": "",
                        })
                elif "liveChatPaidMessageRenderer" in item:
                    r = item["liveChatPaidMessageRenderer"]
                    txt = _extract_runs_text((r.get("message") or {}).get("runs"))
                    amt = (r.get("purchaseAmountText") or {}).get("simpleText", "")
                    messages.append({
                        "t": round(t, 2),
                        "author": (r.get("authorName") or {}).get("simpleText", ""),
                        "text": txt,
                        "type": "superchat",
                        "amount": amt,
                    })
                elif "liveChatPaidStickerRenderer" in item:
                    r = item["liveChatPaidStickerRenderer"]
                    amt = (r.get("purchaseAmountText") or {}).get("simpleText", "")
                    messages.append({
                        "t": round(t, 2),
                        "author": (r.get("authorName") or {}).get("simpleText", ""),
                        "text": "[Sticker]",
                        "type": "sticker",
                        "amount": amt,
                    })
    messages.sort(key=lambda m: m["t"])
    return messages


def estimate_chat_offset(
    messages: list[dict[str, Any]],
    audio_db: np.ndarray | None,
    duration: float,
    max_shift: int = 240,
) -> tuple[float, float, str]:
    """Automatically estimate chat_offset_sec by cross-correlating chat bursts with audio loudness.

    Returns: (offset_sec, strength, note)
    """
    if not messages or audio_db is None or len(audio_db) < 120:
        return 0.0, 0.0, "訊號不足，維持 offset=0"
    n = int(min(len(audio_db), max(1, duration)))
    if n < 2 * max_shift:
        max_shift = max(30, n // 4)
    chat_cnt = np.zeros(n, dtype=np.float32)
    for m in messages:
        idx = int(m["t"])
        if 0 <= idx < n:
            chat_cnt[idx] += 1.0
    if chat_cnt.sum() < 25:
        return 0.0, 0.0, "留言過少，維持 offset=0"

    # Relative loudness above local median
    db = audio_db[:n].astype(np.float32)
    med = float(np.median(db))
    loud = np.clip(db - med, 0.0, None)
    k = np.ones(10, dtype=np.float32) / 10.0
    c = np.convolve(chat_cnt, k, mode="same")
    a = np.convolve(loud, k, mode="same")
    if c.std() < 1e-6 or a.std() < 1e-6:
        return 0.0, 0.0, "音量或留言無波動，維持 offset=0"
    c = (c - c.mean()) / c.std()
    a = (a - a.mean()) / a.std()

    shifts = np.arange(-max_shift, max_shift + 1)
    corr = np.array([
        float((c[max(0, s): n + min(0, s)] * a[max(0, -s): n - max(0, s)]).mean())
        for s in shifts
    ])
    med_r = float(np.median(corr))
    mad = float(np.median(np.abs(corr - med_r)) * 1.4826)
    best_idx = int(np.argmax(corr))
    best_shift = int(shifts[best_idx])
    strength = float((corr[best_idx] - med_r) / mad) if mad > 1e-9 else 0.0

    # Within +-30s is normal viewer reaction lag; only auto-apply larger verified shifts
    if abs(best_shift) > 30 and strength >= 4.0:
        offset = float(-best_shift)
        return offset, round(strength, 2), f"自動偵測並套用時間差 {offset:+.0f} 秒（強度 {strength:.1f}）"
    return 0.0, round(strength, 2), f"時間已對齊（位移 {best_shift:+d} 秒，強度 {strength:.1f}）"


def ingest_chat(
    video_path: Path | str,
    paths: dict[str, Path],
    cfg: dict[str, Any],
    duration: float,
    audio_db: np.ndarray | None = None,
    chat_file: Path | str | None = None,
    url: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Full auto chat ingest + offset alignment -> writes chat.jsonl & chat_meta.json."""
    ccfg = cfg.get("chat", {})
    src_path: Path | None = Path(chat_file) if chat_file else None
    if not src_path and ccfg.get("auto_detect", True):
        src_path = find_local_chat_file(video_path)
    if not src_path and url:
        src_path = fetch_chat_from_url(url, paths["dir"], ccfg.get("cookies_from_browser"))

    if not src_path or not src_path.exists():
        meta = {"source": None, "count": 0, "chat_offset_sec": 0.0, "strength": 0.0, "note": "未找到聊天室檔案"}
        save_json(meta, paths["chat_meta"])
        with atomic_write(paths["chat"]) as f:
            f.write("")
        return [], meta

    messages = parse_live_chat_json(src_path)
    configured_offset = ccfg.get("chat_offset_sec")
    if configured_offset is not None:
        offset = float(configured_offset)
        strength = 0.0
        note = f"使用設定檔指定的 offset={offset:+.1f} 秒"
    elif ccfg.get("auto_offset", True):
        offset, strength, note = estimate_chat_offset(messages, audio_db, duration)
    else:
        offset, strength, note = 0.0, 0.0, "已關閉自動對齊"

    with atomic_write(paths["chat"]) as f:
        for m in messages:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    meta = {
        "source": str(src_path.resolve()),
        "count": len(messages),
        "chat_offset_sec": offset,
        "strength": strength,
        "note": note,
    }
    save_json(meta, paths["chat_meta"])
    return messages, meta


def load_chat_jsonl(path: Path | str) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    out: list[dict[str, Any]] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
