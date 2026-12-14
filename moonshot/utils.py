"""Common utilities: atomic I/O, timestamps, ffprobe, safe filenames."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def fmt_ts(sec: float, ms: bool = False) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    if ms:
        return f"{h:02d}:{m:02d}:{s:06.3f}"
    return f"{h:02d}:{m:02d}:{int(s):02d}"


def fmt_srt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    total_ms = int(round(sec * 1000))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    m = (total_s // 60) % 60
    h = total_s // 3600
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def parse_ts(val: Any) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if not isinstance(val, str):
        raise ValueError(f"Unsupported timestamp: {val!r}")
    s = val.strip().replace(",", ".")
    if re.fullmatch(r"\d+(\.\d+)?", s):
        return float(s)
    parts = s.split(":")
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    raise ValueError(f"Invalid timestamp string: {val!r}")


def safe_name(text: str, max_len: int = 60) -> str:
    # Strip non-BMP (emojis) and Windows-illegal filename chars
    cleaned = "".join(ch for ch in str(text) if ord(ch) <= 0xFFFF)
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", cleaned).strip(" ._")
    return (cleaned or "clip")[:max_len]


def need_tool(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise RuntimeError(f"找不到必要工具：{name}，請先安裝並加入 PATH。")
    return found


@contextmanager
def atomic_write(path: Path | str, mode: str = "w", encoding: str = "utf-8") -> Iterator[Any]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.part.", dir=str(target.parent))
    tmp_path = Path(tmp)
    try:
        kwargs = {"encoding": encoding} if "b" not in mode else {}
        with os.fdopen(fd, mode, **kwargs) as f:
            yield f
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def save_json(obj: Any, path: Path | str) -> Path:
    target = Path(path)
    with atomic_write(target, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    return target


def load_json(path: Path | str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def probe_media(video_path: Path | str) -> dict[str, Any]:
    need_tool("ffprobe")
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration,size,bit_rate",
        "-show_entries",
        "stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,sample_rate,channels",
        "-of",
        "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True)
    data = json.loads(res.stdout)
    fmt = data.get("format", {})
    vstream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
    astream = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), {})

    def _parse_fps(rate_str: str | None) -> float:
        if not rate_str or rate_str in ("0/0", "0"):
            return 30.0
        if "/" in rate_str:
            a, b = rate_str.split("/", 1)
            return float(a) / float(b) if float(b) else 30.0
        return float(rate_str)

    fps = _parse_fps(vstream.get("r_frame_rate") or vstream.get("avg_frame_rate"))
    return {
        "path": str(Path(video_path).resolve()),
        "duration": float(fmt.get("duration") or 0.0),
        "size": int(fmt.get("size") or 0),
        "width": int(vstream.get("width") or 1920),
        "height": int(vstream.get("height") or 1080),
        "fps": round(fps, 3),
        "video_codec": vstream.get("codec_name", ""),
        "audio_codec": astream.get("codec_name", ""),
        "sample_rate": int(astream.get("sample_rate") or 44100),
        "channels": int(astream.get("channels") or 2),
    }


def video_fingerprint(video_path: Path | str, start: float | None = None, end: float | None = None) -> dict[str, Any]:
    p = Path(video_path).resolve()
    st = p.stat()
    return {
        "video": str(p),
        "size": st.st_size,
        "mtime": int(st.st_mtime),
        "start": start,
        "end": end,
    }
