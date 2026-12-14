"""Media utilities: 16kHz audio extraction, fast RMS energy, proxy clips, and frame sampling."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np

from moonshot.utils import atomic_write, need_tool


def extract_audio_16k(
    video_path: Path | str,
    out_wav: Path | str,
    start: float | None = None,
    end: float | None = None,
) -> Path:
    """Extract 16kHz mono PCM WAV for fast ASR, energy analysis, and diarization."""
    need_tool("ffmpeg")
    out = Path(out_wav)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.wav")
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if start is not None and start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(video_path)]
    if end is not None:
        dur = end - (start or 0.0)
        if dur > 0:
            cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", str(tmp)]
    subprocess.run(cmd, check=True)
    tmp.replace(out)
    return out


def compute_audio_energy_1s(wav_path: Path | str) -> np.ndarray:
    """Compute per-second RMS dB from a 16kHz mono PCM16 WAV (very fast via numpy)."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    n_sec = len(samples) // sr
    if n_sec == 0:
        return np.zeros(1, dtype=np.float32)
    trimmed = samples[: n_sec * sr].reshape(n_sec, sr)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms)
    return db.astype(np.float32)


def compute_waveform_peaks(wav_path: Path | str, points_per_sec: int = 2) -> list[float]:
    """Compact normalized waveform peaks (0..1) for Clip Review 2.0 timeline UI."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    samples = np.abs(np.frombuffer(raw, dtype=np.int16).astype(np.float32)) / 32768.0
    step = max(1, sr // points_per_sec)
    n_bins = len(samples) // step
    if n_bins == 0:
        return []
    bins = samples[: n_bins * step].reshape(n_bins, step)
    peaks = np.percentile(bins, 95, axis=1)
    return [round(float(x), 3) for x in peaks]


def extract_sample_frames(
    video_path: Path | str,
    out_dir: Path | str,
    duration: float,
    count: int = 8,
    start: float = 0.0,
    end: float | None = None,
) -> list[tuple[float, Path]]:
    """Sample representative frames uniformly across the active portion of the stream."""
    need_tool("ffmpeg")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lo = start + (end - start if end else duration) * 0.12
    hi = (end if end else duration) * 0.88
    if hi <= lo:
        lo, hi = start, max(start + 1.0, end or duration)
    times = np.linspace(lo, hi, max(1, count))
    results: list[tuple[float, Path]] = []
    for idx, t in enumerate(times, 1):
        fp = out / f"sample_{idx:02d}.jpg"
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{t:.2f}",
            "-i", str(video_path),
            "-frames:v", "1",
            "-q:v", "3",
            str(fp),
        ]
        subprocess.run(cmd, check=True)
        if fp.exists():
            results.append((float(t), fp))
    return results


def make_proxy_clip(
    video_path: Path | str,
    out_mp4: Path | str,
    start: float,
    end: float,
    width: int = 854,
    fps: float = 1.0,
) -> Path:
    """Create a compact proxy clip (low fps video + original audio) for fast VLM verification."""
    need_tool("ffmpeg")
    out = Path(out_mp4)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part.mp4")
    dur = max(1.0, end - start)
    vf = f"fps={fps},scale={width}:-2"
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{start:.3f}",
        "-t", f"{dur:.3f}",
        "-i", str(video_path),
        "-vf", vf,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "30",
        "-c:a", "aac", "-b:a", "64k", "-ac", "1",
        "-movflags", "+faststart",
        str(tmp),
    ]
    subprocess.run(cmd, check=True)
    tmp.replace(out)
    return out


def save_energy_csv(db: np.ndarray, path: Path | str, offset: float = 0.0) -> None:
    with atomic_write(path) as f:
        f.write("t,db\n")
        for i, val in enumerate(db):
            f.write(f"{int(i + offset)},{float(val):.2f}\n")
