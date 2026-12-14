"""OpenTimelineIO (.otio) interchange export + Premiere FCP7 XML fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import quote
from xml.sax.saxutils import escape

from moonshot.utils import atomic_write, save_json


def export_otio(
    video_path: Path | str,
    clips: list[dict[str, Any]],
    manifest: dict[str, Any],
    media_info: dict[str, Any],
    out_path: Path,
) -> Path:
    """Write standard OpenTimelineIO 1.0 JSON schema (works with or without opentimelineio pkg)."""
    fps = float(media_info.get("fps") or 60.0)
    src_url = "file:///" + quote(str(Path(video_path).resolve()).replace("\\", "/"), safe=":/")

    tracks = []
    for clip in clips:
        if not clip.get("selected", True):
            continue
        children = []
        for seg in clip.get("segments") or []:
            a, b = float(seg["in"]), float(seg["out"])
            children.append({
                "OTIO_SCHEMA": "Clip.2",
                "name": f"{clip['id']}_{clip.get('title', '')}",
                "media_reference": {
                    "OTIO_SCHEMA": "ExternalReference.1",
                    "target_url": src_url,
                },
                "source_range": {
                    "OTIO_SCHEMA": "TimeRange.1",
                    "start_time": {"OTIO_SCHEMA": "RationalTime.1", "value": round(a * fps), "rate": fps},
                    "duration": {"OTIO_SCHEMA": "RationalTime.1", "value": round((b - a) * fps), "rate": fps},
                },
                "metadata": {
                    "moonshot": {
                        "clip_id": clip["id"],
                        "format": clip["format"],
                        "crop": seg.get("crop", "wide"),
                        "notes": clip.get("notes") or [],
                        "srts": (manifest.get("clips") or {}).get(clip["id"], {}).get("srts", {}),
                    }
                },
            })
        tracks.append({
            "OTIO_SCHEMA": "Track.1",
            "name": f"{clip['id']}_{clip.get('title', '')}",
            "kind": "Video",
            "children": children,
        })

    otio_doc = {
        "OTIO_SCHEMA": "Timeline.1",
        "name": f"MoonshotEditor_{Path(video_path).stem}",
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "tracks",
            "children": tracks,
        },
    }
    return save_json(otio_doc, out_path)


def export_premiere_xml_fallback(
    video_path: Path | str,
    clips: list[dict[str, Any]],
    media_info: dict[str, Any],
    out_path: Path,
) -> Path:
    """Minimal FCP7 xmeml v4 fallback when Premiere Pro 2024 Bridge is not running."""
    fps = int(round(float(media_info.get("fps") or 60.0)))
    w, h = int(media_info.get("width") or 1920), int(media_info.get("height") or 1080)
    src_uri = "file://localhost/" + quote(str(Path(video_path).resolve()).replace("\\", "/"), safe=":/")
    src_name = escape(Path(video_path).name)

    seqs_xml: list[str] = []
    for clip in clips:
        if not clip.get("selected", True):
            continue
        title = escape(f"{clip['id']}_{clip.get('title', 'clip')}")
        items_xml = []
        cursor = 0
        for idx, seg in enumerate(clip.get("segments") or [], 1):
            in_f = int(round(float(seg["in"]) * fps))
            out_f = int(round(float(seg["out"]) * fps))
            dur_f = max(1, out_f - in_f)
            items_xml.append(
                f"""          <clipitem id="{clip['id']}_v{idx}">
            <name>{title}</name>
            <start>{cursor}</start>
            <end>{cursor + dur_f}</end>
            <in>{in_f}</in>
            <out>{out_f}</out>
            <file id="src_main">
              <name>{src_name}</name>
              <pathurl>{src_uri}</pathurl>
              <rate><timebase>{fps}</timebase><ntsc>FALSE</ntsc></rate>
            </file>
          </clipitem>"""
            )
            cursor += dur_f

        markers_xml = []
        for n in clip.get("notes") or []:
            at_f = max(0, int(round((float(n["at"]) - float(clip["segments"][0]["in"])) * fps)))
            markers_xml.append(
                f"      <marker><name>{escape(str(n['text']))}</name><in>{at_f}</in><out>-1</out></marker>"
            )

        seqs_xml.append(
            f"""    <sequence id="seq_{clip['id']}">
      <name>{title}</name>
      <duration>{cursor}</duration>
      <rate><timebase>{fps}</timebase><ntsc>FALSE</ntsc></rate>
      <media>
        <video>
          <format><samplecharacteristics><width>{w}</width><height>{h}</height></samplecharacteristics></format>
          <track>
{chr(10).join(items_xml)}
          </track>
        </video>
      </media>
{chr(10).join(markers_xml)}
    </sequence>"""
        )

    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE xmeml>
<xmeml version="4">
  <project>
    <name>MoonshotEditor</name>
    <children>
{chr(10).join(seqs_xml)}
    </children>
  </project>
</xmeml>
"""
    with atomic_write(out_path, "w", encoding="utf-8") as f:
        f.write(xml)
    return out_path
