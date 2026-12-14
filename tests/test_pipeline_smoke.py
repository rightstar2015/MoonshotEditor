"""Smoke test for MoonshotEditor V2 core modules (synthetic + zero-network)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from moonshot.config import load_config, work_paths
from moonshot.intelligence.map_topics import run_map_topics
from moonshot.intelligence.providers import IntelligenceProvider
from moonshot.intelligence.reduce_rank import run_reduce_rank
from moonshot.render.otio_export import export_otio, export_premiere_xml_fallback
from moonshot.render.srt_writer import export_clip_srts


def test_smoke() -> None:
    cfg = load_config()
    cfg["intelligence"]["provider"] = "heuristic"
    with tempfile.TemporaryDirectory(prefix="moonshot_test_") as td:
        paths = work_paths(td)
        transcript = {
            "duration": 180.0,
            "segments": [
                {"start": 10.0, "end": 16.0, "text": "大家好歡迎來到今天的直播", "events": [], "emotions": [], "low_confidence": False},
                {"start": 45.0, "end": 52.0, "text": "哈哈哈這什麼鬼太誇張了吧笑死", "events": ["LAUGHTER", "LOUD_REACTION"], "emotions": ["HAPPY"], "low_confidence": False, "speaker": "小明"},
                {"start": 53.0, "end": 62.0, "text": "我真的要破防了救命喔", "events": ["LOUD_REACTION"], "emotions": ["SURPRISED"], "low_confidence": True, "low_confidence_reason": "低信心", "speaker": "阿花"},
                {"start": 120.0, "end": 135.0, "text": "好的那這一段就差不多到這裡", "events": [], "emotions": [], "low_confidence": False, "speaker": "小明"},
            ],
        }
        chat = [
            {"t": 50.0, "author": "v1", "text": "草 笑死", "type": "text"},
            {"t": 52.0, "author": "v2", "text": "88888 破防啦", "type": "text"},
            {"t": 54.0, "author": "v3", "text": "太神啦 www", "type": "superchat", "amount": "NT$150"},
        ]
        chat_meta = {"chat_offset_sec": 0.0}
        prov = IntelligenceProvider(cfg)
        tmap = run_map_topics(transcript, chat, chat_meta, paths, cfg, prov)
        assert tmap["topic_count"] >= 1, "Expected at least 1 topic"
        assert (paths["dir"] / "topic_map_compact.md").exists()

        cands = run_reduce_rank(tmap, paths, cfg)
        assert cands["count"] >= 1, "Expected at least 1 candidate clip"

        srt_res = export_clip_srts(cands["clips"][0], transcript["segments"], paths["clips"], cfg)
        assert Path(srt_res["main_srt"]).exists()

        fake_video = Path(td) / "demo.mp4"
        fake_video.write_bytes(b"")
        otio_p = export_otio(fake_video, cands["clips"], {"clips": {}}, {"fps": 60, "width": 1920, "height": 1080}, paths["otio"])
        xml_p = export_premiere_xml_fallback(fake_video, cands["clips"], {"fps": 60, "width": 1920, "height": 1080}, paths["premiere_xml"])
        assert json.loads(otio_p.read_text(encoding="utf-8"))["OTIO_SCHEMA"] == "Timeline.1"
        assert "<xmeml version=\"4\">" in xml_p.read_text(encoding="utf-8")
    print("ALL MOONSHOT SMOKE TESTS PASSED")


if __name__ == "__main__":
    test_smoke()
