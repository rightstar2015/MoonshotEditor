"""Chat-assisted subtitle polishing: uses live chat glossary to repair game/Vtuber proper nouns."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

from moonshot.intelligence.providers import IntelligenceProvider
from moonshot.utils import save_json

TERM_RE = re.compile(r"[\u4e00-\u9fff]{2,6}|[A-Za-z][A-Za-z0-9_]{2,15}")
STOP_CHAT = {"笑死", "哈哈", "哈哈哈", "太神啦", "救命", "可愛", "好可愛", "怎麼", "什麼", "真的", "不是", "可以", "這個", "那個"}


def extract_chat_glossary(
    chat: list[dict[str, Any]],
    start: float,
    end: float,
    offset: float = 0.0,
    top_k: int = 12,
) -> list[str]:
    """Extract high-frequency domain terms / proper nouns viewers typed around [start, end]."""
    counts: Counter[str] = Counter()
    for m in chat:
        t = m["t"] + offset
        if start - 20.0 <= t <= end + 30.0:
            for tok in TERM_RE.findall(m.get("text") or ""):
                if tok not in STOP_CHAT and not tok.isdigit():
                    counts[tok] += 1
    return [term for term, cnt in counts.most_common(top_k) if cnt >= 2]


def polish_subtitles_for_clips(
    clips: list[dict[str, Any]],
    transcript: dict[str, Any],
    chat: list[dict[str, Any]],
    chat_meta: dict[str, Any],
    paths: dict[str, Path],
    provider: IntelligenceProvider,
) -> dict[str, Any]:
    """Polish subtitles inside candidate ranges using live chat terms + optional local LLM."""
    segs = transcript.get("segments") or []
    offset = float(chat_meta.get("chat_offset_sec") or 0.0)
    polished_count = 0

    for clip in clips:
        c_segs = clip.get("segments") or []
        if not c_segs:
            continue
        a, b = float(c_segs[0]["in"]), float(c_segs[-1]["out"])
        glossary = extract_chat_glossary(chat, a, b, offset=offset)
        if not glossary:
            continue
        target_indices = [i for i, s in enumerate(segs) if s["end"] >= a and s["start"] <= b]
        if not target_indices:
            continue

        if provider.active_backend != "heuristic":
            lines = [{"i": idx, "text": segs[idx]["text"]} for idx in target_indices[:50]]
            prompt = f"""以下是直播精華片段的語音轉錄，以及同時段聊天室高頻出現的專有名詞／梗。
請只修正明顯的同音錯字或專有名詞錯字，**不要改寫口語風格**，沒錯的句子不要出現在結果裡。

聊天室詞彙參考：{", ".join(glossary)}
請輸出 JSON：{{"fixes": [{{"i": 12, "text": "修正後句子"}}]}}

逐字稿：
{lines}
"""
            res = provider.generate_json(prompt, system="你是台灣繁體中文影片字幕校對員，只修同音錯字與專有名詞。")
            if res and isinstance(res.get("fixes"), list):
                for fix in res["fixes"]:
                    idx = fix.get("i")
                    new_txt = fix.get("text")
                    if isinstance(idx, int) and 0 <= idx < len(segs) and isinstance(new_txt, str) and new_txt.strip():
                        if new_txt.strip() != segs[idx]["text"]:
                            segs[idx]["polished_text"] = new_txt.strip()
                            polished_count += 1

    transcript["polished_count"] = polished_count
    save_json(transcript, paths["transcript"])
    return transcript
