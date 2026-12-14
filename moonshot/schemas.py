"""Typed data schemas for MoonshotEditor Single-Gate pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class WordToken:
    start: float
    end: float
    word: str
    prob: float = 1.0
    speaker: str | None = None


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    words: list[WordToken] = field(default_factory=list)
    emotions: list[str] = field(default_factory=list)   # e.g. HAPPY, ANGRY, SURPRISED
    events: list[str] = field(default_factory=list)     # e.g. LAUGHTER, APPLAUSE, BGM
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    low_confidence: bool = False
    low_confidence_reason: str = ""
    speaker: str | None = None
    polished_text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LayoutBox:
    x: int
    y: int
    w: int
    h: int
    confidence: float = 1.0
    source: str = "auto"

    def to_list(self) -> list[int]:
        return [int(self.x), int(self.y), int(self.w), int(self.h)]


@dataclass
class TopicCard:
    id: str
    start: float
    end: float
    title: str
    summary: str
    punchline_score: float       # 0-10
    comedy_density: float        # 0-10
    chat_intensity: float        # 0-10
    emotion_tags: list[str] = field(default_factory=list)
    key_quotes: list[str] = field(default_factory=list)
    suggested_format: str = "horizontal"  # vertical | horizontal | both
    recurring_motif: str = ""             # for callback / compilation linking

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ClipSegment:
    start: float
    end: float
    crop: str | list[int] = "game"

    def to_dict(self) -> dict[str, Any]:
        return {"in": round(self.start, 3), "out": round(self.end, 3), "crop": self.crop}


@dataclass
class ClipNote:
    at: float
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {"at": round(self.at, 3), "text": self.text}


@dataclass
class ReviewException:
    kind: str         # low_conf_subtitle | uncertain_speaker | layout_warning | trim_warning
    severity: str     # warn | error
    at: float
    message: str
    clip_id: str | None = None
    suggestion: str = ""
    resolved: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CandidateClip:
    id: str
    format: str                  # vertical | horizontal
    title: str
    header_title: str = ""
    summary: str = ""
    confidence: str = "中"       # 高 | 中 | 低
    score: float = 0.0
    selected: bool = True
    segments: list[ClipSegment] = field(default_factory=list)
    notes: list[ClipNote] = field(default_factory=list)
    proxy_video: str | None = None
    av_verified: bool = False
    av_verdict: str = ""
    exceptions: list[ReviewException] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "format": self.format,
            "title": self.title,
            "header_title": self.header_title,
            "summary": self.summary,
            "confidence": self.confidence,
            "score": round(self.score, 2),
            "selected": self.selected,
            "segments": [s.to_dict() for s in self.segments],
            "notes": [n.to_dict() for n in self.notes],
            "proxy_video": self.proxy_video,
            "av_verified": self.av_verified,
            "av_verdict": self.av_verdict,
            "exceptions": [e.to_dict() for e in self.exceptions],
        }
