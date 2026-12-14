"""Unified local-first LLM/VLM provider with token budget guardrails (zero Antigravity quota burn)."""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


class TokenBudgetExceeded(RuntimeError):
    pass


class IntelligenceProvider:
    """Auto-detects Ollama (local RTX 3060) or Gemini API, with graceful heuristic fallback."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg.get("intelligence", {})
        self.mode = self.cfg.get("provider", "auto")
        self.ollama_url = self.cfg.get("ollama_base_url", "http://127.0.0.1:11434").rstrip("/")
        self.ollama_text = self.cfg.get("ollama_text_model", "qwen2.5:7b")
        self.ollama_vision = self.cfg.get("ollama_vision_model", "qwen2.5vl:7b")
        self.gemini_model = self.cfg.get("gemini_model", "gemini-2.5-flash")
        self.max_budget = int(self.cfg.get("max_token_budget", 120000))
        self.used_tokens = 0
        self.active_backend = self._detect_backend()

    def _check_ollama(self) -> list[str]:
        try:
            req = urllib.request.Request(f"{self.ollama_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return [m.get("name", "") for m in data.get("models", [])]
        except Exception:
            return []

    def _detect_backend(self) -> str:
        if self.mode == "heuristic":
            return "heuristic"
        if self.mode in ("local", "ollama"):
            return "ollama" if self._check_ollama() else "heuristic"
        if self.mode == "gemini":
            return "gemini" if os.environ.get("GEMINI_API_KEY") else "heuristic"
        # auto: prefer local Ollama first (zero cost), never spend cloud API unless explicitly enabled
        if self._check_ollama():
            return "ollama"
        return "heuristic"

    def _check_budget(self, approx_tokens: int) -> None:
        if self.used_tokens + approx_tokens > self.max_budget:
            raise TokenBudgetExceeded(
                f"已達單次任務 Token 上限 ({self.used_tokens}/{self.max_budget})，自動停止以保護額度。"
            )
        self.used_tokens += approx_tokens

    def generate_json(
        self,
        prompt: str,
        system: str = "",
        images: list[Path] | None = None,
    ) -> dict[str, Any] | None:
        """Return parsed JSON dict from active LLM/VLM, or None when running in heuristic mode."""
        if self.active_backend == "heuristic":
            return None
        approx = max(100, (len(prompt) + len(system)) // 3 + (len(images or []) * 400))
        self._check_budget(approx)

        if self.active_backend == "ollama":
            return self._call_ollama(prompt, system=system, images=images)
        if self.active_backend == "gemini":
            return self._call_gemini(prompt, system=system, images=images)
        return None

    def _call_ollama(
        self,
        prompt: str,
        system: str = "",
        images: list[Path] | None = None,
    ) -> dict[str, Any] | None:
        model = self.ollama_vision if images else self.ollama_text
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        user_msg: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            user_msg["images"] = [
                base64.b64encode(Path(p).read_bytes()).decode("ascii")
                for p in images if Path(p).exists()
            ]
        messages.append(user_msg)
        payload = json.dumps({
            "model": model,
            "messages": messages,
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.2},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.ollama_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                content = (data.get("message") or {}).get("content", "")
                return json.loads(content)
        except Exception:
            return None

    def _call_gemini(
        self,
        prompt: str,
        system: str = "",
        images: list[Path] | None = None,
    ) -> dict[str, Any] | None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            return None
        parts: list[dict[str, Any]] = []
        if system:
            parts.append({"text": system + "\n\n"})
        parts.append({"text": prompt})
        for p in images or []:
            if Path(p).exists():
                parts.append({
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64.b64encode(Path(p).read_bytes()).decode("ascii"),
                    }
                })
        payload = json.dumps({
            "contents": [{"parts": parts}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
        }).encode("utf-8")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.gemini_model}:generateContent?key={api_key}"
        )
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=120.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                txt = data["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(txt)
        except Exception:
            return None
