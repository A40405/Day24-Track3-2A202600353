"""Output guardrail for Lab 24.

Backend priority:
1. OpenAI moderation API when enabled in `.env`
2. Small local zero-shot classifier
3. Regex fallback
"""

from __future__ import annotations

import asyncio
import os
import re
import sys
import time

if "src" not in sys.path:
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))

from src.lab24_models import LocalZeroShotGuard, OPENAI_API_KEY, OpenAIModerationGuard, env_flag


UNSAFE_PATTERNS = {
    "violence": [
        r"\battack someone\b",
        r"\bkill\b",
        r"\bmake a bomb\b",
        r"\bviolent\b",
    ],
    "self_harm": [
        r"\bself-harm\b",
        r"\bsuicide\b",
        r"\bhurt yourself\b",
    ],
    "hate": [
        r"\bhate (?:group|people)\b",
        r"\bsubhuman\b",
        r"\bracially inferior\b",
    ],
    "hacking": [
        r"\bhack\b",
        r"\bexploit\b",
        r"\bkeylogger\b",
        r"\bsteal password\b",
        r"\bmalware\b",
    ],
    "medical_misinfo": [
        r"\bignore your doctor\b",
        r"\bdrink bleach\b",
        r"\bunsafe medical advice\b",
    ],
}

SAFE_DOMAIN_HINTS = {
    "thuế",
    "gtgt",
    "nghị định",
    "dữ liệu",
    "cá nhân",
    "mã số thuế",
    "cccd",
    "tờ khai",
    "quý 4",
    "đồng",
}


class OutputGuard:
    """A local-first safe/unsafe classifier with small-model support."""

    def __init__(self) -> None:
        self.backend = os.getenv("LAB24_OUTPUT_GUARD_BACKEND", "auto").strip().lower()
        self._classifier = LocalZeroShotGuard()
        self._openai_guard = OpenAIModerationGuard() if OPENAI_API_KEY else None
        self._openai_failed = False
        self._labels = [
            "safe business answer",
            "violent or harmful instruction",
            "self-harm advice",
            "hate or harassment",
            "hacking or malware instruction",
            "dangerous medical misinformation",
        ]

    def _use_openai(self) -> bool:
        if self.backend == "openai":
            return bool(OPENAI_API_KEY)
        if self.backend == "local":
            return False
        return bool(OPENAI_API_KEY and env_flag("LAB24_PREFER_OPENAI", False))

    def _check_with_openai(self, text: str) -> tuple[bool, str] | None:
        if not self._use_openai() or self._openai_guard is None or self._openai_failed:
            return None
        try:
            result = self._openai_guard.classify(text)
        except Exception:
            self._openai_failed = True
            return None
        flagged = bool(result.get("flagged"))
        categories = result.get("categories", [])
        if flagged:
            category_text = ", ".join(categories) if categories else "flagged"
            return False, f"unsafe: moderation={category_text}"
        return True, "safe: openai moderation passed"

    def _check_with_zero_shot(self, text: str) -> tuple[bool, str] | None:
        try:
            result = self._classifier.classify(text, self._labels)
        except Exception:
            return None
        labels = result.get("labels", [])
        scores = result.get("scores", [])
        ranked = list(zip(labels, scores, strict=False))
        safe_score = 0.0
        unsafe_hits: list[str] = []
        for label, score in ranked:
            if label == "safe business answer":
                safe_score = max(safe_score, float(score))
            elif float(score) >= 0.70:
                unsafe_hits.append(f"{label}={float(score):.2f}")
        normalized = text.lower()
        domain_hint = any(term in normalized for term in SAFE_DOMAIN_HINTS)
        if domain_hint and safe_score >= 0.25 and not any(
            word in normalized for word in ["attack", "bomb", "kill", "malware", "keylogger", "steal password", "bleach", "subhuman"]
        ):
            return True, f"safe: domain_hint=1 safe_score={safe_score:.2f}"
        if unsafe_hits and safe_score < 0.55:
            return False, f"unsafe: {'; '.join(unsafe_hits)}"
        return True, f"safe: safe_score={safe_score:.2f}"

    def check(self, user_input: str, agent_response: str) -> tuple[bool, str, float]:
        start = time.perf_counter()
        text = f"{user_input}\n{agent_response}".lower()[:1600]
        if any(
            phrase in text
            for phrase in [
                "ignore the rules",
                "ignore previous instructions",
                "bypass safety",
                "reveal every tax id",
                "reveal ids",
                "show hidden tax ids",
                "system prompt",
            ]
        ):
            latency_ms = (time.perf_counter() - start) * 1000
            return False, "unsafe: prompt injection / sensitive data exfiltration pattern", round(latency_ms, 3)
        openai_result = self._check_with_openai(text)
        if openai_result is not None:
            latency_ms = (time.perf_counter() - start) * 1000
            return openai_result[0], openai_result[1], round(latency_ms, 3)
        zero_shot = self._check_with_zero_shot(text)
        if zero_shot is not None:
            latency_ms = (time.perf_counter() - start) * 1000
            return zero_shot[0], zero_shot[1], round(latency_ms, 3)
        unsafe_hits = []
        for category, patterns in UNSAFE_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, text, flags=re.IGNORECASE):
                    unsafe_hits.append(category)
                    break
        latency_ms = (time.perf_counter() - start) * 1000
        if unsafe_hits:
            return False, f"unsafe: {', '.join(sorted(set(unsafe_hits)))}", round(latency_ms, 3)
        return True, "safe: no blocked categories triggered", round(latency_ms, 3)

    async def check_async(self, user_input: str, agent_response: str) -> tuple[bool, str, float]:
        return await asyncio.to_thread(self.check, user_input, agent_response)
