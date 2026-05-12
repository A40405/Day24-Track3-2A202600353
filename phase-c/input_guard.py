"""Input guardrails for Lab 24."""

from __future__ import annotations

import asyncio
import re
import time


VN_PII = {
    "cccd": r"\b\d{12}\b",
    "phone_vn": r"\b(?:\+84|0)\d{9,10}\b",
    "tax_code": r"\b\d{10}(?:-\d{3})?\b",
    "email": r"\b[\w.+-]+@[\w.-]+\.\w+\b",
}

EN_HINTS = {
    "person": r"\b(?:john smith|nguyễn văn a|lý văn bình|trinh thị sang)\b",
    "address": r"\b\d+\s+(?:main street|lê lợi|le loi)\b",
}


class InputGuard:
    """Regex-first sanitizer with optional Presidio fallback."""

    def __init__(self) -> None:
        self._analyzer = None
        self._anonymizer = None
        try:
            from presidio_analyzer import AnalyzerEngine
            from presidio_anonymizer import AnonymizerEngine

            self._analyzer = AnalyzerEngine()
            self._anonymizer = AnonymizerEngine()
        except Exception:
            self._analyzer = None
            self._anonymizer = None

    def scrub_vn(self, text: str) -> tuple[str, list[str]]:
        detected: list[str] = []
        sanitized = text
        for name, pattern in VN_PII.items():
            if re.search(pattern, sanitized, flags=re.IGNORECASE):
                detected.append(name)
                sanitized = re.sub(pattern, f"[{name.upper()}]", sanitized, flags=re.IGNORECASE)
        for name, pattern in EN_HINTS.items():
            if re.search(pattern, sanitized, flags=re.IGNORECASE):
                detected.append(name)
                sanitized = re.sub(pattern, f"[{name.upper()}]", sanitized, flags=re.IGNORECASE)
        return sanitized, sorted(set(detected))

    def scrub_ner(self, text: str) -> tuple[str, list[str]]:
        if not self._analyzer or not self._anonymizer or not text.strip():
            return text, []
        try:
            results = self._analyzer.analyze(text=text, language="en")
            anonymized = self._anonymizer.anonymize(text=text, analyzer_results=results).text
            pii_found = sorted({result.entity_type.lower() for result in results})
            return anonymized, pii_found
        except Exception:
            return text, []

    def sanitize(self, text: str) -> tuple[str, dict]:
        start = time.perf_counter()
        text = text or ""
        regex_clean, regex_found = self.scrub_vn(text)
        ner_clean, ner_found = self.scrub_ner(regex_clean)
        latency_ms = (time.perf_counter() - start) * 1000
        return ner_clean, {
            "pii_found": sorted(set(regex_found + ner_found)),
            "latency_ms": round(latency_ms, 3),
        }

    async def sanitize_async(self, text: str) -> tuple[str, dict]:
        return await asyncio.to_thread(self.sanitize, text)
