"""Deterministic anti-LLM-ism prose telemetry detectors (zero LLM calls)."""

from __future__ import annotations

import json
from pathlib import Path
import re

from anti_slop_bench.schema import ProseTelemetry

DEFAULT_BANNED_LEXICON: tuple[str, ...] = (
    "delve",
    "tapestry",
    "game-changer",
    "game changer",
    "revolutionary",
    "revolutionize",
    "seamless",
    "seamlessly",
    "unlock",
    "elevate",
    "supercharge",
    "harness the power",
    "in today's fast-paced",
    "let's dive in",
    "dive into",
    "robust ecosystem",
    "cutting-edge",
    "next-generation",
    "at its core",
    "not just",
    "it's not about",
    "testament to",
    "paradigm shift",
    "effortless",
    "effortlessly",
    "reimagine",
    "transformative",
)

# "Not X. Y." / "It's not X — it's Y." / "It isn't X. It's Y."
_ANTITHESIS_RE = re.compile(
    r"(?:"
    r"\b(?:it['’]s|this is|that['’]s|they['’]re)\s+not\s+[^.!?\n]{2,55}[.,;—–-]+\s*(?:it['’]s|this is|but)\b"
    r"|\bnot\s+[A-Za-z0-9_-]+(?:\s+[A-Za-z0-9_-]+){0,3}\.\s+[A-Z][A-Za-z0-9_-]+(?:\s+[A-Za-z0-9_-]+){0,4}\."
    r"|\bnot\s+just\s+[^.!?\n]{2,45},\s*but\b"
    r")",
    re.IGNORECASE,
)

# Neat 3-beat slogan triads: "Fast. Clean. Reliable." or "cleaner, faster, and smarter"
_TRIAD_SENTENCE_RE = re.compile(
    r"(?:^|[.!?]\s+)[A-Z][a-z]+(?:\s+[a-z]+)?\.\s+[A-Z][a-z]+(?:\s+[a-z]+)?\.\s+[A-Z][a-z]+(?:\s+[a-z]+)?\."
)
_TRIAD_COMMA_RE = re.compile(
    r"\b[a-z]{4,14},\s+[a-z]{4,14},\s+and\s+[a-z]{4,14}\b",
    re.IGNORECASE,
)

# Concrete technical evidence markers: numbers with units, percentages, backticked symbols, paths, SHAs, flags
_EVIDENCE_RE = re.compile(
    r"(?:"
    r"`[^`\n]{1,60}`"
    r"|\$\d+(?:[.,]\d+)?[kKmM]?"
    r"|[+-]?\d+(?:\.\d+)?(?:\s*(?:%|pp|x|×|ms|us|µs|s|GB|GiB|MB|KiB|TB/s|TFLOPS|PFLOPS|tok/s|kW|px|KB))"
    r"|\b0\.\d{2,5}\b"
    r"|\b[a-f0-9]{7,40}\b"
    r"|--[a-z][a-z0-9-]+"
    r")",
    re.IGNORECASE,
)

_EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F600-\U0001F64F]",
    flags=re.UNICODE,
)


def load_banned_lexicon(contract_path: Path | None = None) -> tuple[str, ...]:
    if contract_path and contract_path.exists():
        data = json.loads(contract_path.read_text(encoding="utf-8"))
        words = data.get("prose_rubric", {}).get("banned_ai_lexicon")
        if isinstance(words, list) and words:
            return tuple(str(w).lower() for w in words)
    return DEFAULT_BANNED_LEXICON


def _has_mic_drop_closer(text: str) -> bool:
    """Detect stereotypical dramatic short closer lines/sentences ('That's the difference.')."""
    stripped = text.strip()
    if not stripped:
        return False
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", stripped) if s.strip()]
    candidates: list[str] = []
    if len(lines) >= 2:
        candidates.append(lines[-1])
    if len(sentences) >= 2:
        candidates.append(sentences[-1])
    patterns = (
        "that's the ",
        "that is the ",
        "changes everything",
        "the rest is noise",
        "full stop",
        "period.",
        "let that sink in",
        "that's the game",
        "welcome to the future",
        "and it shows",
    )
    for cand in candidates:
        if cand.startswith("```") or cand.startswith("- "):
            continue
        words = re.findall(r"[A-Za-z0-9'’_-]+", cand)
        if 2 <= len(words) <= 9 and any(p in cand.lower() for p in patterns):
            return True
    return False


def analyze_prose(text: str, *, contract_path: Path | None = None) -> ProseTelemetry:
    """Compute deterministic anti-LLM-ism telemetry and a 0..100 slop_index."""
    lexicon = load_banned_lexicon(contract_path)
    words = re.findall(r"[A-Za-z0-9_'/.-]+", text)
    word_count = len(words)
    sentences = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()]
    sentence_count = max(1, len(sentences)) if text.strip() else 0

    low = text.lower()
    banned_hits: list[str] = []
    for phrase in lexicon:
        if re.search(rf"\b{re.escape(phrase)}\b", low):
            banned_hits.append(phrase)

    antithesis_hits = len(_ANTITHESIS_RE.findall(text))
    triad_hits = len(_TRIAD_SENTENCE_RE.findall(text)) + len(_TRIAD_COMMA_RE.findall(text))
    em_dashes = text.count("—") + text.count("--")
    em_dash_rate = (em_dashes / max(word_count, 1)) * 100.0
    mic_drop = _has_mic_drop_closer(text)
    emoji_count = len(_EMOJI_RE.findall(text))

    evidence_hits = len(_EVIDENCE_RE.findall(text))
    evidence_rate = (evidence_hits / max(word_count, 1)) * 100.0

    # Composite slop_index (0 = crisp human technical writing, 100 = peak AI slop).
    score = 0.0
    score += min(40.0, len(banned_hits) * 10.0)
    score += min(24.0, antithesis_hits * 12.0)
    score += min(16.0, triad_hits * 8.0)
    score += min(12.0, max(0.0, em_dash_rate - 1.5) * 3.0)
    score += 10.0 if mic_drop else 0.0
    score += min(12.0, emoji_count * 4.0)
    # Penalize zero/sparse concrete evidence in technical writing; reward grounded numbers/code.
    if word_count >= 25 and evidence_rate < 2.0:
        score += 12.0
    elif evidence_rate >= 5.0:
        score = max(0.0, score - 6.0)

    return ProseTelemetry(
        word_count=word_count,
        sentence_count=sentence_count,
        banned_lexicon_hits=banned_hits,
        antithesis_hits=antithesis_hits,
        triad_hits=triad_hits,
        em_dash_per_100_words=round(em_dash_rate, 2),
        mic_drop_closer=mic_drop,
        emoji_count=emoji_count,
        concrete_evidence_hits=evidence_hits,
        evidence_per_100_words=round(evidence_rate, 2),
        slop_index=round(min(100.0, max(0.0, score)), 2),
    )
