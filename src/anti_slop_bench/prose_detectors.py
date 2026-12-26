"""Deterministic anti-LLM-ism prose telemetry detectors (zero LLM calls)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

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

HEDGE_FILLER_PHRASES: tuple[str, ...] = (
    "it is worth noting that",
    "it's worth noting that",
    "it is important to note that",
    "it's important to note that",
    "it should be noted that",
    "it goes without saying that",
    "it goes without saying",
    "with that being said",
    "that being said",
    "having said that",
    "at the end of the day",
    "needless to say",
    "as a result of this",
    "as mentioned earlier",
    "as we can see",
    "plays a crucial role",
    "plays a vital role",
    "a wide range of",
    "various aspects of",
    "when it comes to",
    "in conclusion",
    "to summarize",
    "in summary",
    "all in all",
    "in order to",
    "a variety of",
    "serves as a",
    "fundamentally",
    "additionally",
    "interestingly",
    "importantly",
    "essentially",
    "furthermore",
    "ultimately",
    "moreover",
    "notably",
)

# Removable filler clauses that can be deleted verbatim from otherwise factual sentences.
_DELETABLE_FILLER_CLAUSE_RE = re.compile(
    r"(?:"
    r"\bit(?:'s|’s|\s+is)\s+(?:worth|important)\s+noting\s+that\b"
    r"|\bit\s+should\s+be\s+noted\s+that\b"
    r"|\bit\s+goes\s+without\s+saying(?:\s+that)?\b,?"
    r"|\bneedless\s+to\s+say,?"
    r"|\bat\s+the\s+end\s+of\s+the\s+day,?"
    r"|\b(?:with\s+)?that\s+being\s+said,?"
    r"|\bhaving\s+said\s+that,?"
    r"|\bas\s+(?:mentioned\s+earlier|we\s+can\s+see),?"
    r"|\bin\s+today['’]s\s+fast-paced\s+[a-z0-9\s-]{1,30},"
    r")",
    re.IGNORECASE,
)

_THROAT_CLEARING_SENTENCE_RE = re.compile(
    r"^\s*(?:"
    r"(?:sure|certainly|absolutely|of\s+course)[,!.]"
    r"|here(?:'s|’s|\s+is)\s+(?:a|an|the)\s+(?:concise|brief|quick|short|comprehensive|clear|detailed)?\b"
    r"|let['’]s\s+(?:dive|explore|unpack|break\s+down|take\s+a\s+look)\b"
    r"|in\s+today['’]s\s+(?:fast-paced|rapidly\s+evolving|modern|ever-changing)\b"
    r"|in\s+the\s+(?:rapidly\s+evolving|ever-changing|modern)\s+(?:world|landscape|era)\b"
    r")",
    re.IGNORECASE,
)

_GENERIC_WRAPUP_SENTENCE_RE = re.compile(
    r"^\s*(?:"
    r"(?:in\s+conclusion|to\s+summarize|in\s+summary|all\s+in\s+all|overall)\b"
    r"|hope\s+this\s+helps"
    r"|feel\s+free\s+to\s+reach\s+out"
    r"|let\s+me\s+know\s+if\s+you\s+(?:have\s+any\s+questions|need\s+anything)"
    r")",
    re.IGNORECASE,
)

_HEDGE_FILLER_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(p) for p in sorted(HEDGE_FILLER_PHRASES, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_BOLD_LEAD_BULLET_RE = re.compile(
    r"^\s*(?:[-*•]|\d+[.)])\s+\*\*[^*\n]{2,60}\*\*(?:\s*[:—–-]|\s|$)"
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
    r"(?:^|(?<=[.!?]\s))([A-Z][a-z]+(?:\s+[a-z]+)?\.\s+[A-Z][a-z]+(?:\s+[a-z]+)?\.\s+[A-Z][a-z]+(?:\s+[a-z]+)?\.)",
    re.MULTILINE,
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

_FACT_SIGNAL_RE = re.compile(r"(?:\b\d+(?:\.\d+)?\b|`[^`\n]+`|/[A-Za-z0-9_.-]+)")

_MIC_DROP_PATTERNS: tuple[str, ...] = (
    "that's the ",
    "that’s the ",
    "that is the ",
    "changes everything",
    "the rest is noise",
    "full stop",
    "period.",
    "let that sink in",
    "that's the game",
    "that’s the game",
    "welcome to the future",
    "and it shows",
)

_EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F600-\U0001F64F]",
    flags=re.UNICODE,
)


@dataclass
class ExtendedProseTelemetry(ProseTelemetry):
    """ProseTelemetry extended with hedge/filler density, bullet-soup, and mandatory deletions."""

    hedge_filler_hits: list[str] = field(default_factory=list)
    hedge_filler_per_100_words: float = 0.0
    bullet_soup_count: int = 0
    mandatory_deletions: list[str] = field(default_factory=list)


def load_banned_lexicon(contract_path: Path | None = None) -> tuple[str, ...]:
    if contract_path and contract_path.exists():
        data = json.loads(contract_path.read_text(encoding="utf-8"))
        words = data.get("prose_rubric", {}).get("banned_ai_lexicon")
        if isinstance(words, list) and words:
            return tuple(str(w).lower() for w in words)
    return DEFAULT_BANNED_LEXICON


def _strip_fenced_code(text: str) -> str:
    return _FENCED_CODE_RE.sub("\n", text)


def _is_mic_drop_sentence(sentence: str) -> bool:
    cand = sentence.strip()
    if not cand or cand.startswith(("```", "- ")):
        return False
    words = re.findall(r"[A-Za-z0-9'’_-]+", cand)
    return 2 <= len(words) <= 9 and any(p in cand.lower() for p in _MIC_DROP_PATTERNS)


def _has_mic_drop_closer(text: str) -> bool:
    """Detect stereotypical dramatic short closer lines/sentences ('That's the difference.')."""
    stripped = _strip_fenced_code(text).strip()
    if not stripped:
        return False
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", stripped) if s.strip()]
    candidates: list[str] = []
    if len(lines) >= 2:
        candidates.append(lines[-1])
    if len(sentences) >= 2:
        candidates.append(sentences[-1])
    return any(_is_mic_drop_sentence(cand) for cand in candidates)


def detect_bullet_soup(text: str) -> int:
    """Count uniform bold-lead bullets forming excessive bullet soup (runs of >=3 or >=4 total)."""
    prose_only = _strip_fenced_code(text)
    run_total = 0
    current_run = 0
    total_bold_bullets = 0

    for line in prose_only.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if _BOLD_LEAD_BULLET_RE.match(line):
            current_run += 1
            total_bold_bullets += 1
        else:
            if current_run >= 3:
                run_total += current_run
            current_run = 0

    if current_run >= 3:
        run_total += current_run

    if total_bold_bullets >= 4:
        return max(run_total, total_bold_bullets)
    return run_total


def _split_prose_sentences(prose_only: str) -> list[str]:
    sentences: list[str] = []
    for block in re.split(r"\n+", prose_only.strip()):
        block = block.strip()
        if not block:
            continue
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", block) if p.strip()]
        sentences.extend(parts)
    return sentences


def mandatory_deletion_candidates(
    text: str,
    *,
    contract_path: Path | None = None,
) -> list[str]:
    """Deterministically flag sentences/phrases removable with zero loss of factual meaning."""
    prose_only = _strip_fenced_code(text).strip()
    if not prose_only:
        return []

    lexicon = load_banned_lexicon(contract_path)
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(item: str) -> None:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            candidates.append(cleaned)

    # 1. Capture neat 3-beat slogan triads as whole deletion units first.
    triad_spans: list[str] = []
    for m in _TRIAD_SENTENCE_RE.finditer(prose_only):
        triad_text = m.group(1).strip()
        if not _FACT_SIGNAL_RE.search(triad_text):
            triad_spans.append(triad_text)
            _add(triad_text)

    # 2. Inspect sentences for zero-fact throat-clearing, mic-drops, generic wrap-ups, or hype fluff.
    sentences = _split_prose_sentences(prose_only)
    for sent in sentences:
        if any(sent in triad for triad in triad_spans):
            continue

        has_fact = bool(_EVIDENCE_RE.search(sent) or _FACT_SIGNAL_RE.search(sent))
        low = sent.lower()
        has_banned = any(re.search(rf"\b{re.escape(p)}\b", low) for p in lexicon)
        has_antithesis = bool(_ANTITHESIS_RE.search(sent))

        if _is_mic_drop_sentence(sent) and not has_fact:
            _add(sent)
            continue

        if not has_fact and (
            _THROAT_CLEARING_SENTENCE_RE.search(sent)
            or _GENERIC_WRAPUP_SENTENCE_RE.search(sent)
            or has_banned
            or has_antithesis
        ):
            _add(sent)
            continue

        # 3. For sentences that DO contain facts, flag only verbatim removable filler clauses.
        for fm in _DELETABLE_FILLER_CLAUSE_RE.finditer(sent):
            _add(fm.group(0))

    return candidates


def analyze_prose(text: str, *, contract_path: Path | None = None) -> ExtendedProseTelemetry:
    """Compute deterministic anti-LLM-ism telemetry and a 0..100 slop_index."""
    lexicon = load_banned_lexicon(contract_path)
    prose_only = _strip_fenced_code(text)
    words = re.findall(r"[A-Za-z0-9_'/.-]+", text)
    word_count = len(words)
    sentences = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", prose_only.strip()) if s.strip()]
    sentence_count = max(1, len(sentences)) if prose_only.strip() else 0

    low = prose_only.lower()
    banned_hits: list[str] = []
    for phrase in lexicon:
        if re.search(rf"\b{re.escape(phrase)}\b", low):
            banned_hits.append(phrase)

    hedge_hits = [m.group(0).lower() for m in _HEDGE_FILLER_RE.finditer(prose_only)]
    hedge_rate = (len(hedge_hits) / max(word_count, 1)) * 100.0
    bullet_soup_count = detect_bullet_soup(text)
    deletions = mandatory_deletion_candidates(text, contract_path=contract_path)

    antithesis_hits = len(_ANTITHESIS_RE.findall(prose_only))
    triad_hits = len(_TRIAD_SENTENCE_RE.findall(prose_only)) + len(_TRIAD_COMMA_RE.findall(prose_only))
    em_dashes = prose_only.count("—") + prose_only.count("--")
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
    score += min(14.0, hedge_rate * 2.5)
    if bullet_soup_count >= 3:
        score += min(14.0, (bullet_soup_count - 2) * 3.5)
    score += min(10.0, len(deletions) * 2.5)
    # Penalize zero/sparse concrete evidence in technical writing; reward grounded numbers/code.
    if word_count >= 25 and evidence_rate < 2.0:
        score += 12.0
    elif evidence_rate >= 5.0:
        score = max(0.0, score - 6.0)

    return ExtendedProseTelemetry(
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
        hedge_filler_hits=hedge_hits,
        hedge_filler_per_100_words=round(hedge_rate, 2),
        bullet_soup_count=bullet_soup_count,
        mandatory_deletions=deletions,
    )
