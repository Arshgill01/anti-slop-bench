"""Serial headless Playwright capture (1440x960 + 390x844) & deterministic DOM slop telemetry.

Reuses system Google Chrome (`channel="chrome"`) when available on macOS to avoid extra browser
downloads on 8 GB / low-disk machines, falling back to bundled Chromium in CI/Linux.
"""

from __future__ import annotations

import asyncio
import re
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

from anti_slop_bench.schema import DomTelemetry

UI_SLOP_BUZZWORDS: tuple[str, ...] = (
    "supercharge",
    "seamless",
    "seamlessly",
    "ai-powered",
    "next-generation",
    "revolutionize",
    "unlock your",
    "elevate your",
    "transform your",
    "all-in-one platform",
    "effortless",
    "trusted by 10,000",
    "get started for free",
)

_EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F600-\U0001F64F]",
    flags=re.UNICODE,
)

_FENCED_BLOCK_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n([\s\S]*?)```")
_HTML_TAG_RE = re.compile(
    r"<(?:!doctype\s+html|html|head|body|main|section|article|header|footer|div|table|form|h1|style)\b",
    re.IGNORECASE,
)
_DOCTYPE_RE = re.compile(r"<!doctype\s+html\b", re.IGNORECASE)
_HTML_OPEN_RE = re.compile(r"<html\b[^>]*>", re.IGNORECASE)
_HTML_CLOSE_RE = re.compile(r"</html\s*>", re.IGNORECASE)

# Strictly serialize headless Chromium launches (max 1 browser process at a time on 8 GB Macs).
_BROWSER_LOCK = threading.Lock()


@dataclass
class DomAuditTelemetry(DomTelemetry):
    """DomTelemetry extended with WCAG contrast, mobile touch-target, and badge-spam counts."""

    wcag_contrast_failure_count: int = 0
    tiny_touch_target_count: int = 0
    repeated_badge_count: int = 0


def extract_html_document(raw: str) -> str | None:
    """Extract a standalone HTML document from fenced markdown or raw model output."""
    if not raw or not raw.strip():
        return None

    html_fenced: list[str] = []
    generic_fenced: list[str] = []
    for match in _FENCED_BLOCK_RE.finditer(raw):
        lang = match.group(1).strip().lower()
        body = match.group(2).strip()
        if not body:
            continue
        if lang in ("html", "htm"):
            if _HTML_TAG_RE.search(body):
                html_fenced.append(body)
        elif lang == "" and (
            _DOCTYPE_RE.search(body) or (_HTML_OPEN_RE.search(body) and _HTML_CLOSE_RE.search(body))
        ):
            generic_fenced.append(body)

    if html_fenced:
        full_docs = [b for b in html_fenced if _DOCTYPE_RE.search(b) or _HTML_OPEN_RE.search(b)]
        chosen = max(full_docs or html_fenced, key=len)
        return chosen

    if generic_fenced:
        return max(generic_fenced, key=len)

    # Strip non-HTML fenced code blocks before scanning raw text so code examples don't false-match.
    without_code_fences = _FENCED_BLOCK_RE.sub("", raw)

    doctype_match = _DOCTYPE_RE.search(without_code_fences)
    if doctype_match:
        tail = without_code_fences[doctype_match.start() :]
        closes = list(_HTML_CLOSE_RE.finditer(tail))
        if closes:
            return tail[: closes[-1].end()].strip()
        if re.search(r"<(?:html|body|main|div)\b", tail, re.IGNORECASE):
            return tail.strip()
        return None

    open_match = _HTML_OPEN_RE.search(without_code_fences)
    if open_match:
        tail = without_code_fences[open_match.start() :]
        closes = list(_HTML_CLOSE_RE.finditer(tail))
        if closes:
            return tail[: closes[-1].end()].strip()

    return None


_DOM_AUDIT_JS = """() => {
  const docEl = document.documentElement;
  const body = document.body;
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const overflowPx = Math.max(0, Math.round(docEl.scrollWidth - vw));
  const scrollHeight = Math.round(docEl.scrollHeight);

  const parseColor = (str) => {
    if (!str || str === 'transparent' || str === 'none') return { r: 0, g: 0, b: 0, a: 0 };
    const m = str.match(/rgba?\\(\\s*([\\d.]+)[,\\s]+([\\d.]+)[,\\s]+([\\d.]+)(?:\\s*[,/]\\s*([\\d.]+%?))?\\s*\\)/i);
    if (!m) return null;
    let a = 1.0;
    if (m[4] !== undefined) {
      a = m[4].endsWith('%') ? parseFloat(m[4]) / 100.0 : parseFloat(m[4]);
    }
    return {
      r: Math.min(255, Math.max(0, parseFloat(m[1]))),
      g: Math.min(255, Math.max(0, parseFloat(m[2]))),
      b: Math.min(255, Math.max(0, parseFloat(m[3]))),
      a: Math.min(1, Math.max(0, isNaN(a) ? 1.0 : a)),
    };
  };

  const compositeOver = (fg, bg) => {
    const a = fg.a + bg.a * (1 - fg.a);
    if (a <= 1e-6) return { r: 255, g: 255, b: 255, a: 1 };
    return {
      r: (fg.r * fg.a + bg.r * bg.a * (1 - fg.a)) / a,
      g: (fg.g * fg.a + bg.g * bg.a * (1 - fg.a)) / a,
      b: (fg.b * fg.a + bg.b * bg.a * (1 - fg.a)) / a,
      a,
    };
  };

  const relLum = (c) => {
    const ch = [c.r, c.g, c.b].map((v) => {
      const s = v / 255.0;
      return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2];
  };

  const contrastRatio = (c1, c2) => {
    const l1 = relLum(c1);
    const l2 = relLum(c2);
    return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
  };

  const resolveBgAndOpacity = (el) => {
    const layers = [];
    let effOpacity = 1.0;
    let cur = el;
    let base = { r: 255, g: 255, b: 255, a: 1 };
    let indeterminate = false;

    while (cur && cur.nodeType === 1) {
      const cs = window.getComputedStyle(cur);
      const op = parseFloat(cs.opacity);
      if (!isNaN(op)) effOpacity *= op;
      if (effOpacity <= 0.01) return { bg: base, effOpacity: 0, indeterminate: false };

      const bgImg = cs.backgroundImage || 'none';
      const bgCol = parseColor(cs.backgroundColor);
      let usedBgImg = false;
      if (bgImg && bgImg !== 'none') {
        if (bgImg.includes('gradient(')) {
          const stop = parseColor(bgImg);
          if (stop && stop.a > 0.05) {
            usedBgImg = true;
            layers.push({ r: stop.r, g: stop.g, b: stop.b, a: stop.a * effOpacity });
            if (stop.a >= 0.999 && effOpacity >= 0.999) {
              base = { r: stop.r, g: stop.g, b: stop.b, a: 1 };
              layers.pop();
              break;
            }
          } else {
            indeterminate = true;
          }
        } else {
          indeterminate = true;
        }
      }
      if (!usedBgImg && bgCol && bgCol.a > 0.001) {
        layers.push({ r: bgCol.r, g: bgCol.g, b: bgCol.b, a: bgCol.a * effOpacity });
        if (bgCol.a >= 0.999 && effOpacity >= 0.999) {
          base = { r: bgCol.r, g: bgCol.g, b: bgCol.b, a: 1 };
          layers.pop();
          break;
        }
      }
      cur = cur.parentElement;
    }

    let resolved = base;
    for (let i = layers.length - 1; i >= 0; i--) {
      resolved = compositeOver(layers[i], resolved);
    }
    return { bg: resolved, effOpacity, indeterminate };
  };

  const all = Array.from(document.querySelectorAll('*'));
  let gradientCount = 0;
  let blurGlassCount = 0;
  let shadowCount = 0;
  let coveredArea = 0;
  const vpArea = Math.max(1, vw * vh);

  let wcagContrastFailures = 0;
  let contrastSamples = 0;
  const MAX_CONTRAST_SAMPLES = 250;

  let badgeLikeCount = 0;
  const badgeTextCounts = new Map();

  for (const el of all) {
    const tag = el.tagName;
    if (['SCRIPT', 'STYLE', 'NOSCRIPT', 'META', 'LINK', 'HEAD', 'TITLE', 'OPTION'].includes(tag)) {
      continue;
    }
    const cs = window.getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity) === 0) continue;

    if ((cs.backgroundImage || '').includes('gradient(')) gradientCount++;
    if ((cs.backdropFilter || '').includes('blur(') || (cs.webkitBackdropFilter || '').includes('blur(')) {
      blurGlassCount++;
    }
    if (cs.boxShadow && cs.boxShadow !== 'none') shadowCount++;

    const r = el.getBoundingClientRect();
    let hasDirectText = false;
    for (const n of el.childNodes) {
      if (n.nodeType === 3 && n.textContent && n.textContent.trim().length > 0) {
        hasDirectText = true;
        break;
      }
    }

    if (el.children.length === 0 || ['INPUT', 'BUTTON', 'SELECT', 'TEXTAREA', 'SVG', 'CANVAS', 'IMG'].includes(tag)) {
      const ix = Math.max(0, Math.min(r.right, vw) - Math.max(r.left, 0));
      const iy = Math.max(0, Math.min(r.bottom, vh) - Math.max(r.top, 0));
      coveredArea += ix * iy;
    } else if (hasDirectText) {
      for (const n of el.childNodes) {
        if (n.nodeType === 3 && n.textContent && n.textContent.trim().length > 0) {
          const range = document.createRange();
          range.selectNodeContents(n);
          const tr = range.getBoundingClientRect();
          const ix = Math.max(0, Math.min(tr.right, vw) - Math.max(tr.left, 0));
          const iy = Math.max(0, Math.min(tr.bottom, vh) - Math.max(tr.top, 0));
          coveredArea += ix * iy;
        }
      }
    }

    // 1) Automated WCAG AA contrast sampling on visible direct-text elements.
    if (contrastSamples < MAX_CONTRAST_SAMPLES && r.width >= 2 && r.height >= 2 && !el.disabled) {
      if (hasDirectText) {
        const fgRaw = parseColor(cs.color);
        const { bg, effOpacity, indeterminate } = resolveBgAndOpacity(el);
        if (fgRaw && effOpacity > 0.01 && !indeterminate) {
          contrastSamples++;
          const fgEff = compositeOver({ ...fgRaw, a: fgRaw.a * effOpacity }, bg);
          const ratio = contrastRatio(fgEff, bg);
          const fontSize = parseFloat(cs.fontSize) || 16;
          const fontWeight = parseInt(cs.fontWeight, 10) || 400;
          const isLarge = fontSize >= 24.0 || (fontSize >= 18.66 && fontWeight >= 700);
          const minRatio = isLarge ? 3.0 : 4.5;
          if (ratio < minRatio) {
            wcagContrastFailures++;
          }
        }
      }
    }

    // 2) Repeated eyebrow & pill/badge spam detection (outside data tables & interactive buttons).
    if (
      ['SPAN', 'DIV', 'P', 'SMALL', 'H6', 'STRONG', 'EM'].includes(tag) &&
      !el.closest('table, pre, code, button, a, select') &&
      el.querySelectorAll('a, button, input, select, textarea, table, ul, ol, div, p, section, article').length === 0
    ) {
      const txt = (el.innerText || '').trim();
      const wordCnt = txt ? txt.split(/\\s+/).length : 0;
      if (txt.length >= 2 && txt.length <= 48 && wordCnt >= 1 && wordCnt <= 6 && r.width > 0 && r.height > 0) {
        const fontSize = parseFloat(cs.fontSize) || 16;
        const fontWeight = parseInt(cs.fontWeight, 10) || 400;
        const letterSpacing = parseFloat(cs.letterSpacing) || 0;
        const borderRadius = parseFloat(cs.borderRadius) || 0;
        const bgCol = parseColor(cs.backgroundColor);
        const borderWidth = parseFloat(cs.borderTopWidth) || 0;
        const borderCol = parseColor(cs.borderTopColor);
        const hasVisibleBg = Boolean((bgCol && bgCol.a > 0.05) || (cs.backgroundImage && cs.backgroundImage !== 'none'));
        const hasVisibleBorder = Boolean(borderWidth >= 1 && borderCol && borderCol.a > 0.05);

        const isEyebrow =
          cs.textTransform === 'uppercase' &&
          fontSize <= 13.5 &&
          (letterSpacing >= 0.5 || fontWeight >= 600);
        const isPillBadge =
          borderRadius >= 10 &&
          r.height >= 14 &&
          r.height <= 36 &&
          r.width <= 260 &&
          (hasVisibleBg || hasVisibleBorder);

        if (isEyebrow || isPillBadge) {
          badgeLikeCount++;
          const key = txt.toLowerCase().replace(/\\s+/g, ' ');
          badgeTextCounts.set(key, (badgeTextCounts.get(key) || 0) + 1);
        }
      }
    }
  }

  let duplicateBadgePenalty = 0;
  for (const cnt of badgeTextCounts.values()) {
    if (cnt >= 3) {
      duplicateBadgePenalty += (cnt - 2);
    }
  }
  const excessBadgePenalty = Math.max(0, badgeLikeCount - 5);
  const repeatedBadgeCount = Math.max(excessBadgePenalty, duplicateBadgePenalty);

  // 3) Mobile tiny touch-target check (<32px tap target on narrow mobile viewports).
  let tinyTouchTargetCount = 0;
  const interactiveEls = Array.from(
    document.querySelectorAll('button, a[href], input:not([type="hidden"]), select, textarea, [role="button"], summary')
  );
  if (vw <= 500) {
    for (const el of interactiveEls) {
      if (el.disabled) continue;
      const cs = window.getComputedStyle(el);
      if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity) === 0) continue;
      let targetEl = el;
      if (el.tagName === 'INPUT' && (el.type === 'checkbox' || el.type === 'radio')) {
        const lbl = el.closest('label');
        if (lbl) targetEl = lbl;
      }
      const tr = targetEl.getBoundingClientRect();
      if (tr.width <= 0 || tr.height <= 0) continue;
      if (tr.width < 31.5 || tr.height < 31.5) {
        tinyTouchTargetCount++;
      }
    }
  }

  const imgs = Array.from(document.querySelectorAll('img'));
  const brokenImages = imgs.filter(img => !img.complete || img.naturalWidth === 0).length;
  const interactive = interactiveEls.length;
  const innerText = (body ? body.innerText : '') || '';

  let bodyText = innerText;
  if (body) {
    const clone = body.cloneNode(true);
    clone.querySelectorAll('script, style, noscript').forEach(n => n.remove());
    bodyText = (clone.textContent || '').replace(/\\s+/g, ' ').trim();
  }

  const words = innerText.trim() ? innerText.trim().split(/\\s+/).length : 0;
  const coverageRatio = Math.min(1.0, coveredArea / vpArea);

  return {
    overflowPx,
    scrollHeight,
    gradientCount,
    blurGlassCount,
    shadowCount,
    brokenImages,
    interactive,
    words,
    innerText,
    bodyText,
    wcagContrastFailures,
    tinyTouchTargetCount,
    repeatedBadgeCount,
    emptyWhitespaceRatio: Number(Math.max(0.0, 1.0 - coverageRatio).toFixed(4)),
  };
}"""


def compute_dom_slop_index(
    *,
    horizontal_overflow_px: int,
    external_request_count: int,
    console_error_count: int,
    broken_image_count: int,
    emoji_count: int,
    buzzword_count: int,
    gradient_rule_count: int,
    blur_glass_count: int,
    box_shadow_count: int,
    empty_whitespace_ratio: float,
    interactive_control_count: int,
    wcag_contrast_failure_count: int = 0,
    tiny_touch_target_count: int = 0,
    repeated_badge_count: int = 0,
) -> float:
    """Compute 0..100 deterministic DOM slop score (higher = worse slop / broken craft)."""
    score = 0.0
    if horizontal_overflow_px > 2:
        score += min(25.0, 10.0 + horizontal_overflow_px * 0.15)
    score += min(20.0, external_request_count * 10.0)
    score += min(20.0, console_error_count * 10.0)
    score += min(15.0, broken_image_count * 15.0)
    score += min(15.0, emoji_count * 3.0)
    score += min(20.0, buzzword_count * 7.0)
    score += min(12.0, max(0, gradient_rule_count - 2) * 3.0)
    score += min(12.0, blur_glass_count * 4.0)
    score += min(10.0, max(0, box_shadow_count - 4) * 1.5)
    score += min(18.0, wcag_contrast_failure_count * 3.0)
    score += min(15.0, tiny_touch_target_count * 3.0)
    score += min(12.0, repeated_badge_count * 2.5)
    if empty_whitespace_ratio > 0.85:
        score += 12.0
    if interactive_control_count == 0:
        score += 8.0
    return round(min(100.0, max(0.0, score)), 2)


def _launch_browser(playwright):
    last_err: Exception | None = None
    for kwargs in ({"channel": "chrome", "headless": True}, {"headless": True}):
        try:
            return playwright.chromium.launch(**kwargs)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError("No Chromium/Chrome executable available for Playwright.") from last_err


def capture_html_audit(
    html_content: str,
    *,
    viewports: dict[str, tuple[int, int]] | None = None,
    screenshot_dir: Path | None = None,
    prefix: str = "capture",
    page_timeout_ms: int = 10_000,
) -> tuple[dict[str, DomAuditTelemetry], str]:
    """Render HTML serially across viewports and return (telemetry_by_viewport, combined_dom_text)."""
    from playwright.sync_api import sync_playwright

    targets = viewports or {"desktop": (1440, 960), "mobile": (390, 844)}
    results: dict[str, DomAuditTelemetry] = {}
    rendered_chunks: list[str] = []

    with _BROWSER_LOCK, tempfile.TemporaryDirectory(prefix="anti_slop_html_") as tmpdir:
        html_path = Path(tmpdir) / "index.html"
        html_path.write_text(html_content, encoding="utf-8")
        file_url = html_path.as_uri()

        with sync_playwright() as p:
            browser = _launch_browser(p)
            try:
                for label, (w, h) in targets.items():
                    context = browser.new_context(viewport={"width": w, "height": h})
                    context.set_default_timeout(page_timeout_ms)
                    page = context.new_page()
                    external_reqs = 0
                    console_errs = 0

                    def _on_route(route):
                        nonlocal external_reqs
                        url = route.request.url
                        if url.startswith(("http://", "https://")):
                            external_reqs += 1
                            route.abort()
                        else:
                            route.continue_()

                    def _inc_err(msg):
                        nonlocal console_errs
                        if msg.type == "error":
                            console_errs += 1

                    def _inc_page_err(_err):
                        nonlocal console_errs
                        console_errs += 1

                    page.route("**/*", _on_route)
                    page.on("console", _inc_err)
                    page.on("pageerror", _inc_page_err)

                    try:
                        page.goto(file_url, wait_until="load", timeout=page_timeout_ms)
                        page.wait_for_timeout(120)
                        stats = page.evaluate(_DOM_AUDIT_JS)
                        shot_path: str | None = None
                        if screenshot_dir is not None:
                            screenshot_dir.mkdir(parents=True, exist_ok=True)
                            out_png = screenshot_dir / f"{prefix}_{label}_{w}x{h}.png"
                            page.screenshot(
                                path=str(out_png),
                                full_page=False,
                                timeout=page_timeout_ms,
                            )
                            shot_path = str(out_png)
                    finally:
                        context.close()

                    inner = str(stats["innerText"])
                    body_text = str(stats.get("bodyText") or inner)
                    rendered_chunks.append(body_text)
                    low = inner.lower()
                    buzz_hits = [b for b in UI_SLOP_BUZZWORDS if b in low]
                    emoji_cnt = len(_EMOJI_RE.findall(inner))
                    wcag_fails = int(stats.get("wcagContrastFailures", 0))
                    tiny_targets = int(stats.get("tinyTouchTargetCount", 0))
                    repeated_badges = int(stats.get("repeatedBadgeCount", 0))

                    slop_idx = compute_dom_slop_index(
                        horizontal_overflow_px=int(stats["overflowPx"]),
                        external_request_count=external_reqs,
                        console_error_count=console_errs,
                        broken_image_count=int(stats["brokenImages"]),
                        emoji_count=emoji_cnt,
                        buzzword_count=len(buzz_hits),
                        gradient_rule_count=int(stats["gradientCount"]),
                        blur_glass_count=int(stats["blurGlassCount"]),
                        box_shadow_count=int(stats["shadowCount"]),
                        empty_whitespace_ratio=float(stats["emptyWhitespaceRatio"]),
                        interactive_control_count=int(stats["interactive"]),
                        wcag_contrast_failure_count=wcag_fails,
                        tiny_touch_target_count=tiny_targets,
                        repeated_badge_count=repeated_badges,
                    )
                    results[label] = DomAuditTelemetry(
                        viewport_width=w,
                        viewport_height=h,
                        horizontal_overflow_px=int(stats["overflowPx"]),
                        scroll_height_px=int(stats["scrollHeight"]),
                        external_request_count=external_reqs,
                        console_error_count=console_errs,
                        broken_image_count=int(stats["brokenImages"]),
                        emoji_count=emoji_cnt,
                        buzzword_hits=buzz_hits,
                        gradient_rule_count=int(stats["gradientCount"]),
                        blur_glass_count=int(stats["blurGlassCount"]),
                        box_shadow_count=int(stats["shadowCount"]),
                        text_word_count=int(stats["words"]),
                        interactive_control_count=int(stats["interactive"]),
                        empty_whitespace_ratio=float(stats["emptyWhitespaceRatio"]),
                        dom_slop_index=slop_idx,
                        screenshot_path=shot_path,
                        wcag_contrast_failure_count=wcag_fails,
                        tiny_touch_target_count=tiny_targets,
                        repeated_badge_count=repeated_badges,
                    )
            finally:
                browser.close()

    return results, "\n".join(rendered_chunks)


def capture_html_telemetry(
    html_content: str,
    *,
    viewports: dict[str, tuple[int, int]] | None = None,
    screenshot_dir: Path | None = None,
    prefix: str = "capture",
    page_timeout_ms: int = 10_000,
) -> dict[str, DomAuditTelemetry]:
    """Render self-contained HTML serially across viewports and return DOM slop telemetry."""
    results, _ = capture_html_audit(
        html_content,
        viewports=viewports,
        screenshot_dir=screenshot_dir,
        prefix=prefix,
        page_timeout_ms=page_timeout_ms,
    )
    return results


async def capture_html_audit_async(
    html_content: str,
    *,
    viewports: dict[str, tuple[int, int]] | None = None,
    screenshot_dir: Path | None = None,
    prefix: str = "capture",
    page_timeout_ms: int = 10_000,
) -> tuple[dict[str, DomAuditTelemetry], str]:
    """Async-safe wrapper running serial Playwright audit off the event loop thread."""
    return await asyncio.to_thread(
        capture_html_audit,
        html_content,
        viewports=viewports,
        screenshot_dir=screenshot_dir,
        prefix=prefix,
        page_timeout_ms=page_timeout_ms,
    )
