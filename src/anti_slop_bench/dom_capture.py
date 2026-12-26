"""Serial headless Playwright capture (1440x960 + 390x844) & deterministic DOM slop telemetry.

Reuses system Google Chrome (`channel="chrome"`) when available on macOS to avoid extra browser
downloads on 8 GB / low-disk machines, falling back to bundled Chromium in CI/Linux.
"""

from __future__ import annotations

from pathlib import Path
import re
import tempfile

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

_DOM_AUDIT_JS = """() => {
  const docEl = document.documentElement;
  const body = document.body;
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const overflowPx = Math.max(0, Math.round(docEl.scrollWidth - vw));
  const scrollHeight = Math.round(docEl.scrollHeight);

  const all = Array.from(document.querySelectorAll('*'));
  let gradientCount = 0;
  let blurGlassCount = 0;
  let shadowCount = 0;
  let coveredArea = 0;
  const vpArea = Math.max(1, vw * vh);

  for (const el of all) {
    const cs = window.getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity) === 0) continue;
    if ((cs.backgroundImage || '').includes('gradient(')) gradientCount++;
    if ((cs.backdropFilter || '').includes('blur(') || (cs.webkitBackdropFilter || '').includes('blur(')) {
      blurGlassCount++;
    }
    if (cs.boxShadow && cs.boxShadow !== 'none') shadowCount++;

    // Approximate visible leaf content footprint inside first viewport fold.
    if (el.children.length === 0 || ['INPUT', 'BUTTON', 'SELECT', 'TEXTAREA', 'SVG', 'CANVAS', 'IMG'].includes(el.tagName)) {
      const r = el.getBoundingClientRect();
      const ix = Math.max(0, Math.min(r.right, vw) - Math.max(r.left, 0));
      const iy = Math.max(0, Math.min(r.bottom, vh) - Math.max(r.top, 0));
      coveredArea += ix * iy;
    }
  }

  const imgs = Array.from(document.querySelectorAll('img'));
  const brokenImages = imgs.filter(img => !img.complete || img.naturalWidth === 0).length;
  const interactive = document.querySelectorAll('button, a[href], input, select, textarea, [role="button"]').length;
  const innerText = (body ? body.innerText : '') || '';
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
    if empty_whitespace_ratio > 0.85:
        score += 12.0
    if interactive_control_count == 0:
        score += 8.0
    return round(min(100.0, max(0.0, score)), 2)


def _launch_browser(playwright):
    for kwargs in ({"channel": "chrome", "headless": True}, {"headless": True}):
        try:
            return playwright.chromium.launch(**kwargs)
        except Exception:
            continue
    raise RuntimeError("No Chromium/Chrome executable available for Playwright.")


def capture_html_telemetry(
    html_content: str,
    *,
    viewports: dict[str, tuple[int, int]] | None = None,
    screenshot_dir: Path | None = None,
    prefix: str = "capture",
) -> dict[str, DomTelemetry]:
    """Render self-contained HTML serially across viewports and return DOM slop telemetry."""
    from playwright.sync_api import sync_playwright

    targets = viewports or {"desktop": (1440, 960), "mobile": (390, 844)}
    results: dict[str, DomTelemetry] = {}

    with tempfile.TemporaryDirectory(prefix="anti_slop_html_") as tmpdir:
        html_path = Path(tmpdir) / "index.html"
        html_path.write_text(html_content, encoding="utf-8")
        file_url = html_path.as_uri()

        with sync_playwright() as p:
            browser = _launch_browser(p)
            try:
                for label, (w, h) in targets.items():
                    context = browser.new_context(viewport={"width": w, "height": h})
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

                    page.route("**/*", _on_route)
                    page.on("console", lambda msg: _inc_err(msg))
                    page.on("pageerror", lambda _err: _inc_page_err())

                    def _inc_err(msg):
                        nonlocal console_errs
                        if msg.type == "error":
                            console_errs += 1

                    def _inc_page_err():
                        nonlocal console_errs
                        console_errs += 1

                    try:
                        page.goto(file_url, wait_until="load", timeout=10_000)
                        page.wait_for_timeout(120)
                        stats = page.evaluate(_DOM_AUDIT_JS)
                        shot_path: str | None = None
                        if screenshot_dir is not None:
                            screenshot_dir.mkdir(parents=True, exist_ok=True)
                            out_png = screenshot_dir / f"{prefix}_{label}_{w}x{h}.png"
                            page.screenshot(path=str(out_png), full_page=False)
                            shot_path = str(out_png)
                    finally:
                        context.close()

                    inner = str(stats["innerText"])
                    low = inner.lower()
                    buzz_hits = [b for b in UI_SLOP_BUZZWORDS if b in low]
                    emoji_cnt = len(_EMOJI_RE.findall(inner))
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
                    )
                    results[label] = DomTelemetry(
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
                    )
            finally:
                browser.close()

    return results
