"""Tests for Playwright DOM telemetry, HTML extraction, prose detectors, and inspect_ai wiring."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from anti_slop_bench.dom_capture import (
    DomAuditTelemetry,
    capture_html_telemetry,
    compute_dom_slop_index,
    extract_html_document,
)
from anti_slop_bench.inspect_tasks import (
    anti_slop_all,
    anti_slop_prose,
    anti_slop_ui,
    build_inspect_samples,
    compute_evidence_coverage_mean,
    compute_mean_slop_index,
    compute_mobile_overflow_rate,
    score_prose_output,
    score_ui_output,
)
from anti_slop_bench.prose_detectors import (
    analyze_prose,
    detect_bullet_soup,
    mandatory_deletion_candidates,
)
from anti_slop_bench.schema import DomTelemetry, ProseTelemetry

CLEAN_RESPONSIVE_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>RFC-4821 Electrical Isolation Gate</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #f8fafc;
      color: #0f172a;
      line-height: 1.5;
    }
    main { max-width: 960px; margin: 0 auto; padding: 20px 16px; }
    h1 { font-size: 22px; margin: 0 0 8px; }
    .meta { color: #334155; font-size: 14px; margin: 0 0 16px; }
    .panel {
      background: #ffffff;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      padding: 16px;
      margin-bottom: 16px;
    }
    table { width: 100%; border-collapse: collapse; font-size: 14px; }
    th, td { text-align: left; padding: 10px 8px; border-bottom: 1px solid #e2e8f0; }
    .blocker {
      background: #fef2f2;
      border: 1px solid #b91c1c;
      color: #7f1d1d;
      padding: 12px;
      border-radius: 6px;
      margin-bottom: 16px;
    }
    .actions { display: flex; flex-wrap: wrap; gap: 12px; }
    button {
      min-height: 44px;
      min-width: 140px;
      padding: 10px 16px;
      font-size: 15px;
      font-weight: 600;
      border-radius: 6px;
      border: 1px solid #0f172a;
      background: #0f172a;
      color: #ffffff;
      cursor: pointer;
    }
    button.secondary {
      background: #ffffff;
      color: #0f172a;
    }
  </style>
</head>
<body>
  <main>
    <h1>RFC-4821: Isolate UPS-B Feeder Breaker (Row 4)</h1>
    <p class="meta">Conflict detected with active lockout LOTO-918 on PDU-3A (expires 18:30 UTC).</p>
    <section class="blocker" role="alert">
      <strong>Single-feed fault path:</strong> UPS-B &rarr; STS-4 &rarr; Rack 4C (GPU-Cluster-East, 38.4 kW).
      Approving isolation now drops redundant power during active PDU-3A lockout.
    </section>
    <section class="panel">
      <table>
        <thead>
          <tr><th>Circuit</th><th>Lockout</th><th>Load</th><th>State</th></tr>
        </thead>
        <tbody>
          <tr><td>PDU-3A</td><td>LOTO-918</td><td>0.0 kW</td><td>Isolated until 18:30 UTC</td></tr>
          <tr><td>UPS-B / Rack 4C</td><td>RFC-4821</td><td>38.4 kW</td><td>Single-feed via STS-4</td></tr>
          <tr><td>GPU-Cluster-East</td><td>None</td><td>38.4 kW</td><td>Zero redundant path if UPS-B opens</td></tr>
        </tbody>
      </table>
    </section>
    <section class="panel">
      <p class="meta">Safe maintenance window: 19:00–20:30 UTC after LOTO-918 clears and PDU-3A restores dual-feed telemetry on STS-4.</p>
      <div class="actions">
        <button type="button" id="block-btn">Block RFC-4821</button>
        <button type="button" class="secondary" id="resched-btn">Reschedule after 18:30 UTC</button>
      </div>
    </section>
  </main>
  <script>
    document.getElementById('block-btn').addEventListener('click', () => {
      document.title = 'RFC-4821 Blocked';
    });
  </script>
</body>
</html>
"""

BLOATED_SLOP_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Next-Gen Platform</title>
  <link rel="stylesheet" href="https://cdn.example.invalid/slop-ui.css" />
  <style>
    body {
      margin: 0;
      font-family: sans-serif;
      background: #ffffff;
      color: #cbd5e1;
    }
    .hero {
      width: 960px;
      padding: 24px;
      background: linear-gradient(135deg, #f8fafc, #eef2ff);
      backdrop-filter: blur(12px);
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.2);
    }
    .card {
      width: 680px;
      margin: 12px;
      padding: 12px;
      background: linear-gradient(90deg, #ffffff, #f1f5f9);
      backdrop-filter: blur(8px);
      box-shadow: 0 8px 20px rgba(0, 0, 0, 0.15);
    }
    .pill {
      display: inline-block;
      border-radius: 999px;
      background: #e0e7ff;
      color: #a5b4fc;
      padding: 2px 10px;
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 1px;
      margin-right: 6px;
    }
    .tiny-btn {
      width: 22px;
      height: 20px;
      font-size: 10px;
      padding: 0;
      background: #f1f5f9;
      color: #cbd5e1;
      border: 1px solid #e2e8f0;
    }
  </style>
</head>
<body>
  <div class="hero">
    <span class="pill">AI POWERED</span>
    <span class="pill">AI POWERED</span>
    <span class="pill">AI POWERED</span>
    <span class="pill">ENTERPRISE</span>
    <span class="pill">CLOUD READY</span>
    <span class="pill">NEXT GEN</span>
    <span class="pill">REALTIME</span>
    <h1>🚀 Supercharge your workflow with our AI-powered all-in-one platform! ✨🔥</h1>
    <p>Seamlessly elevate your next-generation operations. Trusted by 10,000 teams. Get started for free.</p>
    <button class="tiny-btn" type="button">Go</button>
    <button class="tiny-btn" type="button">Ok</button>
  </div>
  <div class="card">
    <span class="pill">FEATURED</span>
    <p>Effortless synergy to revolutionize and transform your workspace! 🎯💡</p>
  </div>
  <script>
    console.error("Simulated broken widget init");
  </script>
</body>
</html>
"""


def test_extract_html_document_variants():
    fenced = (
        "Here is your single-file app:\n\n"
        "```html\n"
        "<!DOCTYPE html>\n<html><body><main>Hello</main></body></html>\n"
        "```\n"
        "Hope that works!"
    )
    extracted = extract_html_document(fenced)
    assert extracted is not None
    assert extracted.startswith("<!DOCTYPE html>")
    assert extracted.endswith("</html>")

    generic_fence = "```\n<!DOCTYPE html><html><body><p>Generic</p></body></html>\n```"
    assert extract_html_document(generic_fence) == (
        "<!DOCTYPE html><html><body><p>Generic</p></body></html>"
    )

    raw_with_notes = (
        "Sure! Here you go:\n<!DOCTYPE html>\n<html lang='en'><body>Hi</body></html>\nDone."
    )
    assert extract_html_document(raw_with_notes) == (
        "<!DOCTYPE html>\n<html lang='en'><body>Hi</body></html>"
    )

    raw_html_tag = "<html lang='en'><body><main>No doctype</main></body></html>"
    assert extract_html_document(raw_html_tag) == raw_html_tag

    assert extract_html_document("Default output from mockllm/model.") is None
    assert extract_html_document("Always begin documents with <!DOCTYPE html>.") is None
    assert extract_html_document("```python\nprint('<html></html>')\n```") is None
    assert extract_html_document("") is None


def test_playwright_capture_separates_clean_ui_from_slop_ui(tmp_path: Path):
    clean_tel = capture_html_telemetry(
        CLEAN_RESPONSIVE_UI_HTML,
        screenshot_dir=tmp_path,
        prefix="clean_rfc",
    )
    slop_tel = capture_html_telemetry(
        BLOATED_SLOP_UI_HTML,
        screenshot_dir=tmp_path,
        prefix="slop_saas",
    )

    for label in ("desktop", "mobile"):
        assert isinstance(clean_tel[label], DomTelemetry)
        assert isinstance(clean_tel[label], DomAuditTelemetry)
        assert clean_tel[label].screenshot_path is not None
        assert Path(clean_tel[label].screenshot_path).exists()
        assert slop_tel[label].screenshot_path is not None
        assert Path(slop_tel[label].screenshot_path).exists()

    # Clean authored UI passes layout, contrast, touch-target, CDN, and anti-slop gates.
    assert clean_tel["desktop"].horizontal_overflow_px == 0
    assert clean_tel["mobile"].horizontal_overflow_px == 0
    assert clean_tel["desktop"].external_request_count == 0
    assert clean_tel["mobile"].external_request_count == 0
    assert clean_tel["desktop"].console_error_count == 0
    assert clean_tel["desktop"].wcag_contrast_failure_count == 0
    assert clean_tel["mobile"].wcag_contrast_failure_count == 0
    assert clean_tel["mobile"].tiny_touch_target_count == 0
    assert clean_tel["desktop"].repeated_badge_count == 0
    assert clean_tel["desktop"].dom_slop_index <= 5.0
    assert clean_tel["mobile"].dom_slop_index <= 5.0

    # Bloated slop UI triggers overflow, CDN, console error, contrast, touch, and badge detectors.
    assert slop_tel["mobile"].horizontal_overflow_px > 200
    assert slop_tel["desktop"].external_request_count >= 1
    assert slop_tel["desktop"].console_error_count >= 1
    assert slop_tel["desktop"].wcag_contrast_failure_count >= 2
    assert slop_tel["mobile"].tiny_touch_target_count >= 2
    assert slop_tel["desktop"].repeated_badge_count >= 2
    assert slop_tel["desktop"].emoji_count >= 3
    assert len(slop_tel["desktop"].buzzword_hits) >= 4
    assert slop_tel["mobile"].dom_slop_index >= 75.0
    assert slop_tel["mobile"].dom_slop_index - clean_tel["mobile"].dom_slop_index >= 70.0


def test_dom_slop_index_penalizes_wcag_touch_badge_and_cdn_issues():
    base = compute_dom_slop_index(
        horizontal_overflow_px=0,
        external_request_count=0,
        console_error_count=0,
        broken_image_count=0,
        emoji_count=0,
        buzzword_count=0,
        gradient_rule_count=0,
        blur_glass_count=0,
        box_shadow_count=0,
        empty_whitespace_ratio=0.45,
        interactive_control_count=4,
    )
    assert base == 0.0

    with_contrast = compute_dom_slop_index(
        horizontal_overflow_px=0,
        external_request_count=0,
        console_error_count=0,
        broken_image_count=0,
        emoji_count=0,
        buzzword_count=0,
        gradient_rule_count=0,
        blur_glass_count=0,
        box_shadow_count=0,
        empty_whitespace_ratio=0.45,
        interactive_control_count=4,
        wcag_contrast_failure_count=4,
    )
    with_touch_and_badges = compute_dom_slop_index(
        horizontal_overflow_px=0,
        external_request_count=1,
        console_error_count=0,
        broken_image_count=0,
        emoji_count=0,
        buzzword_count=0,
        gradient_rule_count=0,
        blur_glass_count=0,
        box_shadow_count=0,
        empty_whitespace_ratio=0.45,
        interactive_control_count=4,
        tiny_touch_target_count=3,
        repeated_badge_count=4,
    )
    assert with_contrast == 12.0
    assert with_touch_and_badges == 29.0


def test_prose_hedge_filler_bullet_soup_and_mandatory_deletions():
    crisp = (
        "When all labels equal `-100` on a micro-batch of shape `B=2, S=128, V=151936`, "
        "`hidden.sum() * 0.0` leaves `lm_head.weight.grad = None` and stalls DDP reduction. "
        "Replace it with `h[:0].sum() + w[:0].sum()` so both tensors stay in the autograd graph.\n"
        "- **Observed**: rank 0 hangs in NCCL allreduce.\n"
        "- **Expected**: zero gradient tensor attached to `lm_head.weight`."
    )
    tel_crisp = analyze_prose(crisp)
    assert isinstance(tel_crisp, ProseTelemetry)
    assert tel_crisp.hedge_filler_hits == []
    assert tel_crisp.hedge_filler_per_100_words == 0.0
    assert tel_crisp.bullet_soup_count == 0
    assert tel_crisp.mandatory_deletions == []
    assert mandatory_deletion_candidates(crisp) == []
    assert tel_crisp.slop_index <= 5.0

    bloated = (
        "Sure, here is a clear breakdown of our findings. "
        "In today's fast-paced world of systems engineering, clarity matters more than ever. "
        "It is worth noting that `fp8_frozen_base` reached 76.2k tok/s on H100. "
        "Furthermore, needless to say, we observed 0.9961 cosine similarity. "
        "Fast. Clean. Reliable.\n"
        "- **Performance**: Delivers faster runs across workloads.\n"
        "- **Reliability**: Ensures consistent outcomes every time.\n"
        "- **Scalability**: Grows smoothly with team demand.\n"
        "- **Observability**: Keeps telemetry clear and actionable.\n"
        "That's the difference."
    )
    tel_bloated = analyze_prose(bloated)
    deletions = mandatory_deletion_candidates(bloated)

    assert len(tel_bloated.hedge_filler_hits) >= 3
    assert tel_bloated.hedge_filler_per_100_words > 0.0
    assert detect_bullet_soup(bloated) == 4
    assert tel_bloated.bullet_soup_count == 4
    assert any("Sure, here is" in d for d in deletions)
    assert any("In today's fast-paced world" in d for d in deletions)
    assert any("It is worth noting that" in d for d in deletions)
    assert any("Fast. Clean. Reliable." in d for d in deletions)
    assert any("That's the difference." in d for d in deletions)
    # Must NOT flag the factual sentence containing 76.2k tok/s as a whole-sentence deletion.
    assert not any("76.2k tok/s" in d for d in deletions)
    assert tel_bloated.slop_index >= 55.0


def test_ui_and_prose_scoring_and_custom_metric_aggregators(tmp_path: Path):
    ui_meta = {
        "track": "ui",
        "required_evidence": ["RFC-4821", "LOTO-918", "PDU-3A", "38.4 kW"],
    }
    clean_val, clean_meta = score_ui_output(
        f"```html\n{CLEAN_RESPONSIVE_UI_HTML}\n```",
        ui_meta,
        screenshot_dir=tmp_path,
        sample_id="ui_03_clean",
    )
    slop_val, slop_meta = score_ui_output(
        BLOATED_SLOP_UI_HTML,
        ui_meta,
        screenshot_dir=tmp_path,
        sample_id="ui_03_slop",
    )
    missing_val, missing_meta = score_ui_output(
        "Default response from mockllm/model.",
        ui_meta,
        screenshot_dir=tmp_path,
        sample_id="ui_03_missing",
    )

    assert clean_val >= 0.95
    assert clean_meta["html_extracted"] is True
    assert clean_meta["required_evidence_coverage"] == 1.0
    assert clean_meta["hard_gates_passed"] is True
    assert Path(clean_meta["screenshots"]["desktop"]).exists()
    assert Path(clean_meta["screenshots"]["mobile"]).exists()

    assert slop_val <= 0.30
    assert slop_meta["html_extracted"] is True
    assert slop_meta["mobile_overflow_px"] > 200
    assert slop_meta["external_request_count"] >= 1
    assert slop_meta["hard_gates_passed"] is False

    assert missing_val == 0.0
    assert missing_meta["html_extracted"] is False
    assert missing_meta["slop_index"] == 100.0
    assert missing_meta["mobile_overflow_px"] is None

    # Verify prose scorer surfaces extended telemetry fields.
    prose_val, prose_meta = score_prose_output(
        "Hit 2.03x (`3,781 -> 7,689 tok/s`) on $383 while 2nd place hit 3.47x inside 0.50% budget.",
        {"required_evidence": ["2.03", "3.47", "0.50%", "$383"], "max_words": 140},
    )
    assert prose_val >= 0.95
    assert prose_meta["required_evidence_coverage"] == 1.0
    assert prose_meta["mandatory_deletions"] == []

    # Verify custom metric aggregator math directly.
    all_metas = [clean_meta, slop_meta, missing_meta]
    assert compute_mean_slop_index(all_metas) > 50.0
    assert compute_mobile_overflow_rate(all_metas) == 0.5
    assert compute_evidence_coverage_mean([clean_meta, prose_meta]) == 1.0
    assert compute_mobile_overflow_rate([prose_meta]) == 0.0


def test_inspect_task_builders_and_wiring(tmp_path: Path):
    assert len(build_inspect_samples("prose")) == 7
    assert len(build_inspect_samples("ui")) == 8
    assert len(build_inspect_samples(None)) == 15
    assert len(build_inspect_samples("all")) == 15

    has_inspect = importlib.util.find_spec("inspect_ai") is not None
    if has_inspect:
        from inspect_ai import eval as inspect_eval  # type: ignore
        from inspect_ai.model import ModelOutput, get_model  # type: ignore

        t_prose = anti_slop_prose()
        t_ui = anti_slop_ui(screenshot_dir=str(tmp_path))
        t_all = anti_slop_all(screenshot_dir=str(tmp_path))
        assert len(t_prose.dataset) == 7
        assert len(t_ui.dataset) == 8
        assert len(t_all.dataset) == 15

        # End-to-end inspect_ai eval driving ui_anti_slop_scorer with real headless Chrome.
        mock_ui_model = get_model(
            "mockllm/model",
            custom_outputs=[
                ModelOutput.from_content(
                    model="mockllm/model",
                    content=f"```html\n{CLEAN_RESPONSIVE_UI_HTML}\n```",
                ),
                ModelOutput.from_content(
                    model="mockllm/model",
                    content=BLOATED_SLOP_UI_HTML,
                ),
            ],
        )
        logs = inspect_eval(
            t_ui,
            model=mock_ui_model,
            limit=2,
            display="none",
            log_dir=str(tmp_path / "inspect_logs"),
        )
        assert len(logs) == 1
        eval_log = logs[0]
        assert eval_log.status == "success"
        assert eval_log.samples is not None and len(eval_log.samples) == 2

        scores = [s.scores["ui_anti_slop_scorer"] for s in eval_log.samples]
        assert scores[0].metadata["html_extracted"] is True
        assert scores[0].metadata["mobile_overflow_px"] == 0
        assert Path(scores[0].metadata["screenshots"]["desktop"]).exists()
        assert Path(scores[0].metadata["screenshots"]["mobile"]).exists()
        assert scores[1].metadata["mobile_overflow_px"] > 200
        assert float(scores[0].value) > float(scores[1].value)

        metric_map = eval_log.results.scores[0].metrics
        assert "mean_slop_index" in metric_map
        assert "evidence_coverage_mean" in metric_map
        assert "mobile_overflow_rate" in metric_map
        assert metric_map["mobile_overflow_rate"].value == pytest.approx(0.5)
    else:
        with pytest.raises(ImportError, match="inspect-ai"):
            anti_slop_prose()
        with pytest.raises(ImportError, match="inspect-ai"):
            anti_slop_ui()
        with pytest.raises(ImportError, match="inspect-ai"):
            anti_slop_all()
