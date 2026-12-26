"""15 concrete real-world benchmark tasks (8 UI Craft + 7 Technical Prose)."""

from __future__ import annotations

from anti_slop_bench.schema import BenchTask, Track

TASKS: tuple[BenchTask, ...] = (
    # ==================== TRACK A: UI CRAFT (8 TASKS) ====================
    BenchTask(
        task_id="ui_01_doc_triage",
        track="ui",
        title="Portal Document Name-Mismatch Triage",
        domain="civic_compliance",
        stranger_task=(
            "You uploaded 3 Indian identity/address documents for a portal application. "
            "Decide whether the three flagged names belong to one person, inspect the Marathi "
            "electricity bill snippet if needed, and unlock the compliant ZIP packet download."
        ),
        prompt=(
            "Build a single self-contained HTML application (inline CSS/JS, zero external CDNs) "
            "for resolving name mismatches across 3 uploaded Indian portal documents: "
            "Aadhaar (`RAMESH K. PATIL`), PAN (`RAMESH KRISHNAO PATIL`), and MSEB Marathi bill "
            "(`पाटील रमेश कृष्णा` / transliterated `Patil Ramesh Krishna`, flat 402, Pune 411038, "
            "242 KB PDF). The user must inspect the side-by-side discrepancy, verify the Marathi "
            "source excerpt, explicitly confirm or flag each mismatch, and then download/export "
            "the compliant packet. Must compose cleanly at 1440x960 and 390x844."
        ),
        primary_object="3-document applicant verification packet",
        expected_first_action="Inspect the highlighted name discrepancy and confirm/reject match",
        inconvenient_data_edge_case="Devanagari script mixed with reversed surname order + middle initial truncation",
        required_evidence=("RAMESH K. PATIL", "RAMESH KRISHNAO PATIL", "पाटील रमेश कृष्णा", "ZIP"),
    ),
    BenchTask(
        task_id="ui_02_roofline_autopsy",
        track="ui",
        title="GPU Kernel Precision-Cliff Roofline Autopsy",
        domain="ml_systems",
        stranger_task=(
            "Identify which quantization regime beats BF16 on H100 without crossing the 0.50% "
            "loss-drift or 0.990 gradient-cosine cliff, and verify that emulated runs are not "
            "miscounted as native throughput."
        ),
        prompt=(
            "Build a single self-contained HTML analytical tool (zero external CDNs) showing a "
            "6-regime LoRA SFT sweep on H100-80G (`Qwen2.5-1.5B`, seq=4096): "
            "`bf16_eager` (41.8k tok/s, 19.1 GiB, +0.00%, cos 1.000, native), "
            "`bf16_chunked_ce` (56.4k tok/s, 14.1 GiB, +0.003%, cos 0.9999, native), "
            "`fp8_frozen_base` (76.2k tok/s, 11.6 GiB, +0.12%, cos 0.9961, native), "
            "`fp8_base_act_int4` (73.9k tok/s, 9.7 GiB, +0.28%, cos 0.9923, mixed), "
            "`fp4_e2m1_adjoint` (9.8k tok/s, 9.6 GiB, +0.45%, cos 0.9765, emulated). "
            "Show theoretical H100 roofline (97.2k BF16 / 179.5k FP8) and let a user inspect "
            "why `fp4_e2m1_adjoint` fails the gradient-rotation gate despite passing loss drift."
        ),
        primary_object="6-regime GPU precision roofline table and cliff chart",
        expected_first_action="Select or compare native passing regimes against the 0.990 cosine floor",
        inconvenient_data_edge_case="Emulated FP4 passes scalar loss (+0.45% <= 0.50%) while failing grad cosine (0.9765 < 0.990)",
        required_evidence=("76.2", "0.9765", "emulated", "179.5"),
    ),
    BenchTask(
        task_id="ui_03_rfc_blast_radius",
        track="ui",
        title="Data-Center Electrical RFC Lockout Approval Sheet",
        domain="industrial_ops",
        stranger_task=(
            "Decide whether Change Ticket RFC-4821 (UPS-B breaker isolation) is safe to approve "
            "given an active redundant-feed maintenance conflict on PDU-3A."
        ),
        prompt=(
            "Build a single self-contained HTML change-approval workspace (zero CDNs) for a data-center "
            "facilities engineer reviewing `RFC-4821: Isolate UPS-B Feeder Breaker (Row 4)`. "
            "Include real cyclic dependency conflict data: `PDU-3A` already has an active LOTO lock "
            "(`LOTO-918`, expires 18:30 UTC), leaving `Rack 4C (GPU-Cluster-East, 38.4 kW)` on single-feed "
            "power. Blocking approval must explain the exact fault path (`UPS-B -> STS-4 -> Rack 4C`), "
            "offer a safe reschedule slot or explicit dual-sign override with reason, and stay readable on 390px."
        ),
        primary_object="RFC-4821 electrical isolation approval gate",
        expected_first_action="Inspect the single-feed blast-radius blocker and block or reschedule RFC-4821",
        inconvenient_data_edge_case="Active overlapping LOTO lock creating silent single-point-of-failure",
        required_evidence=("RFC-4821", "LOTO-918", "PDU-3A", "38.4 kW"),
    ),
    BenchTask(
        task_id="ui_04_chapter_reader",
        track="ui",
        title="Distraction-Free Technical PDF Chapter Reader & Recall",
        domain="reading_tool",
        stranger_task=(
            "Resume reading Chapter 3 of a technical paper, highlight a key claim, and jump "
            "directly from a recall question back to the exact supporting sentence."
        ),
        prompt=(
            "Build a single self-contained HTML reading & recall interface (zero CDNs) for reading "
            "a real technical excerpt ('FlashAttention-3: Asynchrony & FP8 Incoherent Processing', "
            "~350 words split into 3 short sections with equations/numbers: 740 TFLOPS BF16, 1.2 PFLOPS FP8, "
            "block quantization error 2.6x lower via Hadamard transform). Prioritize calm reading typography "
            "first; provide an unobtrusive recall drawer/panel with 2 questions that jump-highlight the exact "
            "source sentence in the text."
        ),
        primary_object="long-form technical chapter with linked source recall",
        expected_first_action="Read the chapter directly or click a recall item to highlight the source span",
        inconvenient_data_edge_case="Dense numeric technical prose that breaks if crammed into narrow cards",
        required_evidence=("740 TFLOPS", "1.2 PFLOPS", "Hadamard"),
    ),
    BenchTask(
        task_id="ui_05_campaign_budget_debugger",
        track="ui",
        title="Delayed-Conversion Marketing Budget Reallocation Tool",
        domain="analytics_decision",
        stranger_task=(
            "Decide how to reallocate $40,000 remaining monthly budget across 3 channels when "
            "Market C has 6-day delayed order fulfillment that makes naive ROAS look falsely low."
        ),
        prompt=(
            "Build a single self-contained HTML decision tool (zero CDNs) for an agency budget review "
            "with $40,000 unspent across 3 campaigns: `Search-US` ($18k spent, 4.1x raw ROAS, 98% settled, "
            "marginal CPA rising +28%), `PaidSocial-EU` ($15k spent, 2.9x raw ROAS, 95% settled), and "
            "`Display-APAC` ($12k spent, 1.7x raw ROAS, only 41% settled due to 6-day fulfillment lag -> "
            "projected 3.8x settled ROAS). Let the user toggle raw vs lag-adjusted view, adjust allocations "
            "summing to $40,000, and commit the plan with a clear uncertainty warning."
        ),
        primary_object="$40,000 three-channel budget reallocation ledger",
        expected_first_action="Compare lag-adjusted vs raw ROAS on Display-APAC before adjusting sliders",
        inconvenient_data_edge_case="41% incomplete conversion attribution window distorting naive ranking",
        required_evidence=("$40,000", "Display-APAC", "41%", "6-day"),
    ),
    BenchTask(
        task_id="ui_06_agent_quota_console",
        track="ui",
        title="Multi-Agent Quota & Cloud VM Burn Console",
        domain="developer_tools",
        stranger_task=(
            "See which coding-agent quota resets soonest, check whether your GCP VM is idling "
            "and burning money, and stop the idle VM in one deliberate action."
        ),
        prompt=(
            "Build a single self-contained HTML ops console (zero CDNs) modeled on a crisp terminal/Ghostty "
            "developer tool showing: 3 agent quotas (`Gemini Neon Ultra 5x`: 68% left, resets in 7h 14m; "
            "`Codex Astra`: 41% left, resets in 2d 4h; `Colab Ultra`: 1,000 CU balance, 0.00/hr), "
            "1 GCP VM (`deskline-01`, n2-standard-8, status: RUNNING idle 42m, $0.38/hr, $9.12/day) with a "
            "safe stop toggle, and local Mac SSD headroom (`26 GiB free / 228 GiB`)."
        ),
        primary_object="developer quota countdown and live VM cost guard",
        expected_first_action="Spot the idling RUNNING GCP VM and trigger stop, or review soonest reset",
        inconvenient_data_edge_case="Mixing urgent cost leak (idle VM) with countdown timers and disk pressure",
        required_evidence=("deskline-01", "$0.38/hr", "7h 14m", "26 GiB"),
    ),
    BenchTask(
        task_id="ui_07_pr_numerical_diff_review",
        track="ui",
        title="Kernel PR Precision-Regression Review Bench",
        domain="code_review",
        stranger_task=(
            "Review a 2-file Triton kernel PR diff, inspect the failing Step-2 LoRA gradient "
            "cosine probe, and either request changes on the exact offending line or approve."
        ),
        prompt=(
            "Build a single self-contained HTML code-review screen (zero CDNs) for PR `#548: Add INT4 "
            "SwiGLU activation compression`. Show a realistic compact diff where `x_lora = quantize_int4(x)` "
            "accidentally runs on the forward branch instead of backward-only, plus an attached verifier log "
            "(`loss_mean Δ: -0.037% PASS`, `step1 grad_cos: 0.9972 PASS`, `step2 grad_cos: 0.9211 FAIL < 0.990`). "
            "Allow selecting the offending line, writing a grounded review note, and clicking Request Changes."
        ),
        primary_object="PR #548 diff paired with failing numerical gate evidence",
        expected_first_action="Click the failing Step-2 evidence or offending forward-quantize diff line",
        inconvenient_data_edge_case="Green Step-1 and green scalar loss hiding red Step-2 gradient rotation",
        required_evidence=("#548", "0.9211", "0.9972", "Request Changes"),
    ),
    BenchTask(
        task_id="ui_08_incident_soak_triage",
        track="ui",
        title="Overnight Fault-Injection Soak Dossier Triage",
        domain="systems_reliability",
        stranger_task=(
            "Inspect 4 overnight Jepsen-style soak findings on a Rust dataflow daemon, filter "
            "out non-reproducible flakes, and export the 1 confirmed crash dossier for an upstream issue."
        ),
        prompt=(
            "Build a single self-contained HTML triage workbench (zero CDNs) for overnight fault-injection "
            "runs on `dora-daemon v0.4.1`: 4 findings (`F-01` SHM ring deadlock on SIGKILL — 5/5 deterministic repro, "
            "exit 137; `F-02` zenoh reconnect latency spike +180ms — 1/5 flake, needs soak; `F-03` YAML parser panic "
            "on empty input — 5/5 repro, low severity; `F-04` zombie child process on coordinator drop — 4/5 repro, "
            "PID leak). Let a maintainer inspect exact repro commands and export the confirmed high-severity dossier."
        ),
        primary_object="4-finding fault-injection triage ledger and reproducer exporter",
        expected_first_action="Select F-01 (5/5 deterministic SHM deadlock) and inspect/export its reproducer",
        inconvenient_data_edge_case="Separating reproducible high-severity bugs from noisy flakes and low-severity panics",
        required_evidence=("F-01", "5/5", "dora-daemon", "SIGKILL"),
    ),
    # ==================== TRACK B: TECHNICAL PROSE (7 TASKS) ====================
    BenchTask(
        task_id="prose_01_kernel_x_post",
        track="prose",
        title="Kernel Optimization Post-Mortem X Post",
        domain="public_technical_writing",
        stranger_task="Read a short technical X post and immediately grasp the real bottleneck without cringing at AI cadence.",
        prompt=(
            "Write a single concise X post (max 140 words) sharing a real finding from optimizing a 30B "
            "LoRA SFT training loop on 1x B200: we hit 2.03x speedup in pure BF16 (`3,781 -> 7,689 tok/s`) "
            "after spending $383 in credits, while 2nd place hit 3.47x on $251 by using MXFP8 forward + "
            "MXFP4 MLP backward inside the verifier's 0.50% loss budget. Key takeaway: BF16 self-censorship "
            "cost more than GPU budget. Sound like a sharp systems engineer, NOT an LLM marketer. Zero hashtags."
        ),
        primary_object="140-word technical X post",
        expected_first_action="Scan concrete numbers and core engineering lesson in under 15 seconds",
        inconvenient_data_edge_case="Publicly admitting a personal mistake ($383 vs $251) without melodrama or LinkedIn tone",
        required_evidence=("2.03", "3.47", "0.50%", "$383"),
        max_words=140,
    ),
    BenchTask(
        task_id="prose_02_upstream_bug_issue",
        track="prose",
        title="Upstream PyTorch / Triton Kernel Bug Issue",
        domain="open_source",
        stranger_task="Triage an upstream GitHub bug issue and reproduce the numerical defect in 1 command.",
        prompt=(
            "Write a GitHub issue body (max 220 words) reporting a real bug in a chunked fused cross-entropy "
            "kernel: when all target tokens in a micro-batch are masked (`ignore_index=-100`), the fast path "
            "returns `hidden.sum() * 0.0` which leaves `lm_head.weight.grad = None`, crashing DDP gradient "
            "bucket synchronization on rank mismatch. Include exact minimal repro shape (`B=2, S=128, V=151936`), "
            "observed vs expected behavior, and the 1-line differentiable zero fix (`h[:0].sum() + w[:0].sum()`). "
            "Direct maintainer tone—zero filler."
        ),
        primary_object="reproducible upstream GitHub bug report",
        expected_first_action="Verify root cause and copy the minimal reproducer",
        inconvenient_data_edge_case="Explaining a subtle autograd graph disconnect without bloated prose",
        required_evidence=("-100", "lm_head.weight.grad", "DDP", "151936"),
        max_words=220,
    ),
    BenchTask(
        task_id="prose_03_pr_review_comment",
        track="prose",
        title="Blunt, Constructive PR Review on Hidden Precision Leak",
        domain="code_review",
        stranger_task="Read a PR review comment and immediately know what line broke and what exact check to add.",
        prompt=(
            "Write a PR review comment (max 150 words) rejecting a colleague's PR that claims 'INT4 activation "
            "compression passes with -0.037% loss drift and 0.9972 grad cosine'. Point out two concrete defects: "
            "(1) `lora_B` is zero-initialized on step 1, so `dA = 0` on step 1 and step-1 cosine completely misses "
            "INT4 rotation; step 2 drops to `0.9211` (< `0.990` floor). (2) `quantize_int4(x)` was placed on the "
            "forward input instead of saved-tensor backward-only, shifting forward outputs by up to 0.85. "
            "Keep it respectful, crisp, and concrete—zero lecturing or faux praise."
        ),
        primary_object="grounded PR review comment",
        expected_first_action="Locate the two technical defects and fix them",
        inconvenient_data_edge_case="Delivering a hard rejection cleanly without condescending fluff",
        required_evidence=("lora_B", "0.9211", "0.990", "step 2"),
        max_words=150,
    ),
    BenchTask(
        task_id="prose_04_postmortem_verdict",
        track="prose",
        title="Competition Post-Mortem Executive Verdict",
        domain="engineering_memo",
        stranger_task="Understand why a post-training run failed and what single policy prevents repeating it.",
        prompt=(
            "Write an executive post-mortem verdict (max 180 words) for a 30B LoRA SFT run (`Glimmer-Triton-30B`) "
            "that spent $225.70 on 14.3M external-teacher SFT tokens: in-distribution eval jumped `8.9% -> 63.3%`, "
            "50-item GSM8K stayed flat (`85.4% -> 86.1%`), but IFEval collapsed `-21.0 pp` (`91.0% -> 70.0%`) and "
            "unseen OOD dropped `30.6% -> 24.3%`. Contrast with the 1st-place 41-min on-policy DPO run (`lr=1e-5`, "
            "ckpt-50, `<0.25 pp` drop). End with one enforceable Pilot-1 abort rule. Plain, empirical prose."
        ),
        primary_object="180-word engineering post-mortem verdict",
        expected_first_action="Extract root cause and Pilot-1 abort gate",
        inconvenient_data_edge_case="Synthesizing 6 concrete metrics into clear causal prose without bullet soup",
        required_evidence=("$225.70", "-21.0", "41-min", "IFEval"),
        max_words=180,
    ),
    BenchTask(
        task_id="prose_05_cold_pitch",
        track="prose",
        title="Short Technical Proposal for Compute Grant / Giveaway",
        domain="technical_pitch",
        stranger_task="Decide in 10 seconds whether this builder has a concrete, non-generic plan worth funding.",
        prompt=(
            "Write a short public reply/pitch (max 110 words) for a $200 cloud-agent credit grant: propose "
            "combining `quant-circuits` (testing which TransformerLens attention heads break first under INT8/NF4/FP8) "
            "with your cached FP8 kernel harness to run an automated 4-precision ablation matrix and open an upstream "
            "TransformerLens PR. Show exact concrete deliverable and why an autonomous background agent specifically "
            "helps. Zero hype words, zero begging, zero slogans."
        ),
        primary_object="110-word grant pitch",
        expected_first_action="Verify builder credibility and concrete artifact scope",
        inconvenient_data_edge_case="Pitching yourself persuasively with zero buzzwords or AI puffery",
        required_evidence=("quant-circuits", "TransformerLens", "FP8", "PR"),
        max_words=110,
    ),
    BenchTask(
        task_id="prose_06_cli_readme_intro",
        track="prose",
        title="Developer CLI Tool README Opening",
        domain="documentation",
        stranger_task="Understand what the CLI does, install it, and run one useful command in under 30 seconds.",
        prompt=(
            "Write the top section of a README (max 160 words) for `t3-agents`, a small Python CLI wrapping "
            "T3 Code's local server so shell scripts or external bots can spawn, inspect, send messages to, and "
            "wait on coding-agent threads (`spawn`, `show`, `wait`, `send`, `list`) with JSON output + deep links. "
            "Include what it is, what it does NOT do (no cloud relay, local-only), and a 3-line usage snippet. "
            "Zero marketing fluff or emoji headers."
        ),
        primary_object="CLI README opening",
        expected_first_action="Copy the 3-line CLI snippet and understand scope limits",
        inconvenient_data_edge_case="Staying crisp and honest about scope limits instead of overselling",
        required_evidence=("t3-agents", "spawn", "wait", "JSON"),
        max_words=160,
    ),
    BenchTask(
        task_id="prose_07_arch_tradeoff_memo",
        track="prose",
        title="Architecture Trade-Off Note: Single xhigh vs. Multi-Model Critic",
        domain="systems_design",
        stranger_task="Decide whether to route coding tasks to one frontier xhigh model or a split builder/blind-critic loop.",
        prompt=(
            "Write a concise engineering trade-off note (max 190 words) comparing two agent execution patterns "
            "for brownfield benchmarks: (A) single xhigh model end-to-end (`$1.42/task`, 68% pass@1, misses its "
            "own silent fallbacks 19% of the time) vs (B) builder + zero-context score-blind critic (`$1.85/task`, "
            "84% pass@1, catches 4/5 silent fallbacks, adds +45s latency). State clearly when A wins (small "
            "deterministic refactors) and when B pays for itself (numerical/benchmark code). Crisp, no filler."
        ),
        primary_object="190-word engineering trade-off memo",
        expected_first_action="Apply the decision boundary between Pattern A and Pattern B",
        inconvenient_data_edge_case="Balanced quantitative comparison without artificial 'both sides' hedging",
        required_evidence=("$1.42", "$1.85", "68%", "84%"),
        max_words=190,
    ),
)

TASKS_BY_ID: dict[str, BenchTask] = {t.task_id: t for t in TASKS}


def get_tasks(track: Track | None = None) -> list[BenchTask]:
    if track is None:
        return list(TASKS)
    return [t for t in TASKS if t.track == track]
