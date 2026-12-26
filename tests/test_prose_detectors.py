from anti_slop_bench.prose_detectors import analyze_prose


def test_prose_detector_separates_craft_from_slop():
    clean = (
        "Our 1x B200 Halo run finished at 2.03x (3,781 -> 7,689 tok/s) on $383 in credits, "
        "while 2nd place hit 3.47x on $251. The gap wasn't hardware: we locked ourselves into "
        "pure BF16 while the verifier allowed a 0.50% loss_mean budget where MXFP8 forward + "
        "MXFP4 MLP backward passed cleanly. Lesson: audit `judging.py` tolerances before writing kernel 1."
    )
    slop = (
        "🚀 Let's dive into a revolutionary game-changer in AI optimization! "
        "It's not about hardware — it's about unlocking a transformative paradigm shift. "
        "Fast. Seamless. Effortless. We leveraged cutting-edge techniques to supercharge "
        "and elevate our robust ecosystem — seamlessly delivering next-generation results. "
        "That's the difference."
    )
    t_clean = analyze_prose(clean)
    t_slop = analyze_prose(slop)

    assert t_clean.slop_index <= 10.0
    assert t_clean.concrete_evidence_hits >= 5
    assert t_slop.slop_index >= 70.0
    assert len(t_slop.banned_lexicon_hits) >= 6
    assert t_slop.antithesis_hits >= 1
    assert t_slop.triad_hits >= 1
    assert t_slop.mic_drop_closer is True
    assert t_slop.emoji_count >= 1
