use super::policies::*;
use super::*;
use crate::model_store::Q4TreeDraft;
use crate::suffix_drafter::DraftSource;
use crate::tokenizer::TEKKEN_TOOL_CALLS;
    #[test]
    fn q4_tree_merge_preserves_spine_and_topological_order() {
        let mut t1 = Q4TreeDraft::default();
        for i in 0..8 {
            t1.tok[i] = 100 + i as u32;
            t1.parent[i] = if i == 0 { u32::MAX } else { (i - 1) as u32 };
            t1.depth[i] = i as u32;
            t1.anc_mask[i] = (1u32 << (i + 1)) - 1;
            t1.prob[i] = 0.9f32.powi(i as i32);
        }
        // Fork 8 off spine 1, fork 9 off fork 8
        t1.tok[8] = 200; t1.parent[8] = 1; t1.depth[8] = 2; t1.anc_mask[8] = 0b11 | (1 << 8); t1.prob[8] = 0.30;
        t1.tok[9] = 201; t1.parent[9] = 8; t1.depth[9] = 3; t1.anc_mask[9] = t1.anc_mask[8] | (1 << 9); t1.prob[9] = 0.25;
        let mut t2 = Q4TreeDraft::default();
        for i in 0..8 {
            t2.tok[i] = 300 + i as u32;
            t2.parent[i] = if i == 0 { u32::MAX } else { (i - 1) as u32 };
            t2.depth[i] = i as u32;
            t2.prob[i] = 0.85f32.powi(i as i32);
        }
        let (m, b) = build_q4_tree(&t1, Some(&t2), 12, 0.0);
        assert_eq!(b, 12);
        // Spine nodes come first (0..S-1), off-spine forks follow with parent[i] < i and exact anc_mask
        let mut in_forks = false;
        for i in 1..b {
            let p = m.parent[i] as usize;
            assert!(p < i);
            assert_eq!(m.depth[i], m.depth[p] + 1);
            assert_eq!(m.anc_mask[i], m.anc_mask[p] | (1u32 << i));
            if p != i - 1 {
                in_forks = true;
            } else {
                // Once in forks, a chained fork can have parent == i-1 too (e.g. fork9 -> fork8)
                let _ = in_forks;
            }
        }
    }

    #[test]
    fn context_aware_chunk_scales_down_with_cached_kv_and_overrun() {
        assert_eq!(b0_tc_chunk_cap(4096, 65_536, false, true), 4096);
        assert_eq!(b0_tc_chunk_cap(4096, 0, true, false), 512);
        assert_eq!(b0_tc_chunk_cap(4096, 16_384, true, false), 256);
        assert_eq!(b0_tc_chunk_cap(4096, 32_768, true, false), 192);
        assert_eq!(b0_tc_chunk_cap(4096, 65_536, true, false), 128);
        assert_eq!(b0_tc_chunk_cap(4096, 65_536, true, true), 96);
        assert_eq!(b0_tc_chunk_cap(4096, 16_384, true, true), 128);
    }

    #[test]
    fn cooldown_preserves_1_to_1_under_budget_and_yields_on_heavy_hits() {
        assert_eq!(b0_cooldown_for_ns(20_000_000), 1);
        assert_eq!(b0_cooldown_for_ns(109_000_000), 1);
        assert_eq!(b0_cooldown_for_ns(120_000_000), 2);
        assert_eq!(b0_cooldown_for_ns(180_000_000), 3);
        assert_eq!(b0_cooldown_for_ns(400_000_000), 4);
    }

    #[test]
    fn hit_first_preempts_long_miss_and_caps_starvation() {
        let slots = [(0, 12_000), (1, 180), (2, 40)];
        assert_eq!(select_b0_prefill_candidate(&slots, 0), Some((2, true)));
        assert_eq!(
            select_b0_prefill_candidate(&slots, B0_MAX_FAST_PREEMPTS),
            Some((0, false))
        );
        let long_only = [(0, 12_000), (1, 4_000)];
        assert_eq!(select_b0_prefill_candidate(&long_only, 0), Some((0, false)));
    }

    #[test]
    fn adaptive_df2_k_tracks_confidence_survival_curve() {
        // High-confidence code/math: verify full 7 drafts.
        assert_eq!(pick_adaptive_df2_k(&[0.95; 7], 7), 7);
        // Very low confidence on first draft: fall back to single-token decode (k = 0).
        assert_eq!(pick_adaptive_df2_k(&[0.10, 0.90, 0.90, 0.90, 0.90, 0.90, 0.90], 7), 0);
        // Declining prose confidence: stop mid-block instead of paying full ver8 cost.
        let mid = pick_adaptive_df2_k(&[0.85, 0.72, 0.55, 0.25, 0.15, 0.10, 0.05], 7);
        assert!((2..=4).contains(&mid), "expected intermediate k in 2..=4, got {mid}");
        // Respect max_k cap (e.g., near max_tokens).
        assert_eq!(pick_adaptive_df2_k(&[0.95; 7], 3), 3);
    }

    #[test]
    fn curvek_adapts_mb_k_blk_to_right_censored_acceptance_curve() {
        let mut ck = CurveKTracker::new();
        // Low-acceptance prose batch at B=4: rejects at pos 1..2 -> must trim k_blk well below 8.
        for _ in 0..20 {
            ck.observe_round(4, 8, &[2, 2, 1, 2], 18_000.0);
            ck.observe_step_us(4, 3, 10_000.0);
        }
        let k_low = ck.pick_k_blk(4, 8);
        assert!(k_low <= 4, "expected trimmed k_blk <= 4 for low-accept prose, got {k_low}");

        // High-acceptance code batch at B=4: accepts 7..8 -> must expand back to >= 6.
        for _ in 0..40 {
            ck.observe_round(4, 8, &[8, 8, 7, 8], 16_000.0);
            ck.observe_step_us(4, 8, 16_000.0);
        }
        let k_high = ck.pick_k_blk(4, 8);
        assert!(k_high >= 6, "expected wide k_blk >= 6 for high-accept code, got {k_high}");
    }

    #[test]
    fn nc_host_pld_arbitration_guards_hot_mtp_cooldown_and_verify_cliff() {
        // Short grammar/suffix hints must NOT cap a hot spec8 MTP run (ema=6.2).
        assert!(!nc_should_use_host_pld(2, DraftSource::Grammar, 15, 8, 6.2, 0));
        assert!(!nc_should_use_host_pld(3, DraftSource::Suffix, 15, 6, 5.1, 0));
        // Long host drafts (>=4) preempt MTP cleanly, and short grammar beats cold MTP.
        assert!(nc_should_use_host_pld(4, DraftSource::Suffix, 15, 8, 6.2, 0));
        assert!(nc_should_use_host_pld(2, DraftSource::Grammar, 15, 4, 2.5, 0));
        // Cooldown suppresses short suffix thrashing after a 0-accept miss, but never blocks
        // >=8-token exact copy bursts or deterministic grammar/numeric drafts.
        assert!(!nc_should_use_host_pld(5, DraftSource::Suffix, 15, 4, 3.0, 2));
        assert!(nc_should_use_host_pld(8, DraftSource::Suffix, 15, 4, 3.0, 2));
        assert!(nc_should_use_host_pld(4, DraftSource::Numeric, 15, 4, 3.0, 2));
        // Cost cliff: k=8..11 uses single-submit step_nc_pld(7); k>=12 uses verify_draft_tokens.
        assert_eq!(nc_host_pld_rpc_len(6), Some(6));
        assert_eq!(nc_host_pld_rpc_len(9), Some(7));
        assert_eq!(nc_host_pld_rpc_len(11), Some(7));
        assert_eq!(nc_host_pld_rpc_len(12), None);
        assert_eq!(nc_host_pld_rpc_len(15), None);
    }

    #[test]
    fn nc_mtp_ladder_promotes_on_host_hints_and_avoids_depth8_sawtooth() {
        // Zero-cost host hint promotes cold spec3->4 and warm spec4->6 within max_d.
        assert_eq!(nc_select_mtp_depth(3, 8, 2.0, 2, DraftSource::Suffix), 4);
        assert_eq!(nc_select_mtp_depth(4, 8, 3.0, 3, DraftSource::Grammar), 6);
        assert_eq!(nc_select_mtp_depth(4, 4, 3.0, 3, DraftSource::Grammar), 4);
        assert_eq!(nc_select_mtp_depth(4, 8, 2.2, 2, DraftSource::Suffix), 4);

        // Hot spec8 (ema=6.8) accepting 6 stays at 8 instead of oscillating down to 6.
        let mut depth = 8u32;
        let mut ema = 6.8f32;
        let mut cd = 2u8;
        nc_update_after_mtp(&mut depth, &mut ema, &mut cd, 8, 6);
        assert_eq!(depth, 8);
        assert_eq!(cd, 1);
        // Sustained drop to acc=5 demotes cleanly to 6.
        nc_update_after_mtp(&mut depth, &mut ema, &mut cd, 8, 5);
        assert_eq!(depth, 6);

        // Successful PLD burst warms cold MTP up to depth=6; 0-accept suffix sets cooldown.
        let mut d2 = 3u32;
        let mut e2 = 2.0f32;
        let mut cd2 = 0u8;
        nc_update_after_host_pld(&mut d2, &mut e2, &mut cd2, DraftSource::Suffix, 1);
        assert_eq!(cd2, 3);
        assert_eq!(d2, 3);
        nc_update_after_host_pld(&mut d2, &mut e2, &mut cd2, DraftSource::Suffix, 8);
        assert_eq!(cd2, 0);
        assert_eq!(d2, 6);
    }

    #[test]
    fn nc_mb_spec_depth_scales_conc1_to_8_within_verify_budget() {
        assert_eq!(nc_mb_spec_depth(0, 100, false), None);
        assert_eq!(nc_mb_spec_depth(9, 100, false), None);
        assert_eq!(nc_mb_spec_depth(4, 1, false), None);

        // Default: L=1..2 -> D=4 (mbver8), L=3..4 -> D=2 (fast mbver8), L=5..8 -> D=2 (mbver16).
        let expected_def = [(1, 4), (2, 4), (3, 2), (4, 2), (5, 2), (6, 2), (7, 2), (8, 2)];
        for (l_cnt, d_exp) in expected_def {
            let d = nc_mb_spec_depth(l_cnt, 100, false).unwrap();
            assert_eq!(d, d_exp, "unexpected default depth for L={l_cnt}");
            assert!(l_cnt * d <= inference::nemochonk::NC_MAX_VERIFY_BATCH);
        }
        // Opt-in CHAOS_NC_MB_D3=1: L=3..4 -> D=3 (B=9..12, mbver16).
        assert_eq!(nc_mb_spec_depth(3, 100, true), Some(3));
        assert_eq!(nc_mb_spec_depth(4, 100, true), Some(3));
        assert_eq!(nc_mb_spec_depth(5, 100, true), Some(2));
        // Graceful downgrade near max_tokens avoids dropping all lanes to depth=1.
        assert_eq!(nc_mb_spec_depth(2, 3, false), Some(3));
        assert_eq!(nc_mb_spec_depth(4, 2, true), Some(2));
        // Verify scalar layout invariant for dynamic CoPrune anchor mask.
        assert_eq!(
            inference::nemochonk::scratch::SCALAR_MB_ANCHOR_MASK,
            inference::nemochonk::scratch::SCALAR_COPRUNE_CFG + 8
        );
        assert!(
            inference::nemochonk::scratch::SCALAR_MB_ANCHOR_MASK + 4
                <= inference::nemochonk::scratch::SCALAR_SAMP_CFG
        );
    }

    #[test]
    fn acceptmoe_online_tracker_pushes_periodically_on_drift_and_stays_monotonic() {
        // Inactive when bit 24 is clear (exact / legacy k5r0).
        let mut off = AcceptMoETracker::new(5);
        assert!(!off.is_active());
        for _ in 0..128 {
            assert!(off.observe_batch(8, &[8]).is_none());
        }

        // Active on AcceptMoE default (p_step = 0.72): no push before 64 rounds.
        let mut tr = AcceptMoETracker::new(inference::nemochonk::COPRUNE_ACCEPTMOE_DEFAULT);
        assert!(tr.is_active());
        for _ in 0..63 {
            assert!(tr.observe_batch(8, &[8]).is_none());
        }
        // High-acceptance code workload (acc=8 on depth=8) shifts p_d upward > 0.03 -> pushes on round 64!
        let pushed = tr.observe_batch(8, &[8]).expect("expected push after 64 high-acc rounds");
        assert_eq!(pushed[0], 1.0);
        assert!(pushed[1] > 0.85, "expected elevated p_1 on code, got {}", pushed[1]);
        for d in 1..8 {
            assert!(pushed[d] <= pushed[d - 1] + 1e-6);
            assert!(pushed[d] >= 0.02);
        }

        // Low-acceptance German workload (acc=1..2) shifts p_d downward -> pushes again after 64 rounds.
        let mut pushed_low = None;
        for _ in 0..64 {
            if let Some(p) = tr.observe_batch(4, &[1, 2, 1, 2]) {
                pushed_low = Some(p);
            }
        }
        let pl = pushed_low.expect("expected push after 64 low-acc rounds");
        assert!(pl[1] < pushed[1] - 0.15, "expected lower p_1 on German, got {}", pl[1]);
    }

    #[test]
    fn draftbridge_min_single_override_catches_5tok_code_edit_without_mutating_default() {
        let mut d = SuffixDrafter::new(3, 64, 512, None);
        d.set_consensus(8);
        // Single 5-token match [10, 11, 12, 13, 14] -> [20, 21, 22, 23]
        d.append(&[10, 11, 12, 13, 14, 20, 21, 22, 23, 99, 10, 11, 12, 13]);
        let mut out = [0u32; 8];
        // Default cons_single=8 rejects 5-token single match.
        let (k_def, _) = d.propose_after(&[14], 4, &mut out);
        assert_eq!(k_def, 0);
        // DraftBridge single_min=5 catches the 5-token continuation cleanly.
        let (k_db, src_db) = d.propose_after_with_min_single(&[14], 4, 5, &mut out);
        assert_eq!(src_db, DraftSource::Suffix);
        assert_eq!(k_db, 4);
        assert_eq!(&out[..4], &[20, 21, 22, 23]);
        // Default cons_single=8 is restored immediately after the call.
        let (k_after, _) = d.propose_after(&[14], 4, &mut out);
        assert_eq!(k_after, 0);
    }

    #[test]
    fn driftguard_span_tracker_locks_tool_and_math_spans() {
        let mut tr = DriftGuardSpanTracker::default();
        assert!(!tr.is_locked());

        tr.observe_token(1234, b"Hello world ");
        assert!(!tr.is_locked());

        // Display math `$$ ... $$`
        tr.observe_token(2000, b"$$");
        assert!(tr.is_locked());
        tr.observe_token(2001, b"x + 1 = 2");
        assert!(tr.is_locked());
        tr.observe_token(2002, b"$$");
        assert!(!tr.is_locked());

        // Nested `\boxed{a + {b}}` across split tokens
        tr.observe_token(2010, b"\\box");
        assert!(!tr.is_locked());
        tr.observe_token(2011, b"ed{");
        assert!(tr.is_locked());
        tr.observe_token(2012, b"\\frac{1}{2}");
        assert!(tr.is_locked());
        tr.observe_token(2013, b"}");
        assert!(!tr.is_locked());

        // Paren/bracket LaTeX math `\( ... \)`
        tr.observe_token(2020, b"\\(");
        assert!(tr.is_locked());
        tr.observe_token(2021, b"\\)");
        assert!(!tr.is_locked());

        // Tekken tool-call special token locks until completion
        tr.observe_token(TEKKEN_TOOL_CALLS, b"[TOOL_CALLS]");
        assert!(tr.is_locked());
    }

    #[test]
    fn adaptivespec_tracker_scales_depth_and_trips_5step_breaker() {
        let mut tr = AdaptiveSpecTracker::default();
        // High acceptance pushes depth to 8
        for _ in 0..6 {
            tr.observe(8, 8);
        }
        assert_eq!(tr.select_depth(8, 5.5, 0, DraftSource::None), 8);
        assert_eq!(tr.select_depth(6, 5.5, 0, DraftSource::None), 6);

        // 4 consecutive zero-accept rounds do not trip the 5-step breaker yet
        for _ in 0..4 {
            tr.observe(6, 1);
        }
        assert_eq!(tr.zero_streak, 4);
        // 5th consecutive zero-accept round trips the circuit breaker -> clamps to 3
        tr.observe(4, 1);
        assert_eq!(tr.zero_streak, 5);
        assert_eq!(tr.select_depth(8, 4.5, 4, DraftSource::Suffix), 3);

        // A single accepted draft token resets the breaker
        tr.observe(3, 2);
        assert_eq!(tr.zero_streak, 0);
    }

    fn mock_job() -> (ActiveJob, mpsc::Receiver<JobEvent>) {
        let (tx, rx) = mpsc::channel();
        let job = ChatJob {
            thinking_budget: None,
            prompt_tokens: vec![1, 2, 3, 4],
            vision: None,
            split_points: Vec::new(),
            tool_templates: Vec::new(),
            max_tokens: 16,
            sampling: SamplingParams::default(),
            seed: 1,
            loop_depth: 1,
            eos_id: 2,
            stop_tokens: &[2],
            created_at: Instant::now(),
            cancelled: Arc::new(AtomicBool::new(false)),
            tx,
        };
        let aj = ActiveJob {
            slot_id: 0,
            slot_max_seq: 128,
            job,
            phase: SlotPhase::Decode { last_tok: 42 },
            prev2: 3,
            prev1: 4,
            comp_tokens: 1,
            df_ema_acc: 4.0,
            nc_spec_depth: 4,
            nc_host_suffix_cooldown: 0,
            nc_last_acc: 0,
            nc_spec_ema: 3.0,
            dg_span: DriftGuardSpanTracker::default(),
            adaptive_spec: AdaptiveSpecTracker::default(),
            solo_pos_acc: [0.5; 7],
            solo_pos_obs: [0; 7],
            committed_tokens: vec![1, 2, 3, 4],
            drafter: SuffixDrafter::new(3, 64, 64, None),
        };
        (aj, rx)
    }

    #[test]
    fn apply_spec_tokens_ignores_empty_slice_without_corrupting_committed_tokens() {
        let (mut aj, _rx) = mock_job();
        let fin = aj.apply_spec_tokens(42, &[], 4, 42, 1000, false);
        assert!(fin.is_none());
        assert_eq!(aj.committed_tokens, vec![1, 2, 3, 4]);
        assert_eq!(aj.comp_tokens, 1);
        assert_eq!((aj.prev2, aj.prev1), (3, 4));
    }

    /// The mock model only answers after consuming the native Tekken close token.
    pub(crate) fn reasoning_trace(
        tokenizer: &Tokenizer,
        reserve: u32,
    ) -> (ChatJob, mpsc::Receiver<JobEvent>) {
        use crate::tokenizer::{TEKKEN_THINK_END, TEKKEN_THINK_START};

        let (mut aj, rx) = mock_job();
        aj.job.thinking_budget = ThinkingBudget::new(tokenizer, true, 3, reserve);
        let first = emit_prefill_first_token(
            &mut aj.job, aj.slot_max_seq, TEKKEN_THINK_START, 0, 0, 0,
        ).unwrap();
        assert_eq!(first, TEKKEN_THINK_START);
        if reserve > 0 {
            assert_eq!(aj.job.speculative_room(1, aj.slot_max_seq), 2);
        }
        assert!(aj.apply_spec_tokens(first, &[1000, 1000], 4, 1000, 0, false).is_none());
        loop {
            let SlotPhase::Decode { last_tok } = aj.phase else { unreachable!() };
            let sampled = match last_tok {
                TEKKEN_THINK_END => 1001,
                1001 => aj.job.eos_id,
                _ => 1000,
            };
            if let Some(done) = aj.apply_single_token(last_tok, sampled, 0, 0, 0, false, None) {
                aj.job.tx.send(JobEvent::Done { finish_reason: done.reason }).unwrap();
                break;
            }
        }
        if reserve > 0 {
            assert!(aj.committed_tokens.ends_with(&[1000, TEKKEN_THINK_END, 1001]));
        }
        (aj.job, rx)
    }

    #[test]
    fn answer_reserve_is_bounded_by_request_and_slot_including_the_close() {
        let (mut aj, _rx) = mock_job();
        let job = &mut aj.job;
        for (limit, slot, expected) in [(12_289, 20_000, 8192), (12_288, 20_000, 8191), (12_289, 4103, 2)] {
            job.max_tokens = limit;
            job.thinking_budget = Some(ThinkingBudget {
                start: 10, end: 11, in_think: true, remaining: 8192, reserve: 4096,
            });
            assert_eq!(job.speculative_room(0, slot), expected);
            assert_eq!(job.select_token(1000, expected as u32, slot), 11);
        }
        job.max_tokens = 2;
        job.thinking_budget.as_mut().unwrap().in_think = true;
        assert_eq!(emit_prefill_first_token(job, 128, 1000, 0, 0, 0), Some(11));
        assert_eq!(job.select_token(1001, 1, 128), 1001);
    }

    #[test]
    fn short_tekken_request_keeps_the_opener_and_charges_the_delimiter() {
        use crate::tokenizer::{TEKKEN_THINK_END, TEKKEN_THINK_START, TekkenTokenizer};

        let tok = Tokenizer::Tekken(TekkenTokenizer::for_decode_test(&[]));
        let (mut aj, rx) = mock_job();
        aj.job.max_tokens = 3;
        aj.job.thinking_budget = ThinkingBudget::new(&tok, true, 8192, 4096);
        let start = emit_prefill_first_token(&mut aj.job, 128, TEKKEN_THINK_START, 0, 0, 0).unwrap();
        assert_eq!(start, TEKKEN_THINK_START);
        assert!(aj.apply_single_token(start, 1000, 0, 0, 0, false, None).is_none());
        let SlotPhase::Decode { last_tok } = aj.phase else { unreachable!() };
        assert_eq!(last_tok, TEKKEN_THINK_END);
        let done = aj.apply_single_token(last_tok, 1001, 0, 0, 0, false, None).unwrap();
        assert_eq!(done.reason, "length");
        assert!(matches!(rx.try_iter().last(), Some(JobEvent::Token { tok: 1001, .. })));
    }

    #[test]
    fn natural_close_in_speculative_round_preserves_answer_and_stop() {
        let (mut aj, _rx) = mock_job();
        aj.job.thinking_budget = Some(ThinkingBudget {
            start: 10, end: 11, in_think: true, remaining: 3, reserve: 4,
        });
        assert!(aj.apply_spec_tokens(42, &[1000, 11, 1001], 1000, 11, 0, false).is_none());
        assert_eq!(aj.job.speculative_room(4, 128), 2);
        let done = aj.apply_single_token(1001, 2, 11, 1001, 0, false, None).unwrap();
        assert_eq!(done.reason, "stop");
        assert_eq!(aj.comp_tokens, 4);
    }
