// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::model::{ModelConfig, Steps};

fn config(steps: Steps) -> TrainConfig {
    TrainConfig {
        model: ModelConfig { vocab: 257, ctx: 16, d_model: 16, n_layer: 2, n_head: 2, d_ff: 32, steps },
        seed: 5,
        steps: 100,
        batch_sequences: 8,
        lr: 3e-3,
        min_lr: 3e-4,
        warmup_steps: 5,
        weight_decay: 0.1,
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        grad_clip: 1.0,
        log_every: 10,
        eval_every: 0,
        checkpoint_every: 0,
        tokenizer: None,
        micro_batch: None,
        validation_sequences: None,
        corpus: None,
        dialogue_base: None, dialogue_packing: None, replay_per_million: None,
    }
}

#[test]
fn lr_schedule_shape() {
    let cfg = config(Steps::Shared);
    assert!(cfg.lr_at(0) < cfg.lr_at(4));
    assert!((cfg.lr_at(4) - cfg.lr).abs() < 1e-9);
    assert!((cfg.lr_at(100) - cfg.min_lr).abs() < 1e-7);
    assert!(cfg.lr_at(50) < cfg.lr && cfg.lr_at(50) > cfg.min_lr);
}

#[test]
fn stream_windows_are_the_shuffled_documents_concatenated() {
    use crate::support::rng::Rng;
    let docs: Vec<Vec<u32>> = (0..40u32).map(|i| (0..(i * 7) % 13).map(|j| i * 100 + j).collect()).collect();
    let mut shuffled = docs.clone();
    Rng::stream(9, "document-order").shuffle(&mut shuffled);
    let flat: Vec<u32> = shuffled.concat();
    let stream = TokenStream::pack(docs, 9);
    assert_eq!(stream.len(), flat.len());
    let mut out = Vec::new();
    for start in 0..flat.len() {
        for len in [1, 5, 17, flat.len() - start] {
            if start + len <= flat.len() {
                stream.window(start, len, &mut out);
                assert_eq!(out, flat[start..start + len]);
            }
        }
    }
    assert!(TokenStream::pack(vec![], 1).is_empty());
}

#[test]
fn isolated_steps_are_checkpoint_version_2_and_need_tokenizer_v1() {
    for (steps, version) in [(Steps::Shared, "\"format_version\":\"1\""), (Steps::Isolated, "\"format_version\":\"2\"")] {
        let cfg = config(steps);
        let layout = crate::model::Layout::new(cfg.model);
        let params = layout.init(1);
        let state = TrainState { step: 3, m: vec![0.0; params.len()], v: vec![0.0; params.len()], params, sampler: crate::support::rng::Rng::new(2) };
        let mut bytes = checkpoint_bytes(&cfg, &layout, &state).unwrap();
        assert_eq!(load_checkpoint(&bytes).unwrap().config, cfg);
        let frozen = load_frozen_checkpoint(&bytes).unwrap();
        assert_eq!(frozen.config, cfg);
        assert_eq!(frozen.step, state.step);
        assert_eq!(frozen.params, state.params);
        // The version is in the header; relabelling either way is refused.
        let at = bytes.windows(version.len()).position(|w| w == version.as_bytes()).unwrap();
        bytes[at + version.len() - 2] = if steps == Steps::Shared { b'2' } else { b'1' };
        assert!(load_checkpoint(&bytes).unwrap_err().to_string().contains("does not match its trace steps"));
        assert!(load_frozen_checkpoint(&bytes).is_err());
    }
    let cfg = TrainConfig { tokenizer: Some(noetaryn_store::Digest::of(b"tokenizer v2")), ..config(Steps::Isolated) };
    assert!(cfg.validate().unwrap_err().contains("tokenizer v1"));
}

#[test]
fn malformed_checkpoint_dimensions_and_nonfinite_weights_are_refused() {
    let cfg = config(Steps::Shared);
    let layout = crate::model::Layout::new(cfg.model);
    let state = TrainState::fresh(&layout, cfg.seed);
    let bytes = checkpoint_bytes(&cfg, &layout, &state).unwrap();
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let mut header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + header_len]).unwrap();
    let mut train: serde_json::Value = serde_json::from_str(header["__metadata__"]["train_config"].as_str().unwrap()).unwrap();
    train["model"]["ctx"] = serde_json::json!(u64::MAX);
    header["__metadata__"]["train_config"] = serde_json::json!(serde_json::to_string(&train).unwrap());
    let header = serde_json::to_vec(&header).unwrap();
    let mut altered = (header.len() as u64).to_le_bytes().to_vec();
    altered.extend_from_slice(&header);
    altered.extend_from_slice(&bytes[8 + header_len..]);
    assert!(load_checkpoint(&altered).is_err());
    assert!(load_frozen_checkpoint(&altered).is_err());
    let mut altered = bytes;
    // The first stored tensor's first F32 value, independent of tensor order.
    altered[8 + header_len..12 + header_len].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(matches!(load_checkpoint(&altered), Err(e) if e.to_string().contains("non-finite")));
    assert!(matches!(load_frozen_checkpoint(&altered), Err(e) if e.to_string().contains("non-finite")));
}

#[test]
fn frozen_corpus_checkpoint_retains_weights_and_lineage() {
    let mut cfg = config(Steps::Shared);
    cfg.model.vocab = 262;
    cfg.tokenizer = Some(noetaryn_store::Digest::of(b"tokenizer v2"));
    cfg.corpus = Some(CorpusInput { token_manifest: noetaryn_store::Digest::of(b"token manifest"), selection: Default::default(), valid_per_million: 1000 });
    let layout = crate::model::Layout::new(cfg.model);
    let mut state = TrainState::fresh(&layout, cfg.seed);
    state.step = 7;
    state.m.fill(0.25);
    state.v.fill(0.5);
    let bytes = checkpoint_bytes(&cfg, &layout, &state).unwrap();
    let resumed = load_checkpoint(&bytes).unwrap();
    let frozen = load_frozen_checkpoint(&bytes).unwrap();
    assert_eq!(frozen.config, cfg);
    assert_eq!(frozen.step, state.step);
    assert_eq!(frozen.layout.total, layout.total);
    assert_eq!(frozen.params, resumed.state.params);
    assert_eq!(resumed.state.m, state.m);
    assert_eq!(resumed.state.v, state.v);
}

#[test]
fn packed_dialogue_matches_separate_windows_and_masks_every_seam() {
    use crate::compute::cpu::reference::{batch_gradient_targets, batch_gradient_input};
    use crate::model::Layout;
    use noetaryn_tokenizer::bpe::{ASSISTANT, BOS, END_OF_TURN, USER};
    let docs = vec![vec![BOS, USER, 10, END_OF_TURN, ASSISTANT, 11, END_OF_TURN],
                    vec![BOS, USER, 20, END_OF_TURN, ASSISTANT, 21, END_OF_TURN]];
    let stream = TokenStream::pack(docs, 1);
    let ctx = 16;
    let logical = stream.dialogue_windows(ctx).unwrap();
    let packing = PackedDialogue::new(logical.clone(), ctx).unwrap();
    let totals = packing.totals().unwrap();
    assert_eq!(totals, PackingTotals { packs: 1, windows: 2, positions: 16, supervised_positions: 4,
        context_only_positions: 8, boundary_positions: 2, padding_positions: 2 });
    let (mut windows, mut targets, mut slots, mut scratch) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    packing.append(0, &stream, &mut windows, &mut targets, &mut slots, &mut scratch).unwrap();
    let batch = StepBatch { windows: &windows, targets: Some(&targets), slots: Some(&slots) };
    assert_eq!(batch.validate(ctx, true).unwrap(), 4);
    assert_eq!(targets[6], IGNORE_TARGET);
    assert_eq!(targets[13], IGNORE_TARGET);
    assert_eq!(slots[7], crate::model::Slot { pos: 0, hole: [0, 7] });
    assert!(!slots[12].sees(6) && slots[12].sees(7));
    let mut separate = Vec::new();
    let mut separate_targets = Vec::new();
    for window in logical {
        stream.window(window.start, window.end - window.start, &mut scratch);
        separate_targets.extend(std::iter::repeat_n(IGNORE_TARGET, window.score_from - 1));
        separate_targets.extend_from_slice(&scratch[window.score_from..]);
        separate_targets.extend(std::iter::repeat_n(IGNORE_TARGET, ctx + 1 - scratch.len()));
        scratch.resize(ctx + 1, BOS);
        separate.extend_from_slice(&scratch);
    }
    let model = ModelConfig { vocab: 300, ctx, ..config(Steps::Shared).model };
    let layout = Layout::new(model);
    let params = layout.init(12);
    let (nll, grad) = batch_gradient_input(&layout, &params, batch, 0.25);
    let (reference_nll, reference_grad) = batch_gradient_targets(&layout, &params, &separate, Some(&separate_targets), 0.25);
    let relative = |a: &[f32], b: &[f32]| {
        (a.iter().zip(b).map(|(&x, &y)| f64::from(x - y).powi(2)).sum::<f64>() /
            b.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>()).sqrt()
    };
    assert!((nll - reference_nll).abs() < 1e-5);
    assert!(relative(&grad, &reference_grad) < 1e-5);
    // The second window's loss and gradients are independent of all text
    // in the first window, including tied output embeddings.
    let mut second_targets = targets.clone();
    second_targets[..7].fill(IGNORE_TARGET);
    let second = StepBatch { windows: &windows, targets: Some(&second_targets), slots: Some(&slots) };
    let (before, gradient) = batch_gradient_input(&layout, &params, second, 0.5);
    let mut changed = windows.clone();
    changed[2] = 99;
    changed[5] = 100;
    let (after, other) = batch_gradient_input(&layout, &params, StepBatch { windows: &changed, ..second }, 0.5);
    assert!((before - after).abs() < 1e-6 && relative(&gradient, &other) < 1e-6);
    let mut bad_slots = slots;
    bad_slots[1].hole = [0, 2];
    assert!(StepBatch { windows: &windows, targets: Some(&targets), slots: Some(&bad_slots) }.validate(ctx, true).is_err());
}

#[test]
fn packing_checkpoint_binds_the_sampler_version() {
    use noetaryn_store::Digest;
    let mut cfg = config(Steps::Shared);
    assert!(serde_json::to_value(&cfg).unwrap().get("dialogue_packing").is_none());
    cfg.dialogue_packing = Some(DialoguePacking::BestFitV1);
    assert!(cfg.validate().is_err(), "only dialogue tuning may use packing");
    cfg.model.vocab = 300;
    cfg.tokenizer = Some(Digest::of(b"tokenizer"));
    cfg.corpus = Some(CorpusInput { token_manifest: Digest::of(b"tokens"), selection: Default::default(), valid_per_million: 1000 });
    cfg.dialogue_base = Some(Digest::of(b"base"));
    let layout = crate::model::Layout::new(cfg.model);
    let fresh = TrainState::fresh(&layout, cfg.seed);
    let mut bytes = checkpoint_bytes(&cfg, &layout, &fresh).unwrap();
    assert_eq!(load_checkpoint(&bytes).unwrap().config.dialogue_packing, Some(DialoguePacking::BestFitV1));
    let version = "\"format_version\":\"4\"";
    let at = bytes.windows(version.len()).position(|w| w == version.as_bytes()).unwrap();
    bytes[at + version.len() - 2] = b'3';
    assert!(load_checkpoint(&bytes).is_err(), "a packed checkpoint cannot use the legacy sampler's format");
}

#[test]
fn packed_cpu_training_resumes_the_same_sample_stream() {
    use crate::compute::cpu::reference::ReferenceStepper;
    use crate::evaluation::scoring::TokenDocs;
    use crate::model::Layout;
    use noetaryn_store::Digest;
    use noetaryn_tokenizer::bpe::{ASSISTANT, BOS, END_OF_TURN, USER};
    let mut cfg = config(Steps::Shared);
    cfg.model.vocab = 300;
    cfg.steps = 4;
    cfg.warmup_steps = 1;
    cfg.batch_sequences = 2;
    cfg.dialogue_packing = Some(DialoguePacking::BestFitV1);
    cfg.tokenizer = Some(Digest::of(b"tokenizer"));
    cfg.corpus = Some(CorpusInput { token_manifest: Digest::of(b"tokens"), selection: Default::default(), valid_per_million: 1000 });
    cfg.dialogue_base = Some(Digest::of(b"base"));
    cfg.validate().unwrap();
    let docs: Vec<Vec<u32>> = (0..12).map(|i| {
        let mut doc = vec![BOS, USER, 10 + i, END_OF_TURN, ASSISTANT];
        doc.extend(std::iter::repeat_n(30 + i, (i % 6 + 1) as usize));
        doc.push(END_OF_TURN);
        doc
    }).collect();
    let stream = TokenStream::pack(docs.clone(), cfg.seed);
    let valid = TokenDocs { docs: vec![docs[0].clone()], bytes: 1 };
    let layout = Layout::new(cfg.model);
    let mut full = TrainState::fresh(&layout, cfg.seed);
    let mut part = full.clone();
    let train_to = |state: &mut TrainState, stop_at| train(&cfg, &layout, &stream, &valid, None, state,
        &mut ReferenceStepper::new(&cfg, &layout), 1, stop_at, None, |_| Ok(())).unwrap();
    let summary = train_to(&mut full, cfg.steps);
    assert_eq!(summary.tokens_trained, 4 * 2 * 16);
    assert!(summary.supervised_tokens.unwrap() > 0);
    train_to(&mut part, 2);
    let mut loaded = load_checkpoint(&checkpoint_bytes(&cfg, &layout, &part).unwrap()).unwrap();
    assert_eq!(loaded.config, cfg);
    train_to(&mut loaded.state, cfg.steps);
    assert_eq!(checkpoint_bytes(&cfg, &layout, &full).unwrap(), checkpoint_bytes(&cfg, &layout, &loaded.state).unwrap());
}

#[test]
fn a_run_starts_only_with_room_for_its_checkpoints() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("checkpoint.safetensors");
    ensure_checkpoint_room(&path, 1).unwrap();
    let available = noetaryn_store::platform::sys::available_bytes(dir.path()).unwrap();
    let parameters = usize::try_from(available / 12 * 2 / 3).unwrap();
    // Two thirds of the free bytes hold one checkpoint but not two.
    assert_eq!(ensure_checkpoint_room(&path, parameters).unwrap_err().kind(), std::io::ErrorKind::StorageFull);
    std::fs::write(&path, b"previous").unwrap();
    ensure_checkpoint_room(&path, parameters).unwrap();
    assert_eq!(ensure_checkpoint_room(&path, usize::MAX).unwrap_err().kind(), std::io::ErrorKind::StorageFull);
}

#[test]
fn replay_rows_train_general_text_and_resume_the_same_stream() {
    use crate::compute::cpu::reference::ReferenceStepper;
    use crate::evaluation::scoring::TokenDocs;
    use crate::model::Layout;
    use noetaryn_store::Digest;
    use noetaryn_tokenizer::bpe::{ASSISTANT, BOS, END_OF_TURN, USER};
    let mut cfg = config(Steps::Shared);
    cfg.model.vocab = 300;
    cfg.steps = 6;
    cfg.warmup_steps = 1;
    cfg.batch_sequences = 4;
    cfg.eval_every = 3;
    cfg.dialogue_packing = Some(DialoguePacking::BestFitV1);
    cfg.tokenizer = Some(Digest::of(b"tokenizer"));
    cfg.corpus = Some(CorpusInput { token_manifest: Digest::of(b"tokens"), selection: Default::default(), valid_per_million: 1000 });
    cfg.dialogue_base = Some(Digest::of(b"base"));
    let packs_only = cfg.clone();
    cfg.replay_per_million = Some(0);
    assert!(cfg.validate().is_err(), "a replay rate is positive");
    cfg.replay_per_million = Some(500_000);
    cfg.validate().unwrap();
    let dialogues: Vec<Vec<u32>> = (0..12).map(|i| {
        let mut doc = vec![BOS, USER, 10 + i, END_OF_TURN, ASSISTANT];
        doc.extend(std::iter::repeat_n(30 + i, (i % 6 + 1) as usize));
        doc.push(END_OF_TURN);
        doc
    }).collect();
    let general: Vec<Vec<u32>> = (0..20u32).map(|i| (0..40).map(|t| 60 + (i * 7 + t) % 200).collect()).collect();
    let (stream, replayed) = (TokenStream::pack(dialogues.clone(), cfg.seed), TokenStream::pack(general.clone(), cfg.seed));
    let valid = TokenDocs { docs: vec![dialogues[0].clone()], bytes: 1 };
    let general_valid = TokenDocs { docs: vec![general[0].clone()], bytes: 40 };
    let replay = Some(Replay { stream: &replayed, valid: &general_valid });
    let layout = Layout::new(cfg.model);
    let run = |cfg: &TrainConfig, replay, state: &mut TrainState, stop_at| {
        let mut general_records = 0;
        let summary = train(cfg, &layout, &stream, &valid, replay, state, &mut ReferenceStepper::new(cfg, &layout), 1, stop_at, None, |e| {
            general_records += usize::from(matches!(e, Event::Valid(v) if v.general_valid.is_some()));
            Ok(())
        });
        summary.map(|s| (s, general_records))
    };
    let mut full = TrainState::fresh(&layout, cfg.seed);
    let (summary, records) = run(&cfg, replay, &mut full, cfg.steps).unwrap();
    assert!(summary.final_general_valid.is_some() && records == 2);
    let mut plain = TrainState::fresh(&layout, cfg.seed);
    let (without, records) = run(&packs_only, None, &mut plain, cfg.steps).unwrap();
    assert!(without.final_general_valid.is_none() && records == 0);
    assert_ne!(checkpoint_bytes(&cfg, &layout, &full).unwrap(), checkpoint_bytes(&packs_only, &layout, &plain).unwrap());
    assert!(run(&cfg, None, &mut TrainState::fresh(&layout, cfg.seed), 1).is_err(), "a replay run needs its stream");
    assert!(run(&packs_only, replay, &mut TrainState::fresh(&layout, cfg.seed), 1).is_err(), "and only a replay run takes one");

    let mut part = TrainState::fresh(&layout, cfg.seed);
    run(&cfg, replay, &mut part, 3).unwrap();
    let bytes = checkpoint_bytes(&cfg, &layout, &part).unwrap();
    let mut loaded = load_checkpoint(&bytes).unwrap();
    assert_eq!(loaded.config.replay_per_million, Some(500_000));
    run(&cfg, replay, &mut loaded.state, cfg.steps).unwrap();
    assert_eq!(checkpoint_bytes(&cfg, &layout, &full).unwrap(), checkpoint_bytes(&cfg, &layout, &loaded.state).unwrap());
}
