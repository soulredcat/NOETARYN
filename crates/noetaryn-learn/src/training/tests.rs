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
        dialogue_base: None,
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
    cfg.corpus = Some(CorpusInput { token_manifest: noetaryn_store::Digest::of(b"token manifest"), valid_per_million: 1000 });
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
