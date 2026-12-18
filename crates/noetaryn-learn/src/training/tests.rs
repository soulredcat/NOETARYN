// SPDX-License-Identifier: Apache-2.0
use super::*;
use crate::model::ModelConfig;

#[test]
fn lr_schedule_shape() {
    let model = ModelConfig { vocab: 257, ctx: 16, d_model: 16, n_layer: 2, n_head: 2, d_ff: 32 };
    let cfg = TrainConfig {
        model,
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
    };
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
