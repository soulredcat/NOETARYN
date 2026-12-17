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
    };
    assert!(cfg.lr_at(0) < cfg.lr_at(4));
    assert!((cfg.lr_at(4) - cfg.lr).abs() < 1e-9);
    assert!((cfg.lr_at(100) - cfg.min_lr).abs() < 1e-7);
    assert!(cfg.lr_at(50) < cfg.lr && cfg.lr_at(50) > cfg.min_lr);
}
