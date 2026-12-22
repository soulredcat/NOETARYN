// SPDX-License-Identifier: Apache-2.0
//! The engine against the CPU reference on a batch of windows, with every
//! mixer kind in every stack, RoPE and NoPE attention, shared and isolated
//! trace steps.

use super::*;
use crate::backbone::{AttentionShape, BackboneConfig, BackboneLayout, DeltaShape, Objective, Recursion};
use crate::compute::cuda::{device_lock, libraries_present};
use crate::model::Steps;
use crate::support::rng::Rng;

fn layout(steps: Steps) -> BackboneLayout {
    BackboneLayout::new(BackboneConfig {
        vocab: 300,
        ctx: 16,
        d_model: 16,
        prelude: "GA".parse().unwrap(),
        core: "AG".parse().unwrap(),
        coda: "G".parse().unwrap(),
        attention: AttentionShape { heads: 4, kv_heads: 2, head_dim: 4, window: 5, rope_base: 10_000.0 },
        delta: DeltaShape { heads: 2, key_dim: 4, value_dim: 6, conv: 3 },
        d_ff: 24,
        recursion: Recursion { inner: 2, outer: 2, halt_threshold: 0.5 },
        steps,
    })
}

#[test]
fn engine_gradient_matches_the_reference() {
    let _lock = device_lock();
    if libraries_present().is_err() {
        eprintln!("SKIPPED: CUDA libraries not present");
        return;
    }
    for steps in [Steps::Shared, Steps::Isolated] {
        let layout = layout(steps);
        let mut params = layout.init(5);
        layout.perturb(&mut params, &mut Rng::stream(5, "engine-test"), 0.1);
        let report = parity(&layout, &params, Objective { entropy: 0.1, deep_supervision: 0.3 }, 0, 3, 9).unwrap();
        assert!(report.passed, "{steps:?}: {report:?}");
    }
}
