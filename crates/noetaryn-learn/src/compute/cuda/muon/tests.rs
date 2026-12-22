// SPDX-License-Identifier: Apache-2.0
//! The device update against its CPU reference over consecutive steps,
//! with wide and tall projection matrices, with and without clipping.

use super::*;
use crate::backbone::{AttentionShape, BackboneConfig, BackboneLayout, DeltaShape, Hybrid, Recursion};
use crate::compute::cuda::{device_lock, libraries_present};
use crate::model::Steps;

/// Projection matrices both wide (`d × d_ff`) and tall (`d_ff × d`).
fn layout() -> BackboneLayout {
    BackboneLayout::new(BackboneConfig {
        vocab: 19,
        ctx: 8,
        d_model: 12,
        prelude: "A".parse().unwrap(),
        core: "G".parse().unwrap(),
        coda: "".parse().unwrap(),
        attention: AttentionShape { heads: 2, kv_heads: 1, head_dim: 6, window: 4, rope_base: 10_000.0 },
        delta: DeltaShape { heads: 2, key_dim: 4, value_dim: 5, conv: 3 },
        d_ff: 20,
        recursion: Recursion { inner: 1, outer: 2, halt_threshold: 0.5 },
        steps: Steps::Shared,
    })
}

#[test]
fn device_update_matches_the_reference() {
    let _lock = device_lock();
    if libraries_present().is_err() {
        eprintln!("SKIPPED: CUDA libraries not present");
        return;
    }
    let layout = layout();
    for clip in [1e9, 0.5] {
        let cfg = Hybrid { grad_clip: clip, ..Hybrid::default() };
        let report = parity(&layout, &layout.init(3), cfg, 0, 3, 11).unwrap();
        assert!(report.passed, "clip {clip}: {report:?}");
        assert_eq!(report.steps, 3);
    }
}
