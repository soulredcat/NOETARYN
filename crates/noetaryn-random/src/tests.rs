// SPDX-License-Identifier: Apache-2.0
//! The stream against an independent statement of its definition, and its
//! first outputs pinned so that recorded draws cannot change.

use super::*;

#[test]
fn the_stream_follows_its_definition() {
    for seed in [0, 1, 0x6A09_E667_F3BC_C908, u64::MAX] {
        let mut rng = SplitMix64::new(seed);
        let mut state = seed;
        for _ in 0..1000 {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            assert_eq!(rng.next_u64(), z ^ (z >> 31));
        }
    }
}

#[test]
fn the_first_outputs_are_pinned() {
    let mut rng = SplitMix64::new(0);
    let first: Vec<u64> = (0..3).map(|_| rng.next_u64()).collect();
    assert_eq!(first, [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]);
}

#[test]
fn the_finalizer_is_a_bijection_on_samples() {
    let mut seen = std::collections::BTreeSet::new();
    assert!((0..100_000u64).all(|x| seen.insert(mix(x.wrapping_mul(0x9E37_79B9_7F4A_7C15)))));
}
