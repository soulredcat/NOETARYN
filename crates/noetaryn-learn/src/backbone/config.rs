// SPDX-License-Identifier: Apache-2.0
//! The backbone's shape ([`BackboneConfig`]): stacks of token mixers, the
//! attention and Gated DeltaNet-2 head shapes, the feed-forward width and
//! the hierarchical recursion (docs/architecture/BACKBONE.md).

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::model::Steps;

/// The token mixer of one block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mixer {
    /// Gated DeltaNet-2 recurrent mixer (`G`).
    Delta,
    /// Gated grouped-query attention mixer (`A`).
    Attention,
}

/// A stack's mixers, written as a string of `G` and `A` (`"GGGA"`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Pattern(pub Vec<Mixer>);

impl std::str::FromStr for Pattern {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        s.chars()
            .map(|c| match c {
                'G' => Ok(Mixer::Delta),
                'A' => Ok(Mixer::Attention),
                _ => Err(format!("unknown mixer {c:?} in pattern {s:?} (G or A)")),
            })
            .collect::<Result<_, _>>()
            .map(Self)
    }
}

impl std::fmt::Display for Pattern {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.iter().try_for_each(|m| f.write_str(if *m == Mixer::Delta { "G" } else { "A" }))
    }
}

impl Serialize for Pattern {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for Pattern {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        String::deserialize(d)?.parse().map_err(serde::de::Error::custom)
    }
}

/// Gated grouped-query attention: `heads` query heads share `kv_heads`
/// key/value heads. RoPE mixers attend within `window` positions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttentionShape {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub window: usize,
    pub rope_base: f64,
}

/// Gated DeltaNet-2 heads with `key_dim × value_dim` state and a causal
/// convolution of `conv` taps on queries, keys and values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeltaShape {
    pub heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv: usize,
}

/// Hierarchical recursion: each of up to `outer` steps applies the core
/// `inner` times to the reasoning latent and once to the answer latent.
/// Inference exits a token at the first outer step whose cumulative exit
/// probability reaches `halt_threshold`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recursion {
    pub inner: usize,
    pub outer: usize,
    pub halt_threshold: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BackboneConfig {
    pub vocab: usize,
    pub ctx: usize,
    pub d_model: usize,
    pub prelude: Pattern,
    pub core: Pattern,
    pub coda: Pattern,
    pub attention: AttentionShape,
    pub delta: DeltaShape,
    pub d_ff: usize,
    pub recursion: Recursion,
    #[serde(default, skip_serializing_if = "Steps::is_shared")]
    pub steps: Steps,
}

impl BackboneConfig {
    pub fn validate(&self) -> Result<(), String> {
        let (a, g, r) = (&self.attention, &self.delta, &self.recursion);
        let dims = [self.vocab, self.ctx, self.d_model, self.d_ff, g.heads, g.key_dim, g.value_dim, g.conv, r.inner, r.outer];
        if dims.contains(&0) {
            return Err("backbone dimensions must be positive".into());
        }
        if self.core.0.is_empty() {
            return Err("the recurrent core needs at least one block".into());
        }
        if self.mixers().any(|m| m == Mixer::Attention) {
            if [a.heads, a.kv_heads, a.head_dim, a.window].contains(&0) {
                return Err("attention dimensions must be positive".into());
            }
            if !a.heads.is_multiple_of(a.kv_heads) {
                return Err(format!("{} query heads cannot share {} key/value heads evenly", a.heads, a.kv_heads));
            }
            if !a.head_dim.is_multiple_of(2) || a.rope_base.is_nan() || a.rope_base <= 1.0 {
                return Err("RoPE needs an even head dimension and a base above 1".into());
            }
        }
        if !(r.halt_threshold > 0.0 && r.halt_threshold <= 1.0) {
            return Err("the halting threshold must lie in (0, 1]".into());
        }
        Ok(())
    }

    /// Every block's mixer in order: prelude, core, coda.
    pub fn mixers(&self) -> impl Iterator<Item = Mixer> + '_ {
        self.prelude.0.iter().chain(&self.core.0).chain(&self.coda.0).copied()
    }
}
