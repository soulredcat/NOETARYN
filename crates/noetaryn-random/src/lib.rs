// SPDX-License-Identifier: Apache-2.0
//! Seeded random numbers shared by every crate: SplitMix64 and its
//! finalizer. Implemented here rather than taken from a crate, so that no
//! dependency upgrade can change a stream: a recorded seed reproduces its
//! data, exams and initializations indefinitely. Each user keeps its own
//! derived draws (label streams, bounded integers), whose outputs are part
//! of its recorded results.

mod splitmix;
#[cfg(test)]
mod tests;

pub use splitmix::*;
