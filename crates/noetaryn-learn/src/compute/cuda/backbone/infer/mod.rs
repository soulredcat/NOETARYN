// SPDX-License-Identifier: Apache-2.0
//! Inference with the backbone engine under the exit rule of
//! [`crate::backbone::infer`]: a halted row repeats its exit step's sublayer
//! inputs in every later outer step. The prototype still computes every row
//! at every step; the exit depths it reports measure the work that skipping
//! halted rows would save.

mod halt;
mod parity;
mod scorer;

pub(super) use halt::Halt;
pub use halt::Readout;
pub use parity::{infer_parity, InferParity};
pub use scorer::BackboneInference;
