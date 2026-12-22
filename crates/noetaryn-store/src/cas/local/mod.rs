// SPDX-License-Identifier: Apache-2.0
//! [`LocalCas`]: the POSIX object store. Opening and recovery are in
//! `open`, streaming ingest and publication in `ingest`, the Zstandard
//! representation in `seekable`, scanning and consistency checks in `scan`,
//! verified reads in `read`, exact physical transfers in `transfer`, and
//! legal erasure in `erase`.

mod erase;
mod handle;
mod ingest;
mod open;
mod read;
mod scan;
mod seekable;
mod transfer;

pub use handle::*;
pub use read::MappedObject;
pub use seekable::FRAME_BYTES;

use super::*;
