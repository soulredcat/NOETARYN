// SPDX-License-Identifier: Apache-2.0
//! A unit read from a source: its key and normalized body with its
//! near-duplicate signature, or the structural reason the reader refused it
//! (a namespace, redirect, markup, message policy or incomplete dialogue).
//! Readers build items in parallel; the admission engine decides the bodies
//! in source order.

use noetaryn_text::{Body, Signature};

pub(crate) struct Item {
    pub key: String,
    pub outcome: std::result::Result<(Body, Signature), &'static str>,
}

impl Item {
    pub fn reject(key: String, why: &'static str) -> Self {
        Self { key, outcome: Err(why) }
    }

    pub fn new(key: String, body: Body) -> Self {
        let sig = Signature::new(body.digest(), &body.text(), body.is_dialogue());
        Self { key, outcome: Ok((body, sig)) }
    }
}
