// SPDX-License-Identifier: Apache-2.0
//! Multi-turn items as documents. Every turn ends with [`TURN_END`], the
//! record separator of ASCII, which English text never holds; a backbone
//! with turns scopes its attention by it. An answer shares its turn with
//! what it answers, so only the earlier turns lie outside its attention.

use super::{Dialogue, TurnItem};

pub const TURN_END: char = '\u{1e}';

/// The text a model reads before an answer, and the answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub context: String,
    pub answer: String,
}

/// A turn item as one segment: every story turn closed, then the question
/// and the answer cue.
pub fn turn_segments(item: &TurnItem) -> Vec<Segment> {
    let (question, story) = item.turns.split_last().expect("an item ends with its question turn");
    let mut context: String = story.iter().flat_map(|t| [t.as_str(), "\u{1e}"]).collect();
    context.push_str(question);
    context.push_str(" Answer: ");
    vec![Segment { context, answer: item.answer.clone() }]
}

/// A dialogue as one segment per exchange: the facts the system received,
/// the user's utterance and the response cue.
pub fn dialogue_segments(d: &Dialogue) -> Vec<Segment> {
    d.exchanges
        .iter()
        .map(|e| {
            let mut context: String = e.facts.iter().flat_map(|f| [f.as_str(), " "]).collect();
            if let Some(user) = &e.user {
                context.push_str("User: ");
                context.push_str(user);
                context.push(' ');
            }
            context.push_str("System: ");
            Segment { context, answer: e.response.clone() }
        })
        .collect()
}

/// The document of `segments`: each segment's context and answer, closing
/// its turn.
pub fn document(segments: &[Segment]) -> String {
    segments.iter().flat_map(|s| [s.context.as_str(), s.answer.as_str(), "\u{1e}"]).collect()
}
