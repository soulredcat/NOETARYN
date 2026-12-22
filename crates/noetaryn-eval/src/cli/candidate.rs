// SPDX-License-Identifier: Apache-2.0
//! Scoring of a frozen candidate of either architecture family
//! ([`Candidate`]) on an exam, on the CPU reference or on the device.

use std::io;

use noetaryn_eval::exam::{self, Exam, ExamMetrics};
use noetaryn_eval::protocol::Scoring;
use noetaryn_learn::compute::cuda::backbone::BackboneInference;
use noetaryn_learn::compute::cuda::infer::{InferEngine, EVALUATION_SHARE};
use noetaryn_learn::evaluation::backbone::BackboneScorer;
use noetaryn_learn::evaluation::candidate::{Candidate, BACKBONE_DEVICE_SEQUENCES};
use noetaryn_learn::evaluation::scoring::{AnswerInterface, ModelScorer};

/// Scores a candidate on an exam on the CPU reference or on the device.
pub(super) trait Score {
    fn score(&self, exam: &Exam, interface: &AnswerInterface, max_answer_tokens: usize, scoring: Scoring, threads: usize) -> io::Result<ExamMetrics>;
}

impl Score for Candidate {
    fn score(&self, exam: &Exam, interface: &AnswerInterface, max_answer_tokens: usize, scoring: Scoring, threads: usize) -> io::Result<ExamMetrics> {
        match (self, scoring) {
            (Self::Transformer(c), Scoring::Cpu) => exam::score(&mut ModelScorer { layout: &c.layout, params: &c.params }, exam, interface, max_answer_tokens, threads),
            (Self::Transformer(c), Scoring::Cuda) => {
                let mut device = InferEngine::new(&c.layout, &c.params, 0, EVALUATION_SHARE).map_err(io::Error::from)?;
                exam::score(&mut device, exam, interface, max_answer_tokens, threads)
            }
            (Self::Backbone(b), Scoring::Cpu) => exam::score(&mut BackboneScorer { layout: &b.layout, params: &b.state.params }, exam, interface, max_answer_tokens, threads),
            (Self::Backbone(b), Scoring::Cuda) => {
                let mut device = BackboneInference::new(0, &b.layout, &b.state.params, BACKBONE_DEVICE_SEQUENCES)?;
                exam::score(&mut device, exam, interface, max_answer_tokens, threads)
            }
        }
    }
}
