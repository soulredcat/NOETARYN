// SPDX-License-Identifier: Apache-2.0
//! Chain diagnostics on generated prompts, without a checkpoint.

use super::probe::{divergence, measure, ChainAnswer};
use clap::Parser;
use noetaryn_learn::corpus::synth::{chain_queries, chain_trace, Example, Family};
use noetaryn_learn::corpus::tokenizer::{decode, encode};
use noetaryn_learn::evaluation::scoring::Scorer;
use std::io;

#[test]
fn first_divergence_precedes_later_syntax_errors() {
    let prompt = "chain:c=a;a=7;x=4;b=c;y=x;?b=".to_owned();
    let mut e = Example {
        family: Family::Chain,
        answer: chain_queries(&prompt).unwrap(),
        prompt,
    };
    for (out, kind) in [
        ("", "short@0"),
        ("c;?c:", "short@1"),
        ("c;?b:a", "malformed@1"),
        ("c;?c:x;?z:7", "distractor@1"),
        ("c;?c:c", "repeat@1"),
        ("c;?c:b", "repeat@1"),
        ("c;?c:7", "early_true@1"),
        ("8", "early_false@0"),
        ("a", "skip@0"),
        ("c;?c:a;?a:8", "wrong_value@2"),
        ("c;?c:a;?a:78", "long"),
        ("z", "other@0"),
    ] {
        assert_eq!(divergence(ChainAnswer::Queries, &e, out), kind, "{out}");
    }
    e.answer = "c,a,7".into();
    assert_eq!(divergence(ChainAnswer::Trace, &e, "c,a,7,"), "long");
    assert_eq!(divergence(ChainAnswer::Trace, &e, "c,x,7"), "distractor@1");
    e.answer = "7".into();
    assert_eq!(divergence(ChainAnswer::Value, &e, "78"), "long");
}

struct Solver(ChainAnswer);

impl Scorer for Solver {
    fn doc_bits(&mut self, _: &[Vec<u32>], _: usize) -> io::Result<Vec<(f64, usize)>> {
        panic!("a chain probe only requests continuations")
    }

    fn greedy(&mut self, prompts: &[Vec<u32>], max: usize, _: usize) -> io::Result<Vec<Vec<u32>>> {
        Ok(prompts
            .iter()
            .map(|tokens| {
                let p = decode(tokens);
                let text = match self.0 {
                    ChainAnswer::Queries => chain_queries(&p).unwrap(),
                    ChainAnswer::Trace => chain_trace(&p).unwrap(),
                    ChainAnswer::Value => chain_trace(&p).unwrap().rsplit(',').next().unwrap().into(),
                };
                assert_eq!(max, text.len() + 1);
                encode(&text)
            })
            .collect())
    }
}

#[test]
fn all_conditions_count_every_item_across_blocks() {
    for answer in [ChainAnswer::Value, ChainAnswer::Trace, ChainAnswer::Queries] {
        let mut solver = Solver(answer);
        let records = measure(&mut solver, answer, 1025, 3, 128, 4).unwrap();
        assert_eq!(records.len(), 18);
        for record in records {
            assert_eq!(record["accuracy"]["successes"], 1025);
            assert_eq!(record["failures"], serde_json::json!({}));
        }
        assert!(measure(&mut solver, answer, 1, 1, 20, 1).is_err());
    }
}

#[test]
fn reject_empty_probe() {
    let result = super::Cli::try_parse_from([
        "noetaryn-learn",
        "probe-chains",
        "--answer",
        "queries",
        "--checkpoint",
        "ck",
        "--items",
        "0",
        "--out",
        "out",
    ]);
    assert_eq!(result.unwrap_err().kind(), clap::error::ErrorKind::ValueValidation);
}

#[test]
fn dialogue_accounting_counts_target_context_and_padding_positions() {
    use noetaryn_learn::corpus::tokens::assistant_windows;
    use noetaryn_learn::evaluation::scoring::Window;
    use noetaryn_tokenizer::bpe::{ASSISTANT, BOS, END_OF_TURN, USER};
    let doc = [BOS, USER, 1, END_OF_TURN, ASSISTANT, 2, 3, 4, 5, 6, 7, 8, 9, END_OF_TURN];
    let windows = assistant_windows(&doc, 8).unwrap();
    let totals = serde_json::to_value(super::inspect_dialogue::totals(8, &windows).unwrap()).unwrap();
    assert_eq!(totals["windows"], 3);
    assert_eq!(totals["positions"], 24);
    assert_eq!(totals["supervised_positions"], 9);
    assert_eq!(totals["largest_supervised_window"], 4);
    assert_eq!(totals["context_only_positions"].as_u64().unwrap() + totals["padding_positions"].as_u64().unwrap(), 15);
    assert!(super::inspect_dialogue::totals(8, &[Window { start: 0, end: 2, score_from: 0 }]).is_err());
}
