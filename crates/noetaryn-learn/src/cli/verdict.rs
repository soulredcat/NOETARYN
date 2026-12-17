// SPDX-License-Identifier: Apache-2.0
//! `verdict`: the pre-registered decision over all runs.

use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::Path;

use noetaryn_learn::evaluation::scoring::Metrics;
use noetaryn_learn::evaluation::stats::Proportion;
use noetaryn_learn::evaluation::verdict::{decide, Inputs};
use serde_json::Value;

use super::*;

pub(super) fn run_verdict(runs: &Path, protocol: &str, out: &Path) -> io::Result<()> {
    let seeds = ["seed1", "seed2", "seed3"];
    let mut candidates = Vec::new();
    for s in seeds {
        candidates.push((s.to_owned(), metrics_of(&read_json(&runs.join(s).join("eval.json"))?)?));
    }
    let control = metrics_of(&read_json(&runs.join("control1").join("eval.json"))?)?;
    let random = metrics_of(&read_json(&runs.join("random-init-eval.json"))?)?;
    let baselines: Value = read_json(&runs.join("baselines.json"))?;
    let mut ngram = BTreeMap::new();
    for r in baselines["ngram"].as_array().into_iter().flatten() {
        let order = r["candidate"]["order"].as_u64().ok_or_else(|| invalid("n-gram report without order"))? as usize;
        ngram.insert(order, metrics_of(r)?);
    }
    let majority_iid: BTreeMap<String, Proportion> =
        serde_json::from_value(baselines["majority"]["reasoning_iid"].clone()).map_err(invalid)?;
    let majority_ood: BTreeMap<String, Proportion> =
        serde_json::from_value(baselines["majority"]["reasoning_ood"].clone()).map_err(invalid)?;
    let inputs = Inputs { candidates: candidates.clone(), control: control.clone(), ngram: ngram.clone(), majority_iid: majority_iid.clone() };
    let verdict = decide(protocol, &inputs).map_err(invalid)?;
    write_json(out, &verdict)?;

    // Results table: candidates, control and baselines side by side.
    let mut cols: Vec<(String, Option<&Metrics>)> = candidates.iter().map(|(n, m)| (n.clone(), Some(m))).collect();
    cols.push(("shuffled control".into(), Some(&control)));
    for (order, m) in &ngram {
        cols.push((format!("n-gram {order}"), Some(m)));
    }
    cols.push(("random init".into(), Some(&random)));
    cols.push(("majority".into(), None));
    let mut stdout = io::stdout().lock();
    writeln!(stdout, "| Metric | {} |", cols.iter().map(|c| c.0.as_str()).collect::<Vec<_>>().join(" | "))?;
    writeln!(stdout, "|---|{}", "---|".repeat(cols.len()))?;
    let bpb: Vec<String> = cols.iter().map(|(_, m)| m.map_or("–".to_owned(), |m| format!("{:.3}", m.english_test.bits_per_byte))).collect();
    writeln!(stdout, "| English test bits/byte | {} |", bpb.join(" | "))?;
    for cond in ["simple", "prepositional_attractor", "relative_clause_attractor"] {
        let row: Vec<String> = cols.iter().map(|(_, m)| m.map_or("–".to_owned(), |m| cell(m.agreement.get(cond)))).collect();
        writeln!(stdout, "| Agreement {cond} (%) | {} |", row.join(" | "))?;
    }
    for (split, maj) in [("IID", &majority_iid), ("OOD", &majority_ood)] {
        for fam in ["reverse", "add", "chain"] {
            let row: Vec<String> = cols
                .iter()
                .map(|(name, m)| match m {
                    Some(m) => cell(if split == "IID" { m.reasoning_iid.get(fam) } else { m.reasoning_ood.get(fam) }),
                    None if name == "majority" => cell(maj.get(fam)),
                    None => "–".to_owned(),
                })
                .collect();
            writeln!(stdout, "| Reasoning {split} {fam} exact match (%) | {} |", row.join(" | "))?;
        }
    }
    writeln!(stdout)?;
    for c in &verdict.checks {
        writeln!(stdout, "- {}: {} — {}", c.name, if c.passed { "pass" } else { "fail" }, c.detail)?;
    }
    writeln!(stdout, "- accepted: {:?}; rejected: {:?}", verdict.accepted, verdict.rejected)?;
    Ok(())
}
