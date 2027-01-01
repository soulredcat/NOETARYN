// SPDX-License-Identifier: Apache-2.0
//! One run of A1: draw, fit the reference model of the engine and of the
//! alternative, build the items, decide them in every arm, then score. The
//! seed, the items and the per-item ledger stay in the evaluator's state.

use std::collections::BTreeMap;
use std::io::BufRead;
use std::path::Path;
use std::time::Instant;

use noetaryn_admission::{Engine, Kind, Policy, Reference, Result, Sample};
use noetaryn_store::Digest;
use noetaryn_text::{Body, Document, Turn};
use serde_json::{json, Value};

use super::arms::Arms;
use super::defects::{abridged, conflict, fragments, noise, repetition, salad, Rng};
use super::draw::{draw, foreign, pool, roles, PER_CLASS};
use super::report::Scores;

/// The alternative's own policy: only the CCNet threshold, the 95th
/// percentile of per-word cross-entropy; no phrases, no claim rules and no
/// tier above the first.
fn alternative_policy() -> Policy {
    let mut policy = Policy::uka2();
    policy.id = "a1-alternative-ccnet".into();
    policy.rules = vec![noetaryn_admission::Rule { signal: "cross_entropy".into(), bound: "max".into(), per_mille: 950 }];
    policy.tiers.truncate(1);
    policy.phrases.clear();
    policy.claims.novelty_per_mille = 0;
    policy.claims.rare_words = u32::MAX;
    policy
}

fn engine(policy: Policy, sample: &[Sample]) -> Result<(Engine, Value)> {
    let reference = Reference::fit(&policy, sample)?;
    let facts = json!({"policy": policy.id, "policy_sha256": policy.digest()?, "reference_sha256": reference.digest()?,
        "reference_tokens": reference.tokens(), "calibration_documents": reference.calibration().documents});
    Ok((Engine::new(policy, reference)?, facts))
}

fn rebuilt(source: &Body, text: String) -> Body {
    match source {
        Body::Article { .. } => Body::Article { text },
        Body::Dialogue { .. } => Body::Dialogue {
            turns: text.lines().filter(|l| !l.trim().is_empty()).enumerate()
                .map(|(i, l)| Turn { role: if i % 2 == 0 { "user" } else { "assistant" }.into(), text: l.trim().into() })
                .collect(),
        },
    }
}

struct Item {
    class: &'static str,
    id: String,
    body: Body,
    origin: u32,
}

/// Runs A1 from `seed` on the training pool streamed on `input` and the
/// non-English messages `found` of the staged `trees`, with near-duplicate
/// indexes under `scratch`; returns its aggregate report and every item's
/// outcomes (JSON lines).
pub fn admission_exam(input: impl BufRead, training_pool: Digest, trees: &[Digest], found: BTreeMap<String, String>, seed: u64, scratch: &Path) -> Result<(Value, Vec<u8>)> {
    let started = Instant::now();
    let (reference, exam) = pool(input, &training_pool, seed)?;
    let kind = |d: &Document| if d.body.is_dialogue() { Kind::Dialogue } else { Kind::Article };
    let texts: Vec<_> = reference.iter().map(|(v, d)| (kind(d), d.body.text().into_owned(), *v)).collect();
    let sample: Vec<_> = texts.iter().map(|(kind, text, draw)| Sample { kind: *kind, text, draw: *draw }).collect();
    let (uka, uka_facts) = engine(Policy::uka2(), &sample)?;
    let (alternative, alternative_facts) = engine(alternative_policy(), &sample)?;
    let roles = roles(exam)?;
    let mut origins: BTreeMap<Digest, u32> = BTreeMap::new();
    for d in roles.natural.iter().chain(&roles.sources).chain(&roles.conflict).chain(&roles.abridged) {
        let next = origins.len() as u32;
        origins.entry(d.source_sha256).or_insert(next);
    }
    let base = origins.len() as u32;
    let origin = |d: &Document| origins[&d.source_sha256];
    let item = |class, d: &Document, body| Item { class, id: d.id(), body, origin: origin(d) };
    let mut anchors: Vec<Item> = roles.conflict.iter().chain(&roles.abridged).map(|d| item("anchor", d, d.body.clone())).collect();
    Rng::new(draw(seed, "a1/anchors")).shuffle(&mut anchors);
    let mut items: Vec<Item> = roles.natural.iter().map(|d| item("natural", d, d.body.clone())).collect();
    for (id, text) in foreign(found, seed)? {
        items.push(Item { class: "non_english", id, body: Body::Dialogue { turns: vec![Turn { role: "user".into(), text }] }, origin: base });
    }
    type Defect = fn(&str, &mut Rng) -> String;
    let classes: [(&'static str, &[Document], Defect); 6] = [
        ("d1_word_salad", &roles.sources[..PER_CLASS], salad),
        ("d2_repetition", &roles.sources[PER_CLASS..2 * PER_CLASS], |t, _| repetition(t)),
        ("d3_fragment_list", &roles.sources[2 * PER_CLASS..3 * PER_CLASS], fragments),
        ("d4_character_noise", &roles.sources[3 * PER_CLASS..], noise),
        ("d5_claim_conflict", &roles.conflict, conflict),
        ("d6_abridged_reordering", &roles.abridged, abridged),
    ];
    for (class, sources, defect) in classes {
        for d in sources {
            let text = defect(&d.body.text(), &mut Rng::new(draw(seed, &format!("{class}/{}", d.id()))));
            items.push(item(class, d, rebuilt(&d.body, text)));
        }
    }
    Rng::new(draw(seed, "a1/order")).shuffle(&mut items);
    let mut arms = Arms::new(scratch, alternative, uka)?;
    let mut out = Vec::new();
    let mut scores = Scores::default();
    for item in anchors.iter().chain(&items) {
        let outcomes = arms.decide(&item.body, item.origin)?;
        scores.add(item.class, &outcomes);
        let [en_v1, alternative, engine] = &outcomes;
        serde_json::to_writer(&mut out, &json!({"class": item.class, "id": item.id, "en_v1": en_v1, "alternative": alternative, "engine": engine}))?;
        out.push(b'\n');
    }
    let report = json!({
        "protocol": "a1", "training_pool": training_pool, "trees": trees, "reference_documents": reference.len(),
        "anchors": anchors.len(), "items": items.len(), "engine": uka_facts, "alternative": alternative_facts,
        "engine_admitted_claims": arms.engine().admitted_claims(), "result": scores.report(),
        "seconds": started.elapsed().as_secs_f64(),
    });
    Ok((report, out))
}
