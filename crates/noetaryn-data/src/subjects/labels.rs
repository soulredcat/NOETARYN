// SPDX-License-Identifier: Apache-2.0
//! Subject labels for the articles of a reviewed Wikipedia dump, from the
//! category links its editors assigned (docs/research/KNOWLEDGE-ORGANIZATION.md).
//! The dump's category pages give the category graph; subject tree 1 and
//! its label rule give every article at most one subject. The labels are
//! published as a dataset manifest whose parent is the raw manifest and
//! whose leaves are the canonical subject tree, the labels and every
//! assigned category, so a label can be traced to the categories behind it.

use std::collections::BTreeMap;
use std::sync::Arc;

use noetaryn_catalog::{Catalog, ProvenanceRecord, RightsStatus, Verification};
use noetaryn_place::{assign, label, Graph, Label, SubjectTree};
use noetaryn_store::platform::parallel::available_jobs;
use noetaryn_store::{EncodedManifest, Encoding, LocalCas, ManifestKind, ObjectRef, ObjectStore, SegmentedBuilder};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{json, Value};

use crate::catalog::require_review;
use crate::pipeline::SHARD;
use crate::source::{Kind, Plan, Result, Source};
use crate::wiki::{self, Categorized};

/// The format of a labels manifest.
pub(super) const LABELS_FORMAT: &str = "noetaryn.subjects.labels/1";

/// JSON lines stored as Zstandard objects of at most `SHARD` bytes each.
struct Lines {
    role: &'static str,
    bytes: Vec<u8>,
    refs: Vec<ObjectRef>,
}

impl Lines {
    fn new(role: &'static str) -> Self {
        Self { role, bytes: vec![], refs: vec![] }
    }

    fn push(&mut self, cas: &LocalCas, row: &Value) -> Result<()> {
        let mut line = serde_json::to_vec(row)?;
        line.push(b'\n');
        if self.bytes.len() + line.len() > SHARD {
            self.flush(cas)?;
        }
        self.bytes.extend(line);
        Ok(())
    }

    fn flush(&mut self, cas: &LocalCas) -> Result<()> {
        if !self.bytes.is_empty() {
            let receipt = cas.put_encoded(&mut &self.bytes[..], Encoding::Zstd)?;
            self.refs.push(ObjectRef { role: self.role.into(), sha256: receipt.digest, bytes: receipt.bytes });
            self.bytes.clear();
        }
        Ok(())
    }
}

#[derive(Debug, Default, Serialize)]
struct Counts {
    articles: usize,
    labeled: usize,
    /// No field holds the majority of the article's assigned categories.
    divided: usize,
    /// None of the article's categories has a subject.
    unmapped: usize,
    categories: usize,
    category_pages: usize,
    assigned: usize,
    ambiguous: usize,
}

struct Labels {
    refs: Vec<ObjectRef>,
    counts: Counts,
    by_subject: BTreeMap<String, usize>,
}

fn wikipedia(plan: &Plan) -> Result<&Source> {
    let mut found = plan.sources.iter().filter(|s| s.kind == Kind::Wikipedia);
    match (found.next(), found.next()) {
        (Some(source), None) => Ok(source),
        _ => Err("subject labels need a plan with exactly one Wikipedia source".into()),
    }
}

fn build(cas: &LocalCas, plan: &Plan, tree: &SubjectTree) -> Result<Labels> {
    let h = tree.hierarchy()?;
    let source = wikipedia(plan)?;
    let index = source.index.as_ref().ok_or("a Wikipedia source needs its index")?;
    let (mut graph, mut articles) = (Graph::default(), Vec::<(u64, Vec<u32>)>::new());
    let mut budget = plan.max_decoded_bytes;
    wiki::read(&mut cas.open(&source.file.sha256)?, source.file.bytes, cas.open(&index.sha256)?, &mut budget, &wiki::categorized, |page| {
        match page {
            Categorized::Article { id, categories } => {
                if articles.len() == plan.max_records {
                    return Err("the dump has more articles than the plan's max_records".into());
                }
                let numbers = categories.iter().map(|n| graph.intern(n)).collect::<Result<Vec<_>>>()?;
                articles.push((id, numbers));
            }
            Categorized::Category { name, parents } => graph.category(&name, &parents)?,
            Categorized::Other => {}
        }
        Ok(())
    })?;
    let assignment = assign(tree, &h, &graph)?;
    let mut counts = Counts {
        articles: articles.len(), categories: graph.len(), category_pages: graph.pages(), ambiguous: assignment.ambiguous, ..Counts::default()
    };
    let labels: Vec<Label> = articles.par_iter().map(|(_, c)| label(&tree.rule, &h, &assignment, c)).collect();
    let (mut rows, mut by_subject) = (Lines::new("labels"), BTreeMap::new());
    for ((id, _), l) in articles.iter().zip(labels) {
        match l {
            Label::Subject(n) => {
                let subject = &tree.subjects[n].id;
                counts.labeled += 1;
                *by_subject.entry(subject.clone()).or_default() += 1;
                rows.push(cas, &json!({"key": id.to_string(), "subject": subject}))?;
            }
            Label::Divided => counts.divided += 1,
            Label::Unmapped => counts.unmapped += 1,
        }
    }
    rows.flush(cas)?;
    let mut assigned = Lines::new("categories");
    for (c, a) in assignment.iter() {
        counts.assigned += 1;
        assigned.push(cas, &json!({"category": graph.name(c), "subject": tree.subjects[a.subject].id, "hops": a.hops}))?;
    }
    assigned.flush(cas)?;
    let subjects = cas.put_bytes(&tree.canonical_bytes()?)?;
    let first = ObjectRef { role: "subjects".into(), sha256: subjects.digest, bytes: subjects.bytes };
    let refs = std::iter::once(first).chain(rows.refs).chain(assigned.refs).collect();
    Ok(Labels { refs, counts, by_subject })
}

/// Labels every article of the plan's one Wikipedia dump under subject tree
/// 1 and publishes the labels. The result does not depend on `jobs`.
pub async fn label_subjects(db: &mut Catalog, cas: Arc<LocalCas>, plan: Plan, jobs: usize) -> Result<Value> {
    plan.validate()?;
    if jobs == 0 || jobs > available_jobs() {
        return Err("jobs must fit the available CPU allocation".into());
    }
    require_review(db, &plan).await?;
    let raw = wikipedia(&plan)?.raw()?.encode()?;
    db.publish(cas.clone(), &raw, Verification::Full, jobs).await?;
    let tree = SubjectTree::subjects1();
    let (id, digest, rule) = (tree.id.clone(), tree.digest()?, tree.rule.clone());
    let store = cas.clone();
    let (plan, labels) = tokio::task::spawn_blocking(move || -> Result<_> {
        let workers = rayon::ThreadPoolBuilder::new().num_threads(jobs).build()?;
        let labels = workers.install(|| build(&store, &plan, &tree))?;
        Ok((plan, labels))
    })
    .await??;
    require_review(db, &plan).await?;
    let acquired_at = wikipedia(&plan)?.file.time();
    for r in &labels.refs {
        db.register_object(cas.clone(), r.sha256).await?;
        db.ensure_provenance(&ProvenanceRecord {
            object: r.sha256,
            source_id: format!("b1/{}/subject-{}", raw.digest, r.role),
            acquired_at,
            rights_status: RightsStatus::Approved,
            rights_evidence: format!("Inherited B1 rights from reviewed raw manifest {}", raw.digest),
            transform_version: LABELS_FORMAT.into(),
            reviewer: None,
        })
        .await?;
        if !db.object_admitted(&r.sha256).await? {
            return Err("a derived label object has a conflicting rights decision".into());
        }
    }
    let attributes = BTreeMap::from([
        ("format".to_string(), LABELS_FORMAT.to_string()),
        ("subjects".into(), id.clone()),
        ("subjects.sha256".into(), digest.to_hex()),
        ("rule.hops".into(), rule.hops.to_string()),
        ("rule.majority".into(), format!("{}/{}", rule.majority[0], rule.majority[1])),
        ("counts".into(), serde_json::to_string(&labels.counts)?),
        ("labeled_by_subject".into(), serde_json::to_string(&labels.by_subject)?),
    ]);
    let mut builder = SegmentedBuilder::new(ManifestKind::Dataset, vec![raw.digest], attributes)?;
    let mut put = |doc: EncodedManifest| -> Result<()> {
        cas.put_bytes(&doc.bytes)?;
        Ok(())
    };
    for r in &labels.refs {
        builder.push(r.clone(), &mut put)?;
    }
    let root = builder.finish(&mut put)?;
    let root = cas.put_bytes(&root.bytes)?.digest;
    require_review(db, &plan).await?;
    let receipt = db.publish_tree(cas, root, Verification::Full, jobs).await?;
    Ok(json!({
        "manifest": root, "parent": raw.digest, "subjects": id, "subjects_sha256": digest, "counts": labels.counts,
        "labeled_by_subject": labels.by_subject, "newly_published": receipt.newly_published, "jobs": jobs,
    }))
}
