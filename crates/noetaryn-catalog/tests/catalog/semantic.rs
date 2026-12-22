// SPDX-License-Identifier: Apache-2.0
//! Semantic admission and the knowledge admission engine's decisions,
//! revocable sources, relation retrieval and revision history.

use std::path::PathBuf;

use noetaryn_admission::{Policy, Verdict};
use noetaryn_catalog::{ReviewStatus, SemanticApproval};
use noetaryn_cognition::message::{CognitiveMessage, Representation};
use noetaryn_cognition::semantic::{SemanticRecord, SemanticSource, SEMANTIC_COMPONENT, SEMANTIC_FORMAT, concept_identity};

use super::*;
use super::episodes::{self, now_ms};

fn approval(status: ReviewStatus, seconds: u64) -> SemanticApproval {
    SemanticApproval { reviewer: "fixture owner".into(), evidence: "explicit review of generated observation".into(),
        status, retain_until_unix_ms: now_ms() + 1000 * seconds }
}

fn statement(source: SemanticSource, object: &str) -> SemanticRecord {
    SemanticRecord { format: SEMANTIC_FORMAT.into(), format_version: 1, subject: "fixture subject".into(),
        relation: "fixture relation".into(), object: object.into(), context: "fixture conditions".into(),
        observed_unix_ms: now_ms() - 10, valid_from_unix_ms: Some(10), valid_until_unix_ms: Some(20),
        sources: vec![source], supersedes: None }
}

fn write_record(env: &Env, name: &str, record: &SemanticRecord) -> PathBuf {
    let path = env.dir.path().join(format!("{name}.json"));
    fs::write(&path, record.canonical_bytes().unwrap()).unwrap();
    path
}

fn query(label: &str) -> CognitiveMessage<'_> {
    CognitiveMessage::new(SEMANTIC_COMPONENT, Representation::Concept { identity: concept_identity(label).unwrap() }).unwrap()
}

async fn dataset(env: &Env, c: &mut Catalog, body: &[u8]) -> (SemanticSource, i64) {
    let source = env.put("text", body);
    c.register_object(env.store(), source.sha256).await.unwrap();
    let review = c.record_provenance(&provenance(source.sha256, RightsStatus::Approved)).await.unwrap();
    let data = manifest(ManifestKind::Dataset, vec![], vec![source.clone()]);
    c.publish(env.store(), &data, Verification::Full, JOBS).await.unwrap();
    (SemanticSource { manifest: data.digest, object: source.sha256 }, review)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn semantic_admission_binds_review_sources_and_revision_scope() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let (parent, rights) = dataset(&env, &mut c, b"generated upstream source").await;
    let leaves = env.objects("derived", 5);
    for leaf in &leaves {
        c.register_object(env.store(), leaf.sha256).await.unwrap();
        c.record_provenance(&provenance(leaf.sha256, RightsStatus::Approved)).await.unwrap();
    }
    let mut builder = SegmentedBuilder::new(ManifestKind::Dataset, vec![parent.manifest], BTreeMap::new()).unwrap().with_max_entries(2);
    let mut sink = |segment: EncodedManifest| -> Result<(), ManifestError> { env.cas.put_bytes(&segment.bytes).unwrap(); Ok(()) };
    for leaf in &leaves { builder.push(leaf.clone(), &mut sink).unwrap(); }
    let root = builder.finish(&mut sink).unwrap();
    env.cas.put_bytes(&root.bytes).unwrap();
    c.publish_tree(env.store(), root.digest, Verification::Full, JOBS).await.unwrap();
    let source = SemanticSource { manifest: root.digest, object: leaves[0].sha256 };
    let first = statement(source, "fixture object");
    let first_path = write_record(&env, "first", &first);
    let review = approval(ReviewStatus::Supported, 120);
    let admitted = c.register_semantic(env.store(), first_path.clone(), review.clone(), JOBS).await.unwrap();
    let id = admitted.claim.manifest;
    assert!(admitted.newly_published && admitted.claim.active && admitted.claim.readable);
    let admission = admitted.admission.clone().unwrap();
    assert_eq!((admission.verdict, admission.conflicts.len()), (Verdict::Approved, 0));
    assert_eq!(admitted.claim.sources, vec![source]);
    assert_eq!(admitted.claim.subject, concept_identity(&first.subject).unwrap());
    assert_eq!(admitted.claim.review_status, ReviewStatus::Supported);
    assert!(!c.manifest_admitted(&id).await.unwrap());
    assert!(!c.object_admitted(&admitted.claim.record).await.unwrap());
    assert_eq!(c.read_semantic(env.store(), &id).await.unwrap(), first.canonical_bytes().unwrap());
    let repeated = c.register_semantic(env.store(), first_path.clone(), review.clone(), JOBS).await.unwrap();
    assert!(!repeated.newly_published);
    assert_eq!(repeated.claim, admitted.claim);
    let modified = SemanticApproval { status: ReviewStatus::Disputed, ..review.clone() };
    assert!(c.register_semantic(env.store(), first_path, modified, JOBS).await.is_err());

    let forged = Manifest::new(ManifestKind::Semantic, vec![root.digest], vec![ObjectRef { role: "record.json".into(),
        sha256: admitted.claim.record, bytes: first.canonical_bytes().unwrap().len() as u64 }],
        BTreeMap::from([("format".into(), "noetaryn.semantic/1".into())])).unwrap().encode().unwrap();
    assert!(c.publish(env.store(), &forged, Verification::Full, JOBS).await.is_err());
    let wrong_source = SemanticRecord { sources: vec![SemanticSource { manifest: root.digest, object: parent.object }], ..first.clone() };
    assert!(c.register_semantic(env.store(), write_record(&env, "wrong-source", &wrong_source), review.clone(), JOBS).await.is_err());

    let competing = statement(source, "competing fixture object");
    let competition = c.register_semantic(env.store(), write_record(&env, "competing", &competing),
        approval(ReviewStatus::Disputed, 120), JOBS).await.unwrap();
    assert_eq!(competition.admission.clone().unwrap().verdict, Verdict::Approved, "another object is a distinct statement");
    let related = c.related_semantic(query("fixture subject"), 20).await.unwrap();
    assert_eq!(related.claims.len(), 2);
    assert!(related.claims.iter().any(|r| r.review_status == ReviewStatus::Disputed));
    assert_eq!(c.related_semantic(query("fixture object"), 20).await.unwrap().claims[0].manifest, id);
    let bounded = c.related_semantic(query("fixture subject"), 1).await.unwrap();
    assert!(bounded.scan_limit_reached && bounded.scanned == 1 && bounded.claims.len() == 1);
    assert!(c.related_semantic(CognitiveMessage::new("language", Representation::Concept { identity: admitted.claim.subject }).unwrap(), 10).await.is_err());
    assert!(c.related_semantic(query("fixture subject"), 0).await.is_err());

    let wrong_scope = SemanticRecord { context: "other conditions".into(), supersedes: Some(id), ..first.clone() };
    assert!(c.register_semantic(env.store(), write_record(&env, "wrong-scope", &wrong_scope), review.clone(), JOBS).await.is_err());
    let revised = SemanticRecord { object: "corrected fixture object".into(), supersedes: Some(id), ..first.clone() };
    let replacement = c.register_semantic(env.store(), write_record(&env, "revised", &revised),
        approval(ReviewStatus::Uncertain, 120), JOBS).await.unwrap();
    assert_eq!(replacement.claim.supersedes, Some(id));
    let old = c.semantic_info(&id).await.unwrap();
    assert!(!old.active && old.retained && old.readable && old.superseded_by == Some(replacement.claim.manifest));
    assert_eq!(c.read_semantic(env.store(), &id).await.unwrap(), first.canonical_bytes().unwrap());
    assert!(c.related_semantic(query("fixture object"), 20).await.unwrap().claims.is_empty());
    let other_revision = SemanticRecord { object: "another correction".into(), ..revised.clone() };
    assert!(c.register_semantic(env.store(), write_record(&env, "other-revision", &other_revision), review.clone(), JOBS).await.is_err());
    assert_eq!(c.related_semantic(query("fixture subject"), 20).await.unwrap().claims.len(), 2);

    assert!(c.revoke_semantic(&replacement.claim.manifest, "fixture owner", "withdraw revision").await.unwrap());
    assert!(!c.revoke_semantic(&replacement.claim.manifest, "fixture owner", "repeat withdrawal").await.unwrap());
    assert!(c.read_semantic(env.store(), &replacement.claim.manifest).await.is_err());
    assert_eq!(c.related_semantic(query("fixture subject"), 20).await.unwrap().claims, vec![competition.claim.clone()]);
    let history = c.semantic_inventory(None, 20).await.unwrap();
    assert_eq!(history.len(), 3);
    assert!(history.contains(&old));
    assert!(history.contains(&competition.claim));
    let withdrawn = history.iter().find(|entry| entry.manifest == replacement.claim.manifest).unwrap();
    assert!(withdrawn.revoked && !withdrawn.retained && withdrawn.review_status == ReviewStatus::Uncertain);
    let decoded: Vec<noetaryn_catalog::SemanticInfo> = serde_json::from_slice(&serde_json::to_vec(&history).unwrap()).unwrap();
    assert_eq!(decoded, history);
    assert!(!c.semantic_info(&id).await.unwrap().active);
    c.decide_rights(rights, RightsStatus::Withdrawn, "fixture upstream withdrawal", "fixture owner").await.unwrap();
    assert!(c.related_semantic(query("fixture subject"), 20).await.unwrap().claims.is_empty());
    let inaccessible = c.semantic_info(&id).await.unwrap();
    assert!(!inaccessible.sources_active && !inaccessible.readable);
    assert!(c.read_semantic(env.store(), &id).await.is_err());
    for sql in ["UPDATE noetaryn.semantic_claim SET review_status='supported'", "DELETE FROM noetaryn.semantic_source",
        "TRUNCATE noetaryn.semantic_revocation"] {
        assert!(matches!(CatalogError::from(c.client().batch_execute(sql).await.unwrap_err()), CatalogError::AppendOnly(_)));
    }
    let target = env.dir.path().join("semantic-backup");
    backup::backup(&mut c, env.store(), &target, JOBS).await.unwrap();
    env.cluster.create_database("semantic_restore");
    let spec = env.spec().with_dbname("semantic_restore");
    let restored_root = env.dir.path().join("semantic-restore-cas");
    backup::restore(&target, &spec, &restored_root, JOBS).await.unwrap();
    let mut restored = Catalog::open(&spec).await.unwrap();
    assert_eq!(restored.semantic_info(&id).await.unwrap(), inaccessible);
    assert!(restored.semantic_info(&replacement.claim.manifest).await.unwrap().revoked);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn upgrade_from_v3_preserves_episode_sources_and_propagates_withdrawal() {
    let env = env_or_skip!();
    let mut c = Catalog::connect(&env.spec()).await.unwrap();
    for migration in &MIGRATIONS[..3] { c.client().batch_execute(migration.sql).await.unwrap(); }
    let weights = env.put("checkpoint.safetensors", b"generated prior checkpoint");
    let ckpt = manifest(ManifestKind::Checkpoint, vec![], vec![weights.clone()]);
    c.publish(env.store(), &ckpt, Verification::Full, JOBS).await.unwrap();
    let (path, _) = episodes::conversation(&env, weights.sha256, "prior-episode", true);
    let e = c.register_episode(env.store(), path, ckpt.digest, episodes::approval(120), 4096, JOBS).await.unwrap();
    let before = c.status().await.unwrap();
    let migrated = c.migrate().await.unwrap();
    assert_eq!((migrated.before, migrated.after, migrated.applied), (3, 7, vec![4, 5, 6, 7]));
    let after = c.status().await.unwrap();
    assert_eq!((before.objects,before.object_bytes,before.manifests,before.publications),
        (after.objects,after.object_bytes,after.manifests,after.publications));
    assert_eq!(c.episode_info(&e.episode.manifest).await.unwrap(), e.episode);

    let (data, _) = dataset(&env, &mut c, b"generated corroborating source").await;
    let episode = SemanticSource { manifest: e.episode.manifest, object: e.episode.record };
    let mut record = statement(episode, "fixture object");
    record.sources.push(data);
    record.sources.sort_unstable();
    let path = write_record(&env, "from-episode", &record);
    let review = approval(ReviewStatus::Uncertain, 120);
    let mut other = Catalog::open(&env.spec()).await.unwrap();
    let (one, two) = tokio::join!(c.register_semantic(env.store(), path.clone(), review.clone(), JOBS),
        other.register_semantic(env.store(), path, review.clone(), JOBS));
    let (one,two) = (one.unwrap(),two.unwrap());
    assert_ne!(one.newly_published, two.newly_published);
    assert_eq!(one.claim,two.claim);
    let invalid = statement(SemanticSource { manifest: e.episode.manifest, object: e.summary }, "invalid source object");
    assert!(c.register_semantic(env.store(), write_record(&env, "bad-episode-source", &invalid), review, JOBS).await.is_err());
    assert!(c.revoke_episode(&e.episode.manifest, "fixture owner", "withdraw source episode").await.unwrap());
    let info = c.semantic_info(&one.claim.manifest).await.unwrap();
    assert!(!info.sources_active && !info.readable && !info.active);
    assert!(c.read_semantic(env.store(), &one.claim.manifest).await.is_err());
    assert!(c.related_semantic(query("fixture subject"), 20).await.unwrap().claims.is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn semantic_expiry_and_source_corruption_are_refused() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let (source, _) = dataset(&env, &mut c, b"generated expiring statement source").await;
    let record = statement(source, "fixture object");
    let review = approval(ReviewStatus::Supported, 4);
    let receipt = c.register_semantic(env.store(), write_record(&env, "expiry", &record), review.clone(), JOBS).await.unwrap();
    assert!(receipt.claim.readable);
    tokio::time::sleep(Duration::from_millis(review.retain_until_unix_ms.saturating_sub(now_ms()) + 50)).await;
    assert!(!c.semantic_info(&receipt.claim.manifest).await.unwrap().readable);
    assert!(c.read_semantic(env.store(), &receipt.claim.manifest).await.is_err());
    env.damage(&source.object, b"corrupted fixture source");
    let another = statement(source, "another object");
    let result = c.register_semantic(env.store(), write_record(&env, "corrupt-source", &another), approval(ReviewStatus::Supported, 60), JOBS).await;
    assert!(matches!(result, Err(CatalogError::CorruptObject(_))), "{result:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn semantic_fanout_is_bounded_and_concurrent_revisions_cannot_fork() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let (source, _) = dataset(&env, &mut c, b"generated fanout source").await;
    let review = approval(ReviewStatus::Supported, 120);
    let mut first = None;
    let started = std::time::Instant::now();
    for i in 0..128 {
        let record = SemanticRecord { context: format!("fixture conditions {i}"), ..statement(source, &format!("fixture object {i}")) };
        let receipt = c.register_semantic(env.store(), write_record(&env, "fanout-record", &record), review.clone(), JOBS).await.unwrap();
        if i == 0 { first = Some((record, receipt.claim.manifest)); }
    }
    let import_elapsed = started.elapsed();
    let started = std::time::Instant::now();
    let bounded = c.related_semantic(query("fixture subject"), 64).await.unwrap();
    let retrieval_elapsed = started.elapsed();
    assert_eq!((bounded.scanned, bounded.claims.len()), (64, 64));
    assert!(bounded.scan_limit_reached);
    assert!(bounded.claims.windows(2).all(|w| w[0].manifest < w[1].manifest));
    assert_eq!(c.related_semantic(query("fixture subject"), 64).await.unwrap(), bounded);
    let full = c.related_semantic(query("fixture subject"), 128).await.unwrap();
    assert_eq!(full.claims.len(), 128);
    assert!(!full.scan_limit_reached);
    eprintln!("generated semantic engineering fixture: 128 admissions in {:.3} s, bounded 64-claim retrieval in {:.3} ms",
        import_elapsed.as_secs_f64(), retrieval_elapsed.as_secs_f64() * 1000.0);

    let (first, prior) = first.unwrap();
    let a = SemanticRecord { supersedes: Some(prior), object: "fixture alternate revision a".into(), ..first.clone() };
    let b = SemanticRecord { supersedes: Some(prior), object: "fixture alternate revision b".into(), ..first };
    let mut other = Catalog::open(&env.spec()).await.unwrap();
    let (one, two) = tokio::join!(
        c.register_semantic(env.store(), write_record(&env, "fork-a", &a), review.clone(), JOBS),
        other.register_semantic(env.store(), write_record(&env, "fork-b", &b), review, JOBS)
    );
    let winner = match (one, two) {
        (Ok(winner), Err(CatalogError::Db { code: Some(code), .. })) |
        (Err(CatalogError::Db { code: Some(code), .. }), Ok(winner)) => {
            assert_eq!(code, "23505");
            winner
        }
        result => panic!("expected one successful revision and a uniqueness refusal: {result:?}"),
    };
    assert_eq!(c.semantic_info(&prior).await.unwrap().superseded_by, Some(winner.claim.manifest));
    let current = c.related_semantic(query("fixture subject"), 128).await.unwrap();
    assert_eq!(current.claims.len(), 128);
    assert!(current.claims.iter().all(|e| e.manifest != prior));
    assert!(!current.scan_limit_reached);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn associative_traversal_preserves_paths_and_never_crosses_withdrawn_sources() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let (source, _) = dataset(&env, &mut c, b"generated association source").await;
    let (withdrawn_source, withdrawn_rights) = dataset(&env, &mut c, b"generated source to withdraw").await;
    let review = approval(ReviewStatus::Supported, 120);
    let mut edges = BTreeMap::new();
    for (from, to, backing) in [("alpha", "beta", source), ("beta", "gamma", source),
        ("gamma", "delta", source), ("delta", "beta", source), ("beta", "beta", source),
        ("delta", "epsilon", withdrawn_source), ("epsilon", "zeta", source)] {
        let record = SemanticRecord { subject: from.into(), ..statement(backing, to) };
        let receipt = c.register_semantic(env.store(), write_record(&env, "association", &record), review.clone(), JOBS).await.unwrap();
        edges.insert((from, to), receipt.claim.manifest);
    }
    c.decide_rights(withdrawn_rights, RightsStatus::Withdrawn, "fixture withdrawal", "fixture owner").await.unwrap();

    let inventory = c.semantic_inventory(None, 20).await.unwrap();
    assert_eq!(inventory.len(), 7);
    assert!(inventory.windows(2).all(|pair| pair[0].manifest < pair[1].manifest));
    let withdrawn = inventory.iter().find(|claim| claim.manifest == edges[&("delta", "epsilon")]).unwrap();
    assert!(withdrawn.retained && !withdrawn.sources_active && !withdrawn.active && !withdrawn.readable);
    let first = c.semantic_inventory(None, 2).await.unwrap();
    let rest = c.semantic_inventory(Some(first[1].manifest), 20).await.unwrap();
    assert_eq!([first, rest].concat(), inventory);
    assert!(c.semantic_inventory(Some(inventory.last().unwrap().manifest), 1).await.unwrap().is_empty());
    assert!(c.semantic_inventory(None, 0).await.is_err());

    let one = c.associate_semantic(query("alpha"), 1, 20).await.unwrap();
    assert!(one.depth_budget_exhausted && !one.scan_budget_exhausted);
    assert_eq!((one.nodes.len(),one.scanned,one.associations.len()), (2,1,1));
    let beta = concept_identity("beta").unwrap();
    assert_eq!(one.nodes[1].concept, beta);
    assert_eq!(one.nodes[1].via_claim, Some(edges[&("alpha", "beta")]));
    let related = c.related_semantic(query("alpha"), 20).await.unwrap();
    assert_eq!(one.associations[0].claim.manifest, related.claims[0].manifest);
    assert_eq!(one.attempts, related.attempts);

    let all = c.associate_semantic(query("alpha"), 8, 20).await.unwrap();
    assert!(!all.depth_budget_exhausted && !all.scan_budget_exhausted);
    assert_eq!((all.nodes.len(),all.scanned,all.inactive_sources,all.associations.len()), (4,6,1,5));
    let delta = all.nodes.iter().find(|n| n.concept == concept_identity("delta").unwrap()).unwrap();
    assert_eq!((delta.depth,delta.from_concept,delta.via_claim), (2,Some(beta),Some(edges[&("delta", "beta")])));
    assert!(all.nodes.iter().all(|n| n.concept != concept_identity("epsilon").unwrap() && n.concept != concept_identity("zeta").unwrap()));
    assert_eq!(all.associations.iter().map(|a| a.claim.manifest).collect::<std::collections::BTreeSet<_>>().len(), 5);
    assert_eq!(all.attempts.len(), all.scanned);
    assert_eq!(all.attempts.iter().filter(|entry| !entry.active).count(), 1);
    let inactive = all.attempts.iter().find(|entry| !entry.active).unwrap();
    assert_eq!((inactive.manifest, inactive.record, inactive.depth), (withdrawn.manifest, withdrawn.record, 3));
    assert_eq!(all.attempts.iter().filter(|entry| entry.active).map(|entry| entry.manifest).collect::<Vec<_>>(),
        all.associations.iter().map(|entry| entry.claim.manifest).collect::<Vec<_>>());
    assert!(all.attempts.iter().all(|entry| entry.manifest != edges[&("epsilon", "zeta")]));
    assert_eq!(c.associate_semantic(query("alpha"), 8, 20).await.unwrap(), all);

    let limited = c.associate_semantic(query("alpha"), 8, 2).await.unwrap();
    assert!(limited.scan_budget_exhausted && !limited.depth_budget_exhausted);
    assert_eq!((limited.scanned, limited.associations.len()), (2, 2));
    assert_eq!(limited.attempts, all.attempts[..2]);
    assert!(limited.nodes.len() <= 3);
    assert!(c.associate_semantic(query("alpha"), 0, 20).await.is_err());
    assert!(c.associate_semantic(query("alpha"), 9, 20).await.is_err());
    assert!(c.associate_semantic(query("alpha"), 1, 0).await.is_err());
    assert!(c.revoke_semantic(&edges[&("alpha", "beta")], "fixture owner", "fixture claim withdrawal").await.unwrap());
    let retained = c.semantic_inventory(None, 20).await.unwrap();
    let revoked = retained.iter().find(|claim| claim.manifest == edges[&("alpha", "beta")]).unwrap();
    assert!(revoked.revoked && !revoked.retained && !revoked.active);
    assert!(c.related_semantic(query("alpha"), 20).await.unwrap().attempts.is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memory_admission_refuses_duplicates_and_serializes_conflicts() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let (source, _) = dataset(&env, &mut c, b"generated admission source").await;
    let review = approval(ReviewStatus::Supported, 120);
    let first = statement(source, "12 fixture items");
    let receipt = c.register_semantic(env.store(), write_record(&env, "admitted", &first), review.clone(), JOBS).await.unwrap();
    assert_eq!(receipt.admission.as_ref().unwrap().policy, Policy::uka1().digest().unwrap());
    // The same claim in another record is a duplicate, whatever its review.
    let again = SemanticRecord { observed_unix_ms: first.observed_unix_ms - 1, ..first.clone() };
    for status in [ReviewStatus::Supported, ReviewStatus::Disputed] {
        let e = c.register_semantic(env.store(), write_record(&env, "duplicate", &again), approval(status, 120), JOBS).await.unwrap_err();
        assert!(e.to_string().contains("duplicate"), "{e}");
    }
    let phrase = SemanticRecord { context: "As an AI language model, fixture conditions".into(), ..first.clone() };
    assert!(c.register_semantic(env.store(), write_record(&env, "phrase", &phrase), review.clone(), JOBS).await.is_err());
    // Other numbers in the same scope conflict; another scope or another
    // kind of object does not.
    let other_count = statement(source, "13 fixture items");
    let path = write_record(&env, "other-count", &other_count);
    let e = c.register_semantic(env.store(), path.clone(), review.clone(), JOBS).await.unwrap_err();
    assert!(e.to_string().contains("only as disputed"), "{e}");
    let disputed = c.register_semantic(env.store(), path, approval(ReviewStatus::Disputed, 120), JOBS).await.unwrap();
    let admission = disputed.admission.unwrap();
    assert_eq!((admission.verdict, admission.conflicts), (Verdict::Quarantined, vec![receipt.claim.manifest]));
    let elsewhere = SemanticRecord { context: "other conditions".into(), ..other_count.clone() };
    let distinct = statement(source, "a fixture river");
    for (name, record) in [("elsewhere", &elsewhere), ("distinct", &distinct)] {
        let receipt = c.register_semantic(env.store(), write_record(&env, name, record), review.clone(), JOBS).await.unwrap();
        assert_eq!(receipt.admission.unwrap().verdict, Verdict::Approved);
    }
    // Two conflicting claims registered at once: the scope lock orders
    // them, so one is approved and the other is refused as a conflict.
    let race = |object: &str| SemanticRecord { context: "race".into(), ..statement(source, object) };
    let mut c2 = Catalog::open(&env.spec()).await.unwrap();
    let (one, two) = tokio::join!(
        c.register_semantic(env.store(), write_record(&env, "race-a", &race("3 fixture items")), review.clone(), JOBS),
        c2.register_semantic(env.store(), write_record(&env, "race-b", &race("4 fixture items")), review.clone(), JOBS));
    match (&one, &two) {
        (Ok(_), Err(e)) | (Err(e), Ok(_)) => assert!(e.to_string().contains("only as disputed"), "{e}"),
        result => panic!("expected one admission and one refusal: {result:?}"),
    }
    let rows = c.client().query("SELECT verdict FROM noetaryn.semantic_admission", &[]).await.unwrap();
    assert_eq!(rows.len(), 5);
    let tampered = c.client().execute("UPDATE noetaryn.semantic_admission SET verdict='quarantined'", &[]).await;
    assert!(tampered.is_err(), "decisions are append-only");
}
