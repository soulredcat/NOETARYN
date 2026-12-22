// SPDX-License-Identifier: Apache-2.0
//! Owner approval, lineage, expiry and revocation of actual CAS episodes.

use std::io::Read;

use noetaryn_catalog::{EpisodeApproval, EpisodeSearchLimits};
use noetaryn_cognition::conversation::{Limits, RecordHeader, RecordTurn, Sampling, Stop};

use super::*;

pub(super) fn now_ms() -> u64 {
    SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap().as_millis() as u64
}

pub(super) fn conversation(env: &Env, checkpoint: Digest, name: &str, timestamped: bool) -> (std::path::PathBuf, Vec<u8>) {
    let timestamp = now_ms() - 10;
    let header = RecordHeader::new(checkpoint, Digest::of(b"generated tokenizer"), 25, timestamp, 1024,
        Sampling { temperature: 0.0, top_p: 1.0, seed: 9 }, Limits { max_new: 32, max_seconds: 5.0 }).unwrap();
    let turns = [RecordTurn::User { text: format!("fixture user {name}"), recorded_unix_ms: timestamped.then_some(timestamp + 1) },
                 RecordTurn::Assistant { text: "fixture answer".into(), recorded_unix_ms: timestamped.then_some(timestamp + 2),
                    tokens: 3, stop: Stop::EndOfTurn, seconds: 0.1 }];
    let mut bytes = serde_json::to_vec(&header).unwrap();
    for turn in turns {
        bytes.push(b'\n');
        bytes.extend(serde_json::to_vec(&turn).unwrap());
    }
    bytes.push(b'\n');
    let path = env.dir.path().join(format!("{name}.jsonl"));
    fs::write(&path, &bytes).unwrap();
    (path, bytes)
}

pub(super) fn approval(seconds: u64) -> EpisodeApproval {
    EpisodeApproval { reviewer: "fixture owner".into(), evidence: "explicit review of generated test record".into(),
        retain_until_unix_ms: now_ms() + 1000 * seconds }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn episodic_admission_binds_checkpoint_and_retention_without_training_rights() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let weights = env.put("checkpoint.safetensors", b"generated frozen checkpoint fixture");
    let ckpt = manifest(ManifestKind::Checkpoint, vec![], vec![weights.clone()]);
    c.publish(env.store(), &ckpt, Verification::Full, JOBS).await.unwrap();
    let (path, record) = conversation(&env, weights.sha256, "approved", true);
    let approval = approval(60);
    let receipt = c.register_episode(env.store(), path.clone(), ckpt.digest, approval.clone(), 4096, JOBS).await.unwrap();
    assert!(receipt.newly_published && receipt.episode.active);
    assert_eq!(receipt.episode.record, Digest::of(&record));
    assert_eq!(receipt.episode.record_bytes, record.len() as u64);
    assert_eq!(receipt.episode.checkpoint, weights.sha256);
    assert_eq!(receipt.episode.checkpoint_manifest, ckpt.digest);
    assert!(!c.object_admitted(&receipt.episode.record).await.unwrap());
    assert!(!c.manifest_admitted(&receipt.episode.manifest).await.unwrap());
    assert_eq!(c.active_episodes(10).await.unwrap(), vec![receipt.episode.clone()]);
    let search = c.search_episodes(env.store(), "approved answer", 10, 3, 4096).await.unwrap();
    assert_eq!(search.scanned, 1);
    assert_eq!(search.scanned_bytes, record.len() as u64);
    assert_eq!(search.reserved_bytes, record.len() as u64);
    assert_eq!(search.attempts[0].manifest, receipt.episode.manifest);
    assert_eq!(search.attempts[0].record, receipt.episode.record);
    assert!(search.attempts[0].scanned);
    assert_eq!(search.hits[0].episode, receipt.episode.manifest);
    assert_eq!(search.hits[0].matched_terms, 2);
    let mut exported = Vec::new();
    c.open_episode(env.store(), &receipt.episode.manifest).await.unwrap().read_to_end(&mut exported).unwrap();
    assert_eq!(exported, record);
    let repeat = c.register_episode(env.store(), path.clone(), ckpt.digest, approval.clone(), 4096, JOBS).await.unwrap();
    assert!(!repeat.newly_published);
    assert_eq!(repeat.episode, receipt.episode);
    let changed = EpisodeApproval { evidence: "different review".into(), ..approval.clone() };
    assert!(c.register_episode(env.store(), path, ckpt.digest, changed, 4096, JOBS).await.is_err());

    // Generic publication cannot bypass the episode approval, and its raw
    // record cannot acquire training rights from an episodic admission.
    let raw = ObjectRef { role: "conversation.jsonl".into(), sha256: receipt.episode.record, bytes: record.len() as u64 };
    let summary = ObjectRef { role: "summary.json".into(), sha256: receipt.summary, bytes: env.cas.size(&receipt.summary).unwrap().unwrap() };
    let forged = Manifest::new(ManifestKind::Episode, vec![ckpt.digest], vec![raw.clone(), summary],
        BTreeMap::from([("format".into(), "noetaryn.episode/1".into()), ("checkpoint".into(), weights.sha256.to_hex()),
            ("tokenizer".into(), Digest::of(b"other tokenizer").to_hex())])).unwrap().encode().unwrap();
    assert!(c.publish(env.store(), &forged, Verification::Full, JOBS).await.is_err());
    let dataset = manifest(ManifestKind::Dataset, vec![], vec![raw]);
    assert!(matches!(c.publish(env.store(), &dataset, Verification::Full, JOBS).await, Err(CatalogError::RightsNotApproved { .. })));
    let other = env.put("checkpoint.safetensors", b"another checkpoint fixture");
    let other_manifest = manifest(ManifestKind::Checkpoint, vec![], vec![other]);
    c.publish(env.store(), &other_manifest, Verification::Full, JOBS).await.unwrap();
    let (wrong_parent, _) = conversation(&env, weights.sha256, "wrong-parent", true);
    assert!(c.register_episode(env.store(), wrong_parent, other_manifest.digest, approval.clone(), 4096, JOBS).await.is_err());
    let (old, _) = conversation(&env, weights.sha256, "missing-timestamps", false);
    assert!(c.register_episode(env.store(), old, ckpt.digest, approval, 4096, JOBS).await.is_err());
    assert_eq!(c.active_episodes(10).await.unwrap().len(), 1);

    assert!(c.revoke_episode(&receipt.episode.manifest, "fixture owner", "withdraw episode access").await.unwrap());
    assert!(!c.revoke_episode(&receipt.episode.manifest, "fixture owner", "withdraw episode access").await.unwrap());
    let revoked = c.episode_info(&receipt.episode.manifest).await.unwrap();
    assert!(revoked.revoked && !revoked.active);
    assert!(c.open_episode(env.store(), &receipt.episode.manifest).await.is_err());
    assert!(c.active_episodes(10).await.unwrap().is_empty());
    assert!(c.search_episodes(env.store(), "approved answer", 10, 3, 4096).await.unwrap().hits.is_empty());
    assert!(matches!(CatalogError::from(c.client().batch_execute("UPDATE noetaryn.episode SET reviewer='replacement'").await.unwrap_err()), CatalogError::AppendOnly(_)));
    assert!(matches!(CatalogError::from(c.client().batch_execute("DELETE FROM noetaryn.episode_revocation").await.unwrap_err()), CatalogError::AppendOnly(_)));

    // Backup and restore preserve the original approval and revoked access.
    let target = env.dir.path().join("episodes-backup");
    backup::backup(&mut c, env.store(), &target, JOBS).await.unwrap();
    env.cluster.create_database("episode_restore");
    let spec = env.spec().with_dbname("episode_restore");
    let restored_root = env.dir.path().join("episode-restore-cas");
    backup::restore(&target, &spec, &restored_root, JOBS).await.unwrap();
    let restored = Catalog::open(&spec).await.unwrap();
    assert_eq!(restored.episode_info(&receipt.episode.manifest).await.unwrap(), revoked);
    let restored_store = Arc::new(LocalCas::open(restored_root, CasOptions::default()).unwrap());
    assert!(restored.open_episode(restored_store, &receipt.episode.manifest).await.is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn elapsed_episode_retention_blocks_new_access() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let weights = env.put("checkpoint.safetensors", b"generated fixture for expiry");
    let ckpt = manifest(ManifestKind::Checkpoint, vec![], vec![weights.clone()]);
    c.publish(env.store(), &ckpt, Verification::Full, JOBS).await.unwrap();
    let (path, _) = conversation(&env, weights.sha256, "expiring", true);
    let approval = approval(4);
    let receipt = c.register_episode(env.store(), path, ckpt.digest, approval.clone(), 4096, JOBS).await.unwrap();
    assert!(receipt.episode.active);
    let wait = approval.retain_until_unix_ms.saturating_sub(now_ms()) + 100;
    tokio::time::sleep(Duration::from_millis(wait)).await;
    let expired = c.episode_info(&receipt.episode.manifest).await.unwrap();
    assert!(!expired.active && !expired.revoked);
    assert!(c.open_episode(env.store(), &receipt.episode.manifest).await.is_err());
    assert!(c.active_episodes(10).await.unwrap().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn episodic_byte_ceiling_binds_attempts_and_stops_before_the_next_record() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let weights = env.put("checkpoint.safetensors", b"generated scan ceiling checkpoint");
    let ckpt = manifest(ManifestKind::Checkpoint, vec![], vec![weights.clone()]);
    c.publish(env.store(), &ckpt, Verification::Full, JOBS).await.unwrap();
    for name in ["first", "second", "third"] {
        let (path, _) = conversation(&env, weights.sha256, name, true);
        c.register_episode(env.store(), path, ckpt.digest, approval(60), 4096, JOBS).await.unwrap();
    }
    let active = c.active_episodes(10).await.unwrap();
    let first_bytes = active[0].record_bytes;
    let total_bytes: u64 = active.iter().map(|entry| entry.record_bytes).sum();
    let limits = EpisodeSearchLimits { scan_limit: 10, top: 3, max_line_bytes: 4096, max_scan_bytes: Some(first_bytes) };
    let result = c.search_episodes_bounded(env.store(), "fixture", limits).await.unwrap();
    assert_eq!((result.scanned, result.scanned_bytes, result.reserved_bytes), (1, first_bytes, first_bytes));
    assert!(result.byte_limit_reached && !result.scan_limit_reached);
    assert_eq!(result.attempts.len(), 1);
    assert_eq!(result.attempts[0].manifest, active[0].manifest);
    assert_eq!(result.attempts[0].record, active[0].record);
    assert!(result.attempts[0].scanned);
    assert_eq!(result.hits[0].episode, active[0].manifest);

    let all = c.search_episodes_bounded(env.store(), "fixture", EpisodeSearchLimits {
        max_scan_bytes: Some(total_bytes), ..limits
    }).await.unwrap();
    assert_eq!(all.scanned_bytes, total_bytes);
    assert!(!all.byte_limit_reached);
    assert_eq!(all.attempts.iter().map(|entry| entry.manifest).collect::<Vec<_>>(),
        active.iter().map(|entry| entry.manifest).collect::<Vec<_>>());
    let too_small = c.search_episodes_bounded(env.store(), "fixture", EpisodeSearchLimits {
        max_scan_bytes: Some(first_bytes - 1), ..limits
    }).await.unwrap();
    assert!(too_small.byte_limit_reached && too_small.attempts.is_empty() && too_small.hits.is_empty());
    assert_eq!((too_small.reserved_bytes, too_small.scanned_bytes), (0, 0));
    c.revoke_episode(&active[0].manifest, "fixture owner", "fixture withdrawal").await.unwrap();
    let after = c.search_episodes_bounded(env.store(), "fixture", EpisodeSearchLimits {
        max_scan_bytes: Some(total_bytes), ..limits
    }).await.unwrap();
    assert_eq!(after.attempts.len(), 2);
    assert!(after.attempts.iter().all(|entry| entry.manifest != active[0].manifest));
    assert_eq!(after.scanned_bytes, total_bytes - first_bytes);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn derived_index_matches_scans_and_forgets_ended_access() {
    let env = env_or_skip!();
    let mut c = env.catalog().await;
    let weights = env.put("checkpoint.safetensors", b"generated index checkpoint");
    let ckpt = manifest(ManifestKind::Checkpoint, vec![], vec![weights.clone()]);
    c.publish(env.store(), &ckpt, Verification::Full, JOBS).await.unwrap();
    for name in ["alpha", "beta", "gamma"] {
        let (path, _) = conversation(&env, weights.sha256, name, true);
        c.register_episode(env.store(), path, ckpt.digest, approval(60), 4096, JOBS).await.unwrap();
    }
    let mut index = c.episode_index(env.store(), 10, 4096).await.unwrap();
    assert_eq!(index.len(), 3);
    let scan = c.search_episodes(env.store(), "fixture beta answer", 10, 3, 4096).await.unwrap().hits;
    let indexed = c.search_episode_index(&index, "fixture beta answer", 3).await.unwrap();
    assert_eq!(scan, indexed, "the index ranks exactly as the scan");
    let revoked = indexed[0].episode;
    c.revoke_episode(&revoked, "fixture owner", "fixture withdrawal").await.unwrap();
    let after = c.search_episode_index(&index, "fixture beta answer", 3).await.unwrap();
    assert!(after.iter().all(|hit| hit.episode != revoked), "ended access is never returned, even before pruning");
    assert_eq!(c.prune_episode_index(&mut index).await.unwrap(), 1);
    assert!(!index.mentions(&revoked));
    assert_eq!(index.identity(), c.episode_index(env.store(), 10, 4096).await.unwrap().identity(), "pruning equals a rebuild");
}
