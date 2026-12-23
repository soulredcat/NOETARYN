// SPDX-License-Identifier: Apache-2.0
//! Memory admission of a new semantic claim by the knowledge admission
//! engine under policy `uka-1` (ADR-038). The claim is compared with the
//! active claims of its scope (subject, relation, context and validity)
//! while the scope is locked, so concurrent registrations see each other.
//! A rejected claim is refused; a quarantined one must be registered as
//! disputed. The decision and the object's numeric form are stored in the
//! registering transaction; claims registered before schema 7 have no form
//! and are compared as duplicates only.

use std::collections::BTreeMap;

use noetaryn_admission::{assess_memory, KnownClaim, MemoryClaim, ObjectForm, Policy, Verdict};
use noetaryn_cognition::semantic::{SemanticIdentities, SemanticRecord};
use noetaryn_store::Digest;
use noetaryn_verify::time::Interval;
use tokio_postgres::{GenericClient, Transaction};

use crate::catalog::{parse_digest, ReviewStatus};
use crate::error::CatalogError;

use super::access::{infos, SELECT_INFO};
use super::types::{semantic_error, SemanticAdmission};

/// Comparable claims beyond this bound make the scope too broad to decide.
const MAX_COMPARED: i64 = 1_000;

fn validity(from: Option<u64>, until: Option<u64>) -> Result<Interval, CatalogError> {
    Interval::of_unix_ms(from, until).ok_or_else(|| semantic_error("a claim's validity is not a non-empty interval"))
}

fn claim(identity: &SemanticIdentities, record: &SemanticRecord) -> Result<MemoryClaim, CatalogError> {
    Ok(MemoryClaim {
        subject: identity.subject,
        relation: identity.relation,
        object: identity.object,
        scope: identity.scope,
        validity: validity(record.valid_from_unix_ms, record.valid_until_unix_ms)?,
        supersedes: record.supersedes,
        form: ObjectForm::of(&record.object),
    })
}

fn hex(value: u64) -> String {
    format!("{value:016x}")
}

/// The recorded numeric forms of `claims`.
async fn forms(tx: &Transaction<'_>, claims: &[String]) -> Result<BTreeMap<String, ObjectForm>, CatalogError> {
    let rows = tx.query("SELECT claim_sha256,object_masked,object_values FROM noetaryn.semantic_admission
        WHERE claim_sha256=ANY($1) AND object_masked IS NOT NULL", &[&claims]).await?;
    let parse = |s: &str| u64::from_str_radix(s, 16).map_err(|e| semantic_error(format!("recorded object form: {e}")));
    rows.into_iter().map(|r| Ok((r.get(0), ObjectForm { masked: parse(r.get(1))?, values: parse(r.get(2))? }))).collect()
}

/// Decides and records the admission of the claim `manifest`.
pub(super) async fn admit(tx: &Transaction<'_>, manifest: Digest, record: &SemanticRecord, identity: &SemanticIdentities,
                          status: ReviewStatus) -> Result<(), CatalogError> {
    let scope = identity.scope.to_hex();
    tx.query_one("SELECT pg_advisory_xact_lock(hashtextextended($1, 7))", &[&scope]).await?;
    let rows = tx.query(&format!("{SELECT_INFO} WHERE c.scope_sha256=$1 AND c.manifest_sha256<>$2
        ORDER BY c.manifest_sha256 COLLATE \"C\" LIMIT $3"), &[&scope, &manifest.to_hex(), &(MAX_COMPARED + 1)]).await?;
    if rows.len() as i64 > MAX_COMPARED {
        return Err(semantic_error("too many claims share this scope to decide admission"));
    }
    let candidates: Vec<_> = infos(tx, rows).await?.into_iter().filter(|c| c.active).collect();
    let recorded = forms(tx, &candidates.iter().map(|c| c.manifest.to_hex()).collect::<Vec<_>>()).await?;
    let active = candidates.into_iter().map(|c| Ok(KnownClaim {
        manifest: c.manifest,
        claim: MemoryClaim { subject: c.subject, relation: c.relation, object: c.object, scope: c.scope,
            validity: validity(c.valid_from_unix_ms, c.valid_until_unix_ms)?, supersedes: c.supersedes,
            form: recorded.get(&c.manifest.to_hex()).copied() },
    })).collect::<Result<Vec<_>, CatalogError>>()?;
    let policy = Policy::uka1();
    let digest = policy.digest().map_err(|e| semantic_error(e.to_string()))?;
    let text = [&record.subject, &record.relation, &record.object, &record.context].map(String::as_str).join("\n");
    let claim = claim(identity, record)?;
    let decision = assess_memory(&policy, digest, &text, &claim, &active);
    let verdict = match decision.verdict {
        Verdict::Rejected => {
            let named = decision.duplicate_of.map(|d| format!(" (duplicate of {d})")).unwrap_or_default();
            return Err(semantic_error(format!("memory admission rejected the claim: {}{named}", decision.reasons.join(", "))));
        }
        Verdict::Quarantined if status != ReviewStatus::Disputed => {
            return Err(semantic_error("the claim conflicts with active claims of its scope and can be registered only as disputed"));
        }
        Verdict::Quarantined => "quarantined",
        Verdict::Approved => "approved",
    };
    let conflicts: Vec<String> = decision.conflicts_with.iter().map(Digest::to_hex).collect();
    let (masked, values) = (claim.form.map(|f| hex(f.masked)), claim.form.map(|f| hex(f.values)));
    tx.execute("INSERT INTO noetaryn.semantic_admission (claim_sha256,policy_sha256,verdict,conflicts,object_masked,object_values)
        VALUES ($1,$2,$3,$4,$5,$6)", &[&manifest.to_hex(), &digest.to_hex(), &verdict, &conflicts, &masked, &values]).await?;
    Ok(())
}

/// The recorded decision on a claim; claims registered before schema 7
/// have none.
pub(super) async fn admission(client: &impl GenericClient, manifest: &Digest) -> Result<Option<SemanticAdmission>, CatalogError> {
    let row = client.query_opt("SELECT policy_sha256,verdict,conflicts FROM noetaryn.semantic_admission WHERE claim_sha256=$1",
        &[&manifest.to_hex()]).await?;
    row.map(|r| Ok(SemanticAdmission {
        policy: parse_digest(r.get(0))?,
        verdict: if r.get::<_, &str>(1) == "approved" { Verdict::Approved } else { Verdict::Quarantined },
        conflicts: r.get::<_, Vec<&str>>(2).into_iter().map(parse_digest).collect::<Result<_, _>>()?,
    })).transpose()
}
