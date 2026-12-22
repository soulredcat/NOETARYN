// SPDX-License-Identifier: Apache-2.0
//! Real persistence integration tests (gate G0-D). Every test runs against its
//! own ephemeral native PostgreSQL cluster (initdb + pg_ctl, Unix socket only)
//! and its own object store. Set NOETARYN_REQUIRE_PG=1 to fail instead of
//! skipping when PostgreSQL server binaries are missing.

#[macro_use]
mod environment;
mod episodes;
mod integrity;
mod migrations;
mod publication;
mod procedure;
mod semantic;
mod tombstones;
mod trees_backup;

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use noetaryn_catalog::backup;
use noetaryn_catalog::database::migrations::MIGRATIONS;
use noetaryn_catalog::database::testcluster::TestCluster;
use noetaryn_catalog::{
    Catalog, CatalogError, ConnectionSpec, ProvenanceRecord, RightsStatus, TombstoneReport, Verification,
};
use noetaryn_store::manifest::SEGMENT_ROLE;
use noetaryn_store::{
    CasError, CasOptions, Digest, Encoding, EncodedManifest, LocalCas, Manifest, ManifestError, ManifestKind,
    ObjectRef, ObjectStore, SegmentedBuilder,
};

use environment::*;
