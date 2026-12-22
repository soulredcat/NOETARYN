// SPDX-License-Identifier: Apache-2.0
//! The catalog session: its connection, migration and status report.

use tokio_postgres::{Client, NoTls};

use crate::database::connection::ConnectionSpec;
use crate::error::CatalogError;
use crate::database::migrations::{self, MigrationReport, LATEST_VERSION};

use super::*;

#[derive(Debug)]
pub struct Catalog {
    pub(super) client: Client,
    pub(super) spec: ConnectionSpec,
    pub(super) connection: tokio::task::JoinHandle<()>,
}

impl Drop for Catalog {
    fn drop(&mut self) {
        self.connection.abort();
    }
}

impl Catalog {
    /// Connects without checking the schema version (used by `migrate`).
    pub async fn connect(spec: &ConnectionSpec) -> Result<Self, CatalogError> {
        let mut config = spec.config().clone();
        config.application_name("noetaryn");
        let (client, connection) = config.connect(NoTls).await?;
        let connection = tokio::spawn(async move {
            let _ = connection.await;
        });
        Ok(Self { client, spec: spec.clone(), connection })
    }

    /// Connects and requires the schema to be exactly at [`LATEST_VERSION`].
    pub async fn open(spec: &ConnectionSpec) -> Result<Self, CatalogError> {
        let catalog = Self::connect(spec).await?;
        let found = catalog.schema_version().await?;
        if found > LATEST_VERSION {
            return Err(CatalogError::SchemaTooNew { database: found, supported: LATEST_VERSION });
        }
        if found < LATEST_VERSION {
            return Err(CatalogError::SchemaOutdated { found, required: LATEST_VERSION });
        }
        Ok(catalog)
    }

    /// A local candidate or evaluator session with read-only transactions.
    /// The caller supplies the separately provisioned database credentials.
    pub async fn open_read_only(spec: &ConnectionSpec) -> Result<Self, CatalogError> {
        let catalog = Self::open(spec).await?;
        catalog.client.batch_execute("SET default_transaction_read_only = on").await?;
        Ok(catalog)
    }

    pub fn spec(&self) -> &ConnectionSpec {
        &self.spec
    }

    /// Direct access for administration and tests.
    pub fn client(&self) -> &Client {
        &self.client
    }

    pub(crate) fn client_mut(&mut self) -> &mut Client {
        &mut self.client
    }

    pub async fn migrate(&mut self) -> Result<MigrationReport, CatalogError> {
        migrations::migrate(&mut self.client).await
    }

    pub async fn schema_version(&self) -> Result<u32, CatalogError> {
        migrations::current_version(&self.client).await
    }

    pub async fn status(&self) -> Result<CatalogStatus, CatalogError> {
        let row = self
            .client
            .query_one(
                "SELECT (SELECT count(*) FROM noetaryn.object),
                        (SELECT COALESCE(sum(logical_bytes), 0)::bigint FROM noetaryn.object),
                        (SELECT count(*) FROM noetaryn.manifest),
                        (SELECT count(*) FROM noetaryn.publication_event)",
                &[],
            )
            .await?;
        Ok(CatalogStatus {
            schema_version: self.schema_version().await?,
            objects: row.get::<_, i64>(0) as u64,
            object_bytes: row.get::<_, i64>(1) as u64,
            manifests: row.get::<_, i64>(2) as u64,
            publications: row.get::<_, i64>(3) as u64,
        })
    }
}
