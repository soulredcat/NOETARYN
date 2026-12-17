// SPDX-License-Identifier: Apache-2.0
//! Ephemeral native PostgreSQL clusters for integration tests (no containers).
//! Each cluster lives in its own temporary directory, listens only on a Unix
//! socket inside it (no TCP), runs as the current user with trust auth, and
//! is stopped and deleted on drop. It never touches any other server.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU16, Ordering};

use crate::database::connection::{pg_bindir, ConnectionSpec};

const USER: &str = "noetaryn_test";
static NEXT_PORT: AtomicU16 = AtomicU16::new(0);

#[derive(Debug)]
pub struct TestCluster {
    dir: tempfile::TempDir,
    /// Data directory when it lives outside `dir` (e.g. on the disk under test).
    data: Option<tempfile::TempDir>,
    bindir: PathBuf,
    port: u16,
}

/// How an ephemeral cluster is created.
#[derive(Debug, Clone, Default)]
pub struct ClusterOptions {
    /// Parent directory for the data directory (default: next to the socket,
    /// in the system temporary directory).
    pub data_parent: Option<PathBuf>,
    /// Keep PostgreSQL's durability settings (fsync, full_page_writes) on, for
    /// benchmarks; tests turn them off for speed.
    pub durable: bool,
}

fn run(cmd: &mut Command) -> Result<(), String> {
    let out = cmd.output().map_err(|e| format!("{cmd:?}: {e}"))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!("{cmd:?} failed: {}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr)))
    }
}

impl TestCluster {
    /// Starts a cluster, or returns `None` when PostgreSQL server binaries are
    /// not installed (set `NOETARYN_REQUIRE_PG=1` to make that a failure).
    pub fn start() -> Option<Self> {
        Self::start_with(&ClusterOptions::default())
    }

    pub fn start_with(options: &ClusterOptions) -> Option<Self> {
        let bindir = pg_bindir().ok().filter(|d| d.join("initdb").exists() && d.join("pg_ctl").exists());
        let Some(bindir) = bindir else {
            assert!(std::env::var_os("NOETARYN_REQUIRE_PG").is_none(), "PostgreSQL binaries required but not found");
            eprintln!("SKIPPED: PostgreSQL server binaries (initdb, pg_ctl) not found");
            return None;
        };
        // Unix socket paths are limited to ~107 bytes; keep the directory short.
        let base = std::env::temp_dir();
        let parent = if base.as_os_str().len() > 60 { PathBuf::from("/tmp") } else { base };
        let dir = tempfile::Builder::new().prefix("ntpg").tempdir_in(parent).expect("temp dir");
        let base_port = 41000 + (std::process::id() % 2000) as u16 * 8;
        let port = base_port + NEXT_PORT.fetch_add(1, Ordering::Relaxed) % 8000;
        let external = options.data_parent.as_ref().map(|p| {
            tempfile::Builder::new().prefix("noetaryn-pg-").tempdir_in(p).expect("data dir")
        });
        let data = external.as_ref().map_or_else(|| dir.path().join("data"), |d| d.path().join("data"));
        let sock = dir.path().join("s");
        std::fs::create_dir(&sock).expect("socket dir");
        run(Command::new(bindir.join("initdb"))
            .args(["-D"]).arg(&data)
            .args(["-U", USER, "-A", "trust", "-E", "UTF8", "--locale=C.UTF-8", "--locale-provider=builtin", "--no-instructions"])
            .args(if options.durable { &[][..] } else { &["--no-sync"][..] }))
        .expect("initdb");
        let speed = if options.durable { "" } else { " -c fsync=off -c full_page_writes=off" };
        let opts = format!(
            "-k {} -p {port} -c listen_addresses=''{speed} -c max_connections=120 -c shared_buffers=128MB",
            sock.display()
        );
        run(Command::new(bindir.join("pg_ctl"))
            .args(["-D"]).arg(&data)
            .args(["-l"]).arg(dir.path().join("server.log"))
            .args(["-w", "-t", "60", "-o", &opts, "start"]))
        .expect("pg_ctl start");
        let cluster = Self { dir, data: external, bindir, port };
        cluster.create_database("noetaryn");
        Some(cluster)
    }

    pub fn socket_dir(&self) -> PathBuf {
        self.dir.path().join("s")
    }

    pub fn conninfo(&self, dbname: &str) -> String {
        format!("host={} port={} user={USER} dbname={dbname}", self.socket_dir().display(), self.port)
    }

    pub fn spec(&self, dbname: &str) -> ConnectionSpec {
        ConnectionSpec::parse(&self.conninfo(dbname)).expect("test conninfo")
    }

    pub fn create_database(&self, name: &str) {
        run(Command::new(self.bindir.join("createdb"))
            .args(["-h"]).arg(self.socket_dir())
            .args(["-p", &self.port.to_string(), "-U", USER, name]))
        .expect("createdb");
    }

    pub fn data_dir(&self) -> PathBuf {
        self.data.as_ref().map_or_else(|| self.dir.path().join("data"), |d| d.path().join("data"))
    }
}

impl Drop for TestCluster {
    fn drop(&mut self) {
        let _ = Command::new(self.bindir.join("pg_ctl"))
            .args(["-D"]).arg(self.data_dir())
            .args(["-m", "immediate", "-w", "stop"])
            .output();
    }
}
