// SPDX-License-Identifier: Apache-2.0
//! Connection settings. The catalog speaks plaintext only where the traffic
//! cannot leave the host: Unix sockets and loopback addresses. Passwords are
//! never printed and are handed to PostgreSQL tools through the environment,
//! not the command line (which other users can read in the process list).

use std::net::IpAddr;
use std::path::PathBuf;
use std::process::{Command, Output};

use tokio_postgres::config::Host;
use tokio_postgres::Config;

use crate::error::CatalogError;

#[derive(Clone)]
pub struct ConnectionSpec {
    config: Config,
}

impl std::fmt::Debug for ConnectionSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.describe())
    }
}

fn loopback_name(name: &str) -> bool {
    name == "localhost" || name.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

impl ConnectionSpec {
    /// Connection supplied to a data or training job through the environment.
    pub fn from_env() -> Result<Self, CatalogError> {
        let value = std::env::var("NOETARYN_PG").map_err(|_| CatalogError::Config("set NOETARYN_PG for the local catalog".into()))?;
        Self::parse(&value)
    }

    /// Parses a libpq-style `key=value` string or a `postgres://` URL.
    pub fn parse(conninfo: &str) -> Result<Self, CatalogError> {
        let config: Config = conninfo.parse().map_err(|e: tokio_postgres::Error| CatalogError::Config(e.to_string()))?;
        if config.get_hosts().is_empty() && config.get_hostaddrs().is_empty() {
            return Err(CatalogError::Config("no host given".into()));
        }
        for host in config.get_hosts() {
            match host {
                Host::Tcp(name) if !loopback_name(name) => return Err(CatalogError::InsecureTransport(name.clone())),
                _ => {}
            }
        }
        if let Some(addr) = config.get_hostaddrs().iter().find(|a| !a.is_loopback()) {
            return Err(CatalogError::InsecureTransport(addr.to_string()));
        }
        if config.get_dbname().is_none() {
            return Err(CatalogError::Config("no dbname given".into()));
        }
        Ok(Self { config })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn dbname(&self) -> &str {
        self.config.get_dbname().unwrap_or_default()
    }

    /// Same server and credentials, different database.
    pub fn with_dbname(&self, dbname: &str) -> Self {
        let mut config = self.config.clone();
        config.dbname(dbname);
        Self { config }
    }

    /// Human-readable target without the password.
    pub fn describe(&self) -> String {
        let host = match self.config.get_hosts().first() {
            Some(Host::Tcp(h)) => h.clone(),
            Some(Host::Unix(p)) => p.display().to_string(),
            None => self.config.get_hostaddrs().first().map(|a| a.to_string()).unwrap_or_default(),
        };
        let port = self.config.get_ports().first().copied().unwrap_or(5432);
        format!("{}@{host}:{port}/{}", self.config.get_user().unwrap_or("?"), self.dbname())
    }

    /// libpq environment for `pg_dump`/`pg_restore`.
    fn libpq_env(&self) -> Vec<(&'static str, String)> {
        let mut env = vec![("PGAPPNAME", "noetaryn".to_owned()), ("PGDATABASE", self.dbname().to_owned())];
        let hosts: Vec<String> = self
            .config
            .get_hosts()
            .iter()
            .map(|h| match h {
                Host::Tcp(n) => n.clone(),
                Host::Unix(p) => p.display().to_string(),
            })
            .collect();
        if !hosts.is_empty() {
            env.push(("PGHOST", hosts.join(",")));
        }
        let addrs: Vec<String> = self.config.get_hostaddrs().iter().map(|a| a.to_string()).collect();
        if !addrs.is_empty() {
            env.push(("PGHOSTADDR", addrs.join(",")));
        }
        if let Some(port) = self.config.get_ports().first() {
            env.push(("PGPORT", port.to_string()));
        }
        if let Some(user) = self.config.get_user() {
            env.push(("PGUSER", user.to_owned()));
        }
        if let Some(pw) = self.config.get_password() {
            env.push(("PGPASSWORD", String::from_utf8_lossy(pw).into_owned()));
        }
        env
    }

    /// Runs a PostgreSQL client tool against this target. Fails with the
    /// tool's stderr on a non-zero exit.
    pub fn run_tool(&self, tool: &str, args: &[std::ffi::OsString]) -> Result<Output, CatalogError> {
        let path = pg_bindir()?.join(tool);
        let mut cmd = Command::new(&path);
        cmd.args(args).env_remove("PGSERVICE").env_remove("PGPASSFILE");
        for (k, v) in self.libpq_env() {
            cmd.env(k, v);
        }
        let out = cmd.output().map_err(|e| CatalogError::Tool {
            tool: path.display().to_string(),
            status: "not started".into(),
            stderr: e.to_string(),
        })?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let tail: String = stderr.chars().rev().take(4000).collect::<Vec<_>>().into_iter().rev().collect();
            return Err(CatalogError::Tool { tool: tool.to_owned(), status: out.status.to_string(), stderr: tail.trim().to_owned() });
        }
        Ok(out)
    }
}

/// Directory of the PostgreSQL client/server binaries: `$NOETARYN_PG_BINDIR`,
/// else `pg_config --bindir`.
pub fn pg_bindir() -> Result<PathBuf, CatalogError> {
    if let Some(dir) = std::env::var_os("NOETARYN_PG_BINDIR") {
        return Ok(PathBuf::from(dir));
    }
    let out = Command::new("pg_config").arg("--bindir").output().map_err(|e| CatalogError::Tool {
        tool: "pg_config".into(),
        status: "not started".into(),
        stderr: e.to_string(),
    })?;
    if !out.status.success() {
        return Err(CatalogError::Tool {
            tool: "pg_config".into(),
            status: out.status.to_string(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        });
    }
    Ok(PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_local_transports_are_accepted() {
        for ok in [
            "host=127.0.0.1 port=5432 user=u dbname=d password=secret",
            "host=localhost user=u dbname=d",
            "host=/run/postgresql user=u dbname=d",
            "postgresql://u:p@[::1]:5432/d",
        ] {
            ConnectionSpec::parse(ok).unwrap_or_else(|e| panic!("{ok}: {e}"));
        }
        for bad in ["host=10.0.0.5 user=u dbname=d", "postgresql://u@db.example.com/d", "host=127.0.0.1 hostaddr=192.168.0.2 user=u dbname=d"] {
            assert!(matches!(ConnectionSpec::parse(bad), Err(CatalogError::InsecureTransport(_))), "{bad}");
        }
        assert!(matches!(ConnectionSpec::parse("host=127.0.0.1 user=u"), Err(CatalogError::Config(_))));
    }

    #[test]
    fn describe_hides_password() {
        let s = ConnectionSpec::parse("host=127.0.0.1 port=5432 user=u dbname=d password=hunter2").unwrap();
        assert_eq!(s.describe(), "u@127.0.0.1:5432/d");
        assert!(!format!("{s:?}").contains("hunter2"));
        assert_eq!(s.with_dbname("other").dbname(), "other");
    }
}
