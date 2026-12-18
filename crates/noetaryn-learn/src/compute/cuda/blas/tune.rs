// SPDX-License-Identifier: Apache-2.0
//! The algorithm table: the measured cuBLASLt algorithm of each product,
//! kept per device and library version.
//!
//! cuBLASLt's heuristic ranks the algorithms that can run a product by an
//! estimate, and its first choice is often not the fastest. A measured
//! [`Lt`](super::Lt) times every candidate once and keeps the fastest. The
//! choice is recorded in a table file, so every later process on the same
//! device and library version issues the same algorithm: a run stays
//! bitwise reproducible, and resumes bitwise, across processes. Processes
//! that measure the same product at once agree through the file lock: the
//! first recorded choice wins.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};

use cudarc::cublaslt::sys::{self, cublasLtMatmulAlgo_t as Algo};
use cudarc::driver::CudaStream;

use super::*;

type Choices = HashMap<String, Algo>;
/// A table: its file (`None`: this process only) and its name.
type Name = (Option<PathBuf>, String);

/// The choices this process has read or recorded, per table.
static TABLES: LazyLock<Mutex<HashMap<Name, Choices>>> = LazyLock::new(Mutex::default);

fn tables() -> MutexGuard<'static, HashMap<Name, Choices>> {
    TABLES.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The directory of the algorithm tables: `$XDG_CACHE_HOME/noetaryn`, else
/// `$HOME/.cache/noetaryn`; `None` when neither is set.
pub fn table_dir() -> Option<PathBuf> {
    let xdg = std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from).filter(|p| p.is_absolute());
    let base = xdg.or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))?;
    Some(base.join("noetaryn"))
}

/// One product's line key: every field of [`Gemm`], without spaces.
fn key(g: &Gemm) -> String {
    let flag = |b: bool| u8::from(b);
    format!(
        "{}x{}x{}:t{}{}:ld{},{},{}:{:?}-{:?}:acc{}:{:?}",
        g.m,
        g.n,
        g.k,
        flag(g.ta),
        flag(g.tb),
        g.lda,
        g.ldb,
        g.ldd,
        g.input,
        g.out,
        flag(g.accumulate),
        g.epilogue
    )
}

fn hex(a: &Algo) -> String {
    a.data.iter().map(|w| format!("{w:016x}")).collect()
}

/// Lines `key algorithm`; later lines win, and malformed lines (such as one
/// cut short by a crash) are skipped, so their products are measured again.
fn parse(text: &str) -> Choices {
    let mut choices = Choices::new();
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let mut words = line.split_whitespace();
        let (Some(k), Some(h), None) = (words.next(), words.next(), words.next()) else { continue };
        let mut algo = Algo { data: [0; 8] };
        let parsed = h.len() == 128
            && algo.data.iter_mut().enumerate().all(|(i, w)| h.get(16 * i..16 * (i + 1)).and_then(|s| u64::from_str_radix(s, 16).ok()).map(|v| *w = v).is_some());
        if parsed {
            choices.insert(k.to_string(), algo);
        }
    }
    choices
}

fn io_error(path: &Path) -> impl Fn(io::Error) -> GpuError + '_ {
    move |e| GpuError(format!("algorithm table {}: {e}", path.display()))
}

/// The table of the stream's device and the loaded cuBLASLt.
pub(super) struct Table {
    name: Name,
}

impl Table {
    /// Opens the table in `dir` (`None`: kept by this process only), reading
    /// it on its first use in this process.
    pub(super) fn open(stream: &CudaStream, dir: Option<&Path>) -> Result<Self, GpuError> {
        let uuid = stream.context().uuid().map_err(err)?;
        let device: String = uuid.bytes.iter().map(|&b| format!("{:02x}", b as u8)).collect();
        // SAFETY: reports the version of the loaded library.
        let version = unsafe { sys::cublasLtGetVersion() };
        let file = format!("cublaslt-{version}-{device}.txt");
        let name = (dir.map(|d| d.join(&file)), file);
        let mut tables = tables();
        if !tables.contains_key(&name) {
            let choices = match &name.0 {
                Some(path) if path.exists() => {
                    let mut f = File::open(path).map_err(io_error(path))?;
                    f.lock_shared().map_err(io_error(path))?;
                    let mut text = String::new();
                    f.read_to_string(&mut text).map_err(io_error(path))?;
                    parse(&text)
                }
                _ => Choices::new(),
            };
            tables.insert(name.clone(), choices);
        }
        Ok(Self { name })
    }

    /// The recorded algorithm of `g`, if cuBLASLt still offers it.
    pub(super) fn get(&self, g: &Gemm, candidates: &[Algo]) -> Option<Algo> {
        tables()[&self.name].get(&key(g)).copied().filter(|a| candidates.contains(a))
    }

    /// Records `measured` as the algorithm of `g`, unless the file already
    /// holds a choice cuBLASLt still offers (recorded by another process
    /// since this one read it); returns the algorithm to issue.
    pub(super) fn record(&self, g: &Gemm, measured: Algo, candidates: &[Algo]) -> Result<Algo, GpuError> {
        let k = key(g);
        let mut tables = tables();
        let choices = tables.get_mut(&self.name).expect("tables are opened before use");
        let mut chosen = measured;
        if let Some(path) = &self.name.0 {
            let fail = io_error(path);
            fs::create_dir_all(path.parent().unwrap_or(Path::new("."))).map_err(&fail)?;
            let mut f = OpenOptions::new().read(true).append(true).create(true).open(path).map_err(&fail)?;
            f.lock().map_err(&fail)?;
            let mut text = String::new();
            f.read_to_string(&mut text).map_err(&fail)?;
            let recorded = parse(&text);
            match recorded.get(&k).filter(|a| candidates.contains(a)) {
                Some(&a) => chosen = a,
                None => {
                    let header = if text.is_empty() { "# NOETARYN cuBLASLt algorithm table: product, algorithm\n" } else { "" };
                    writeln!(f, "{header}{k} {}", hex(&measured)).map_err(&fail)?;
                }
            }
            for (key, algo) in recorded {
                choices.entry(key).or_insert(algo);
            }
        }
        choices.insert(k, chosen);
        Ok(chosen)
    }
}
