// SPDX-License-Identifier: Apache-2.0
//! Host and filesystem description recorded with every benchmark.

use std::fs;
use std::path::{Path, PathBuf};

use noetaryn_store::platform::parallel::available_jobs;
use serde_json::{json, Value};

pub(super) fn host() -> Value {
    let cpu = fs::read_to_string("/proc/cpuinfo").ok().and_then(|t| {
        t.lines()
            .find_map(|l| l.strip_prefix("model name").and_then(|r| r.split_once(':')).map(|(_, v)| v.trim().to_owned()))
    });
    let mem_kib = fs::read_to_string("/proc/meminfo").ok().and_then(|t| {
        t.lines()
            .find_map(|l| l.strip_prefix("MemTotal:"))
            .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
    });
    let kernel = fs::read_to_string("/proc/sys/kernel/osrelease").ok().map(|s| s.trim().to_owned());
    json!({
        "cpu_model": cpu,
        "logical_cpus_available": available_jobs(),
        "mem_total_bytes": mem_kib.map(|k| k * 1024),
        "kernel": kernel,
    })
}

pub(super) fn sysfs(path: PathBuf) -> Option<String> {
    fs::read_to_string(path).ok().map(|s| s.trim().to_owned())
}

/// Mount, filesystem type and backing device of `dir`.
pub(super) fn filesystem(dir: &Path) -> Value {
    let Ok(dir) = fs::canonicalize(dir) else { return Value::Null };
    let Ok(text) = fs::read_to_string("/proc/self/mountinfo") else { return Value::Null };
    let mut best: Option<(PathBuf, String, String)> = None;
    for line in text.lines() {
        let Some((pre, post)) = line.split_once(" - ") else { continue };
        let Some(mount) = pre.split(' ').nth(4) else { continue };
        let mount = PathBuf::from(mount.replace("\\040", " "));
        let mut post = post.split(' ');
        let (Some(fstype), Some(source)) = (post.next(), post.next()) else { continue };
        if dir.starts_with(&mount) && best.as_ref().is_none_or(|(m, _, _)| mount.as_os_str().len() >= m.as_os_str().len()) {
            best = Some((mount, fstype.to_owned(), source.to_owned()));
        }
    }
    let Some((mount, fstype, source)) = best else { return Value::Null };
    let disk = source.strip_prefix("/dev/").and_then(|dev| {
        let node = fs::canonicalize(Path::new("/sys/class/block").join(dev)).ok()?;
        let disk = if node.join("partition").exists() { node.parent()?.to_path_buf() } else { node };
        let name = disk.file_name()?.to_string_lossy().into_owned();
        Some(json!({
            "name": name,
            "model": sysfs(disk.join("device/model")),
            "rotational": sysfs(disk.join("queue/rotational")).map(|r| r == "1"),
        }))
    });
    json!({ "path": dir.display().to_string(), "mount": mount.display().to_string(), "fstype": fstype, "source": source, "disk": disk })
}
