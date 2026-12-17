// SPDX-License-Identifier: Apache-2.0
//! Wall time, CPU time and peak memory of one benchmark phase.

use std::fs;
use std::time::Instant;

use noetaryn_store::platform::sys::{resource_usage, ResourceUsage};
use serde_json::{json, Value};

use crate::Res;

use super::*;

pub(super) struct Meter {
    pub(super) start: Instant,
    pub(super) before: ResourceUsage,
    pub(super) phase_peak: bool,
}

pub(super) fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// Resets the kernel's peak-RSS watermark (VmHWM) for this process, so each
/// phase reports its own peak rather than the lifetime maximum. Linux >= 4.0.
pub(super) fn reset_peak_rss() -> bool {
    fs::write("/proc/self/clear_refs", "5").is_ok()
}

pub(super) fn vm_hwm_bytes() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let kib = status.lines().find_map(|l| l.strip_prefix("VmHWM:"))?.trim().trim_end_matches("kB").trim().parse::<u64>().ok()?;
    Some(kib * 1024)
}

impl Meter {
    pub(super) fn start() -> Res<Self> {
        let phase_peak = reset_peak_rss();
        Ok(Self { start: Instant::now(), before: resource_usage()?, phase_peak })
    }

    pub(super) fn finish(self, bytes: u64, items: u64) -> Res<Value> {
        let secs = self.start.elapsed().as_secs_f64().max(1e-9);
        let after = resource_usage()?;
        let user = after.user_cpu_seconds - self.before.user_cpu_seconds;
        let sys = after.system_cpu_seconds - self.before.system_cpu_seconds;
        let (peak, scope) = match (self.phase_peak, vm_hwm_bytes()) {
            (true, Some(b)) => (b, "phase"),
            _ => (after.peak_rss_bytes, "process"),
        };
        Ok(json!({
            "seconds": round3(secs),
            "bytes": bytes,
            "items": items,
            "mib_per_s": round3(bytes as f64 / MIB as f64 / secs),
            "items_per_s": round3(items as f64 / secs),
            "user_cpu_s": round3(user),
            "sys_cpu_s": round3(sys),
            "avg_busy_cpus": round3((user + sys) / secs),
            "storage_read_bytes": after.storage_read_bytes.saturating_sub(self.before.storage_read_bytes),
            "storage_write_bytes": after.storage_write_bytes.saturating_sub(self.before.storage_write_bytes),
            "peak_rss_bytes": peak,
            "peak_rss_scope": scope,
        }))
    }
}

pub(super) fn note(msg: impl AsRef<str>) {
    eprintln!("bench: {}", msg.as_ref());
}
