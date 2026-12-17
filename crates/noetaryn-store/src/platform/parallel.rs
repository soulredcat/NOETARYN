// SPDX-License-Identifier: Apache-2.0
//! Bounded worker pool built on `std::thread::scope` and a bounded channel.
//! Memory stays O(jobs) regardless of how many items are produced, so it can
//! drive scans over billions of objects.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Mutex};
use std::thread;

/// Worker count that uses the whole CPU allocation of this process (respects
/// CPU affinity and cgroup quotas, unlike the raw core count).
pub fn available_jobs() -> usize {
    thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// Runs `work` on every item that `produce` emits, using `jobs` threads.
/// `produce` runs on the calling thread and receives an `emit` function that
/// returns `false` once the pool has failed (the producer should stop). The
/// first error from either side is returned.
pub fn run_pool<T, E, P, W>(jobs: usize, produce: P, work: W) -> Result<(), E>
where
    T: Send,
    E: Send,
    P: FnOnce(&dyn Fn(T) -> bool) -> Result<(), E>,
    W: Fn(T) -> Result<(), E> + Sync,
{
    let jobs = jobs.max(1);
    let failed = AtomicBool::new(false);
    let first_err: Mutex<Option<E>> = Mutex::new(None);
    let (tx, rx) = mpsc::sync_channel::<T>(jobs * 2);
    let rx = Mutex::new(rx);
    let produced = thread::scope(|scope| {
        let tx = tx; // owned by this closure: dropped when production ends
        for _ in 0..jobs {
            scope.spawn(|| loop {
                let next = rx.lock().map(|r| r.recv());
                let Ok(Ok(item)) = next else { break };
                if failed.load(Ordering::Relaxed) {
                    continue; // drain without working
                }
                if let Err(e) = work(item) {
                    failed.store(true, Ordering::Relaxed);
                    if let Ok(mut slot) = first_err.lock() {
                        slot.get_or_insert(e);
                    }
                }
            });
        }
        let emit = |item: T| !failed.load(Ordering::Relaxed) && tx.send(item).is_ok();
        let result = produce(&emit);
        if result.is_err() {
            failed.store(true, Ordering::Relaxed);
        }
        result
        // `tx` drops here, workers drain and exit, scope joins them.
    });
    produced?;
    match first_err.into_inner() {
        Ok(Some(e)) => Err(e),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn processes_every_item() {
        let sum = AtomicU64::new(0);
        run_pool::<u64, (), _, _>(
            8,
            |emit| {
                for i in 1..=10_000 {
                    assert!(emit(i));
                }
                Ok(())
            },
            |i| {
                sum.fetch_add(i, Ordering::Relaxed);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(sum.into_inner(), 10_000 * 10_001 / 2);
    }

    #[test]
    fn first_error_stops_production() {
        let mut stopped_at = None;
        let res = run_pool::<u64, String, _, _>(
            4,
            |emit| {
                for i in 0..1_000_000 {
                    if !emit(i) {
                        stopped_at = Some(i);
                        break;
                    }
                }
                Ok(())
            },
            |i| if i == 10 { Err(format!("boom {i}")) } else { Ok(()) },
        );
        assert_eq!(res.unwrap_err(), "boom 10");
        assert!(stopped_at.is_some_and(|i| i < 1_000_000));
    }
}
