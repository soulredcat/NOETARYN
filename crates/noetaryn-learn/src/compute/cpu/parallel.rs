// SPDX-License-Identifier: Apache-2.0
//! Order-preserving parallel map on scoped threads. Items are split into
//! contiguous blocks, one per thread; results come back in input order, so
//! every reduction over them is deterministic regardless of thread count.

pub fn par_map<T: Sync, S, R: Send>(
    items: &[T],
    threads: usize,
    init: impl Fn() -> S + Sync,
    f: impl Fn(&mut S, &T) -> R + Sync,
) -> Vec<R> {
    let threads = threads.clamp(1, items.len().max(1));
    if threads == 1 {
        let mut state = init();
        return items.iter().map(|x| f(&mut state, x)).collect();
    }
    let block = items.len().div_ceil(threads);
    std::thread::scope(|s| {
        let handles: Vec<_> = items
            .chunks(block)
            .map(|chunk| {
                let (init, f) = (&init, &f);
                s.spawn(move || {
                    let mut state = init();
                    chunk.iter().map(|x| f(&mut state, x)).collect::<Vec<R>>()
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().expect("worker thread panicked")).collect()
    })
}

/// Runs `f(index, item)` for every item, items assigned round-robin to
/// threads; results are returned in index order.
pub fn par_each<T: Send, R: Send>(items: Vec<T>, threads: usize, f: impl Fn(usize, T) -> R + Sync) -> Vec<R> {
    let threads = threads.clamp(1, items.len().max(1));
    let mut buckets: Vec<Vec<(usize, T)>> = (0..threads).map(|_| Vec::new()).collect();
    for (i, item) in items.into_iter().enumerate() {
        buckets[i % threads].push((i, item));
    }
    let mut out: Vec<(usize, R)> = std::thread::scope(|s| {
        let handles: Vec<_> = buckets
            .into_iter()
            .map(|bucket| {
                let f = &f;
                s.spawn(move || bucket.into_iter().map(|(i, x)| (i, f(i, x))).collect::<Vec<_>>())
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().expect("worker thread panicked")).collect()
    });
    out.sort_unstable_by_key(|(i, _)| *i);
    out.into_iter().map(|(_, r)| r).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_is_preserved() {
        let items: Vec<u64> = (0..1000).collect();
        for t in [1, 3, 16, 2000] {
            assert_eq!(par_map(&items, t, || 0u64, |_, x| x * 2), items.iter().map(|x| x * 2).collect::<Vec<_>>());
            assert_eq!(par_each(items.clone(), t, |i, x| i as u64 + x), items.iter().map(|x| x * 2).collect::<Vec<_>>());
        }
        assert!(par_map(&[] as &[u8], 4, || (), |_, _| 0).is_empty());
    }
}
