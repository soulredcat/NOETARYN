// SPDX-License-Identifier: Apache-2.0
//! Stream index and compressed bytes in lockstep. Decode independent ranges
//! concurrently, then commit their pages in the exact source order.

use std::io::{self, BufRead, BufReader, Read};
use std::process::{Command, Stdio};

use rayon::prelude::*;

use super::xml::{self, Visit};
use crate::source::{line, Result};

const PACKED: usize = 16 << 20;
const EXPANDED: u64 = 64 << 20;

fn bunzip<T>(mut input: impl Read + Send, consume: impl FnOnce(&mut dyn Read) -> Result<T>) -> Result<T> {
    let mut child = Command::new("/usr/bin/bzip2")
        .arg("-dc")
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();
    std::thread::scope(|scope| {
        let feed = scope.spawn(move || io::copy(&mut input, &mut stdin));
        let result = consume(&mut stdout);
        drop(stdout);
        if result.is_err() {
            let _ = child.kill();
        }
        let output = child.wait_with_output()?;
        let written = feed.join().map_err(|_| "bzip2 input thread failed")?;
        let value = result?;
        written?;
        if !output.status.success() || !output.stderr.is_empty() {
            return Err("bzip2 stream failed validation".into());
        }
        Ok(value)
    })
}

struct Range {
    packed: Vec<u8>,
    ids: Vec<u64>,
    first: bool,
    last: bool,
}

impl Range {
    fn decode<T>(&self, budget: u64, visit: Visit<T>) -> Result<(Vec<T>, u64)> {
        let mut xml = vec![];
        if !self.first {
            xml.extend_from_slice(b"<mediawiki>");
        }
        let limit = EXPANDED.min(budget);
        let bytes = bunzip(self.packed.as_slice(), |out| {
            let n = out.take(limit + 1).read_to_end(&mut xml)?;
            if n as u64 > limit {
                return Err("Wikipedia range exceeds decompression budget".into());
            }
            Ok(n as u64)
        })?;
        if !self.last {
            xml.extend_from_slice(b"</mediawiki>");
        }
        Ok((xml::pages(&xml, &self.ids, visit)?, bytes))
    }
}

/// Reads every indexed page of a multistream dump through `visit`, and
/// passes the results to `push` in the dump's order.
pub(crate) fn read<T: Send>(
    input: &mut dyn Read,
    bytes: u64,
    index: Box<dyn Read + Send>,
    budget: &mut u64,
    visit: Visit<T>,
    mut push: impl FnMut(T) -> Result<()>,
) -> Result<()> {
    let mut index = BufReader::new(index);
    let mut process = |stream: &mut dyn Read| {
        let mut index = BufReader::new(stream);
        let mut batch = Vec::new();
        let mut ids = Vec::new();
        let mut start = 0;
        let mut last_offset = None;
        let mut packed = 0;
        loop {
            let entry = line(&mut index, 8192, budget)?;
            let (offset, page) = if let Some(s) = entry {
                let mut parts = s.splitn(3, ':');
                let pos = parts.next().unwrap().parse::<u64>()?;
                let id = parts.next().ok_or("missing page ID")?.parse::<u64>()?;
                if parts.next().is_none() || pos >= bytes || last_offset.is_some_and(|prev| pos < prev) {
                    return Err("invalid Wikipedia stream index".into());
                }
                (pos, Some(id))
            } else {
                (bytes, None)
            };
            if last_offset.is_some_and(|prev| prev != offset) {
                let len = usize::try_from(offset - start)?;
                if len > PACKED {
                    return Err("compressed Wikipedia range exceeds 16 MiB".into());
                }
                let mut buf = vec![0; len];
                input.read_exact(&mut buf)?;
                batch.push(Range {
                    packed: buf,
                    ids: std::mem::take(&mut ids),
                    first: start == 0,
                    last: page.is_none(),
                });
                packed += len;
                start = offset;
            }
            if batch.len() >= rayon::current_num_threads() || packed >= 32 << 20 || page.is_none() {
                let results: Vec<_> = batch.par_iter().map(|r| r.decode(*budget, visit)).collect();
                for result in results {
                    let (items, used) = result?;
                    *budget = budget.checked_sub(used).ok_or("decoded byte budget exceeded")?;
                    for item in items {
                        push(item)?;
                    }
                }
                batch.clear();
                packed = 0;
            }
            let Some(id) = page else { break };
            if ids.len() >= 4096 {
                return Err("too many pages in one range".into());
            }
            ids.push(id);
            last_offset = Some(offset);
        }
        if start != bytes || input.read(&mut [0])? != 0 {
            return Err("index does not cover the raw object".into());
        }
        Ok(())
    };
    if index.fill_buf()?.starts_with(b"BZh") {
        bunzip(index, process)
    } else {
        process(&mut index)
    }
}
